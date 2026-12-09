"""Face detection, embedding and matching.

Everything here is synchronous, CPU-bound and free of web or database code: the API runs
these functions in a worker thread, and the data-collection script calls them directly.
RetinaFace, DeepFace (TensorFlow) and albumentations are imported on first use, so importing
this module (or the API, or the tests) stays fast.

Both RetinaFace and DeepFace expect OpenCV's BGR channel order for NumPy input.
"""
from __future__ import annotations

import io
import logging
import math
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 512
FACE_SIZE = (112, 112)  # ArcFace input resolution
MIN_CONFIDENCE = 68.0  # percent; see distance_to_confidence()

BLUR_THRESHOLD = 10.0  # Laplacian variance below this counts as blurry
FRAME_SKIP = 10  # sample every Nth video frame
DUPLICATE_HAMMING = 2  # average-hash distance at or below this counts as a duplicate frame
AUGMENTED_COPIES = 2  # augmented embeddings stored per clean registration face
MAX_VIDEO_FRAMES = 1_800
MAX_VIDEO_FRAME_PIXELS = 12_000_000

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_PIXELS = 12_000_000
MAX_IMAGE_LONG_EDGE = 4_000  # classroom photos are scaled so the long edge is at most this...
MAX_UPSCALE = 2.5  # ...and enlarged by at most this factor, to catch small back-row faces
DETECTION_THRESHOLD = 0.5
EMBED_BATCH_SIZE = 64

# The TensorFlow models are shared process-wide; serialise inference across worker threads.
_MODEL_LOCK = threading.Lock()


class MediaError(Exception):
    """An uploaded file that cannot be processed; carries the HTTP status to report."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


# --- Models -------------------------------------------------------------------------------

def warm_up_models() -> None:
    """Load RetinaFace and ArcFace so the first request does not pay the start-up cost."""
    from deepface import DeepFace
    from retinaface import RetinaFace

    with _MODEL_LOCK:
        RetinaFace.build_model()
        DeepFace.build_model("ArcFace")


@lru_cache(maxsize=1)
def _augmentor():
    import albumentations as A

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussianBlur(blur_limit=(3, 3), p=0.3),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.3),
    ])


def augment(face: np.ndarray) -> np.ndarray:
    return _augmentor()(image=face)["image"]


def _represent(images):
    from deepface import DeepFace

    with _MODEL_LOCK:
        return DeepFace.represent(img_path=images, model_name="ArcFace", enforce_detection=False)


def _first_embedding(embedding_objs) -> Optional[np.ndarray]:
    try:
        return normalize_embedding(embedding_objs[0]["embedding"])
    except (IndexError, KeyError, TypeError, ValueError):
        logger.warning("ArcFace returned no usable embedding for a face.")
        return None


def embed_faces(faces: Sequence[np.ndarray]) -> list[Optional[np.ndarray]]:
    """Return one unit-length ArcFace embedding per BGR face, or None where extraction failed.

    Faces go through the model in batches; if a batch fails, its faces are retried one by one
    so a single bad face cannot discard the rest.
    """
    embeddings: list[Optional[np.ndarray]] = []
    for start in range(0, len(faces), EMBED_BATCH_SIZE):
        chunk = list(faces[start:start + EMBED_BATCH_SIZE])
        try:
            results = _represent(chunk)
            if len(chunk) == 1:  # DeepFace un-nests the result for a one-image batch
                results = [results]
            embeddings.extend(_first_embedding(objs) for objs in results)
        except Exception:
            logger.warning("Batched embedding failed; retrying faces one at a time.", exc_info=True)
            for face in chunk:
                try:
                    embeddings.append(_first_embedding(_represent(face)))
                except Exception:
                    logger.exception("Embedding extraction failed for a face.")
                    embeddings.append(None)
    return embeddings


# --- Vector maths -------------------------------------------------------------------------

def normalize_embedding(values) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (EMBEDDING_DIM,) or not np.isfinite(vector).all():
        raise ValueError(f"Face embedding must contain {EMBEDDING_DIM} finite values.")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Face embedding must have a non-zero norm.")
    return vector / norm


def distance_to_confidence(cosine_distance: float) -> float:
    """Map cosine distance to a 0-100 score that is linear in the angle between vectors."""
    cosine_similarity = max(-1.0, min(1.0, 1.0 - float(cosine_distance)))
    return (1.0 - math.acos(cosine_similarity) / math.pi) * 100.0


def confidence_to_distance(confidence: float) -> float:
    return 1.0 - math.cos((1.0 - confidence / 100.0) * math.pi)


def match_faces(
    face_vectors: np.ndarray,
    student_vectors: np.ndarray,
    min_confidence: float = MIN_CONFIDENCE,
) -> list[tuple[int, int, float]]:
    """Assign faces to students one-to-one; return (face_index, student_index, confidence).

    Both inputs are matrices of unit vectors (one per row). The Hungarian algorithm runs on
    the cosine-distance matrix padded with one "nobody" column per face, priced at the
    threshold distance, so a face is left unmatched rather than forced onto a poor match.
    """
    n_faces, n_students = len(face_vectors), len(student_vectors)
    if n_faces == 0 or n_students == 0:
        return []
    cost = 1.0 - np.asarray(face_vectors) @ np.asarray(student_vectors).T
    dummy = np.full((n_faces, n_faces), confidence_to_distance(min_confidence))
    padded = np.hstack((cost, dummy))
    matches = []
    for face_idx, col in zip(*linear_sum_assignment(padded)):
        if col < n_students:
            confidence = distance_to_confidence(padded[face_idx, col])
            if confidence >= min_confidence:
                matches.append((int(face_idx), int(col), confidence))
    return matches


# --- Frame quality ------------------------------------------------------------------------

def is_blurry(image: np.ndarray, threshold: float = BLUR_THRESHOLD) -> bool:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def average_hash(image: np.ndarray) -> np.ndarray:
    """64-bit average hash, as a boolean vector, for near-duplicate frame detection."""
    resized = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return (gray > gray.mean()).ravel()


class DuplicateFilter:
    """Remembers frame hashes and reports frames within DUPLICATE_HAMMING of a seen one."""

    def __init__(self, capacity: int):
        self._hashes = np.empty((max(capacity, 1), 64), dtype=bool)
        self._count = 0

    def seen(self, frame_hash: np.ndarray) -> bool:
        stored = self._hashes[:self._count]
        if self._count and ((stored != frame_hash).sum(axis=1) <= DUPLICATE_HAMMING).any():
            return True
        if self._count == len(self._hashes):
            self._hashes = np.vstack((self._hashes, np.empty_like(self._hashes)))
        self._hashes[self._count] = frame_hash
        self._count += 1
        return False


# --- Registration -------------------------------------------------------------------------

def detect_single_face(frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Return the aligned face as a FACE_SIZE image if exactly one face is found, else None.

    Raises whatever RetinaFace raises if detection itself fails.
    """
    from retinaface import RetinaFace

    # RetinaFace takes a BGR array and returns faces in RGB; convert back to BGR for ArcFace.
    # (Before 2026-12-09 the frame was passed as RGB, so registrations made earlier stored
    # embeddings of colour-swapped faces; re-register those students for best matching.)
    with _MODEL_LOCK:
        detected = RetinaFace.extract_faces(img_path=frame_bgr, align=True)
    if not isinstance(detected, list) or len(detected) != 1:
        return None
    return cv2.resize(cv2.cvtColor(detected[0], cv2.COLOR_RGB2BGR), FACE_SIZE)


@dataclass
class RegistrationResult:
    embeddings: list[list[float]] = field(default_factory=list)
    augmented: list[bool] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def extract_registration_embeddings(video_path: str) -> RegistrationResult:
    """Sample frames from a single-person video and return clean plus augmented embeddings."""
    vid = cv2.VideoCapture(video_path)
    try:
        if not vid.isOpened():
            raise MediaError(400, "Uploaded file is not a readable video.")
        frame_limit_error = MediaError(413, f"Video exceeds the {MAX_VIDEO_FRAMES}-frame processing limit.")
        if vid.get(cv2.CAP_PROP_FRAME_COUNT) > MAX_VIDEO_FRAMES:
            raise frame_limit_error

        counts = dict.fromkeys(
            ("sampled", "blurry", "duplicate", "detector_error", "no_face", "clean"), 0
        )
        duplicates = DuplicateFilter(capacity=MAX_VIDEO_FRAMES // FRAME_SKIP + 1)
        faces: list[np.ndarray] = []
        augmented: list[bool] = []

        index = 0
        while True:
            sampled = index % FRAME_SKIP == 0
            # grab() skips the colour conversion and copy for frames that are not sampled.
            if sampled:
                ok, frame = vid.read()
            else:
                ok = vid.grab()
            if not ok:
                break
            if index >= MAX_VIDEO_FRAMES:
                raise frame_limit_error
            index += 1
            if not sampled:
                continue
            if frame.shape[0] * frame.shape[1] > MAX_VIDEO_FRAME_PIXELS:
                raise MediaError(413, "Video frame dimensions exceed the processing limit.")

            counts["sampled"] += 1
            if is_blurry(frame):
                counts["blurry"] += 1
                continue
            if duplicates.seen(average_hash(frame)):
                counts["duplicate"] += 1
                continue
            try:
                face = detect_single_face(frame)
            except Exception:
                logger.exception("Face detection failed while registering video frame %s", index - 1)
                counts["detector_error"] += 1
                continue
            if face is None:
                counts["no_face"] += 1
                continue

            counts["clean"] += 1
            faces.append(face)
            augmented.append(False)
            for _ in range(AUGMENTED_COPIES):
                faces.append(augment(face))
                augmented.append(True)
    finally:
        vid.release()

    result = RegistrationResult()
    embedding_errors = 0
    for vector, is_augmented in zip(embed_faces(faces), augmented):
        if vector is None:
            embedding_errors += 1
            continue
        result.embeddings.append(vector.tolist())
        result.augmented.append(is_augmented)

    result.summary = {
        "total_candidates_sampled": counts["sampled"],
        "dropped_blurry": counts["blurry"],
        "dropped_duplicate": counts["duplicate"],
        "dropped_retinaface_error": counts["detector_error"],
        "dropped_no_face": counts["no_face"],
        "dropped_embedding_error": embedding_errors,
        "clean_faces_extracted": counts["clean"],
        "total_embeddings_saved": len(result.embeddings),
        "augmented_faces_generated": counts["clean"] * AUGMENTED_COPIES,
    }
    return result


# --- Classroom photos ---------------------------------------------------------------------

def decode_image(data: bytes) -> np.ndarray:
    """Validate an uploaded photo and decode it to a BGR array (EXIF orientation applied)."""
    try:
        with Image.open(io.BytesIO(data)) as image:  # reads the header only
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise MediaError(415, "Upload a JPEG, PNG, or WEBP image.")
            width, height = image.size
    except UnidentifiedImageError as exc:
        raise MediaError(400, "Uploaded file is not a valid image.") from exc
    except Image.DecompressionBombError as exc:
        raise MediaError(413, "Image dimensions exceed the processing limit.") from exc
    except OSError as exc:
        raise MediaError(400, "Uploaded image could not be read.") from exc

    if width * height > MAX_IMAGE_PIXELS:
        raise MediaError(413, "Image dimensions exceed the processing limit.")
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise MediaError(400, "Uploaded file is not a valid image.")
    return img


def align_and_crop(img: np.ndarray, face_area, landmarks) -> Optional[np.ndarray]:
    """Rotate a detected face so the eyes are level, crop it, resize, and boost contrast."""
    x1, y1, x2, y2 = face_area
    orig_w, orig_h = int(x2 - x1), int(y2 - y1)

    # Pad by 50% so rotation does not clip the corners.
    pad_w, pad_h = int(orig_w * 0.5), int(orig_h * 0.5)
    crop_x1, crop_y1 = max(0, int(x1 - pad_w)), max(0, int(y1 - pad_h))
    crop_x2 = min(img.shape[1], int(x2 + pad_w))
    crop_y2 = min(img.shape[0], int(y2 + pad_h))
    cropped = img[crop_y1:crop_y2, crop_x1:crop_x2]
    if cropped.shape[0] < 10 or cropped.shape[1] < 10:
        return None

    # RetinaFace names eyes from the subject's point of view; "right_eye" is on the image left.
    left_eye = (landmarks["right_eye"][0] - crop_x1, landmarks["right_eye"][1] - crop_y1)
    right_eye = (landmarks["left_eye"][0] - crop_x1, landmarks["left_eye"][1] - crop_y1)
    angle = math.degrees(math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
    eye_center = (int((left_eye[0] + right_eye[0]) / 2), int((left_eye[1] + right_eye[1]) / 2))

    rotation = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    rotated = cv2.warpAffine(cropped, rotation, (cropped.shape[1], cropped.shape[0]), flags=cv2.INTER_CUBIC)

    # Re-crop tightly around the eye centre.
    new_x1 = max(0, eye_center[0] - orig_w // 2)
    new_x2 = min(rotated.shape[1], eye_center[0] + orig_w // 2)
    new_y1 = max(0, eye_center[1] - int(orig_h * 0.4))
    new_y2 = min(rotated.shape[0], eye_center[1] + int(orig_h * 0.6))
    face = rotated[new_y1:new_y2, new_x1:new_x2]
    if face.shape[0] < 10 or face.shape[1] < 10:
        face = cropped
    face = cv2.resize(face, FACE_SIZE)

    # CLAHE on the lightness channel restores contrast on small, distant faces.
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)


@dataclass
class ClassroomResult:
    annotated: np.ndarray  # the photo with labelled boxes drawn on it
    matches: dict[int, float]  # student row index -> confidence
    faces_detected: int


@dataclass
class ClassroomFaces:
    boxes: list[tuple[int, int, int, int]]  # every detected face, in original-image coordinates
    faces: list[np.ndarray]  # aligned FACE_SIZE crops of the faces large enough to embed
    box_index: list[int]  # faces[i] was cut from boxes[box_index[i]]


def detect_classroom_faces(img: np.ndarray) -> ClassroomFaces:
    """Detect every face in a BGR classroom photo and return aligned crops ready for ArcFace."""
    scale = min(MAX_IMAGE_LONG_EDGE / max(img.shape[:2]), MAX_UPSCALE)
    img_large = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    from retinaface import RetinaFace

    with _MODEL_LOCK:
        detected = RetinaFace.detect_faces(img_large, threshold=DETECTION_THRESHOLD)
    if not isinstance(detected, dict):
        detected = {}

    boxes: list[tuple[int, int, int, int]] = []
    aligned_faces: list[np.ndarray] = []
    face_box_index: list[int] = []  # aligned_faces[i] belongs to boxes[face_box_index[i]]
    for face_data in detected.values():
        lx1, ly1, lx2, ly2 = face_data["facial_area"]
        # Box in original-image coordinates, for drawing.
        boxes.append((
            max(0, int(lx1 / scale)), max(0, int(ly1 / scale)),
            min(img.shape[1], int(lx2 / scale)), min(img.shape[0], int(ly2 / scale)),
        ))

        lx1, ly1 = max(0, lx1), max(0, ly1)
        lx2, ly2 = min(img_large.shape[1], lx2), min(img_large.shape[0], ly2)
        crop = img_large[ly1:ly2, lx1:lx2]
        if crop.shape[0] < 10 or crop.shape[1] < 10:
            continue
        try:
            aligned = align_and_crop(img_large, (lx1, ly1, lx2, ly2), face_data["landmarks"])
        except Exception:
            logger.exception("Face alignment failed; using the detected face crop.")
            aligned = None
        aligned_faces.append(cv2.resize(aligned if aligned is not None else crop, FACE_SIZE))
        face_box_index.append(len(boxes) - 1)
    return ClassroomFaces(boxes=boxes, faces=aligned_faces, box_index=face_box_index)


def analyze_classroom_photo(
    data: bytes,
    student_vectors: np.ndarray,
    student_names: Sequence[str],
) -> ClassroomResult:
    """Detect every face in a classroom photo and match the faces to registered students."""
    img = decode_image(data)
    detection = detect_classroom_faces(img)
    boxes = detection.boxes

    embedded = [
        (box, vec) for box, vec in zip(detection.box_index, embed_faces(detection.faces)) if vec is not None
    ]
    face_vectors = np.array([vec for _, vec in embedded]).reshape(-1, EMBEDDING_DIM)

    labels = {i: ("Unknown", (0, 0, 255)) for i in range(len(boxes))}
    matches: dict[int, float] = {}
    for face_idx, student_idx, confidence in match_faces(face_vectors, student_vectors):
        matches[student_idx] = confidence
        labels[embedded[face_idx][0]] = (f"{student_names[student_idx]} ({confidence:.1f}%)", (0, 255, 0))

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        label, color = labels[i]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return ClassroomResult(annotated=img, matches=matches, faces_detected=len(boxes))
