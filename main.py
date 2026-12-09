import asyncio
import os
import tempfile
import hmac
import re
import secrets
import logging
import cv2
import numpy as np
import albumentations as A
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.sql import func
from retinaface import RetinaFace
from deepface import DeepFace
from fastapi.responses import FileResponse
from starlette.middleware.sessions import SessionMiddleware
from starlette.concurrency import run_in_threadpool
import math
import uuid
import schemas
from scipy.optimize import linear_sum_assignment
import scipy.spatial
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from sqlalchemy.exc import IntegrityError
# Import your local database and models
import models
from database import engine, Base, get_db
from repository import StudentRepository

app = FastAPI(title="Automated Attendance Portal")
logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
PROOFS_DIR = STATIC_DIR / "proofs"
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")
SESSION_SECRET = os.getenv("SESSION_SECRET")
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET or secrets.token_hex(32),
    session_cookie="attendance_session",
    max_age=8 * 60 * 60,
    same_site="strict",
    https_only=os.getenv("COOKIE_SECURE", "true").lower() == "true",
)

@app.get("/")
async def serve_frontend():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/attendance")
@app.get("/static/attendance.html")
async def serve_attendance_frontend():
    return FileResponse(STATIC_DIR / "attendance.html")

@app.get("/auth.js")
async def serve_auth_script():
    return FileResponse(STATIC_DIR / "auth.js", media_type="application/javascript")

def require_admin(request: Request) -> None:
    if not request.session.get("authenticated"):
        raise HTTPException(status_code=401, detail="Please sign in to continue.")

@app.post("/auth/login")
async def login(data: schemas.AdminLogin, request: Request):
    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        raise HTTPException(status_code=503, detail="Admin login is not configured.")
    if not (
        hmac.compare_digest(data.username.encode("utf-8"), ADMIN_USERNAME.encode("utf-8"))
        and hmac.compare_digest(data.password.encode("utf-8"), ADMIN_PASSWORD.encode("utf-8"))
    ):
        raise HTTPException(status_code=401, detail="Incorrect username or password.")
    request.session.clear()
    request.session["authenticated"] = True
    return {"authenticated": True}

@app.get("/auth/session")
async def session_status(request: Request):
    return {"authenticated": bool(request.session.get("authenticated"))}

@app.post("/auth/logout")
async def logout(request: Request):
    request.session.clear()
    return {"authenticated": False}

@app.get("/proofs/{filename}")
async def serve_proof(filename: str, _: None = Depends(require_admin)):
    if not re.fullmatch(r"session_[0-9a-f]{32}\.jpg", filename):
        raise HTTPException(status_code=404, detail="Proof image not found.")
    proof_path = PROOFS_DIR / filename
    if not proof_path.is_file():
        raise HTTPException(status_code=404, detail="Proof image not found.")
    return FileResponse(proof_path, media_type="image/jpeg")

@app.get("/static/proofs/{filename}")
async def serve_legacy_proof(filename: str, _: None = Depends(require_admin)):
    return await serve_proof(filename)

# --- 1. CONFIGURATION & HELPERS ---
BLUR_THRESHOLD = 10.0
FRAME_SKIP = 10
MIN_CONFIDENCE = 68.0
MAX_VIDEO_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
MAX_IMAGE_LONG_EDGE = 4_000
MAX_VIDEO_FRAMES = 1_800
MAX_VIDEO_FRAME_PIXELS = 12_000_000
FACE_MODEL_LOCK = asyncio.Lock()

augmentor = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.GaussianBlur(blur_limit=(3, 3), p=0.3),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.3),
])


def is_blurry(image, threshold=BLUR_THRESHOLD):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold

def get_image_hash(image):
    resized = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    avg = gray.mean()
    return np.where(gray > avg, 1, 0).flatten()

def hamming_distance(hash1, hash2):
    return np.sum(hash1!= hash2)

def normalize_embedding(values) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("Face embedding must contain 512 finite values.")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Face embedding must have a non-zero norm.")
    return vector / norm

async def run_face_model(function, *args, **kwargs):
    async with FACE_MODEL_LOCK:
        return await run_in_threadpool(function, *args, **kwargs)

async def save_upload(upload: UploadFile, suffix: str, max_bytes: int) -> str:
    temp_path = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            while chunk := await upload.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file exceeds the {max_bytes // (1024 * 1024)} MB limit.",
                    )
                temp_file.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        return temp_path
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    finally:
        await upload.close()

# --- 2. STARTUP EVENT ---
@app.on_event("startup")
async def startup():
    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        raise RuntimeError("Set ADMIN_USERNAME and ADMIN_PASSWORD before starting the application.")
    if len(ADMIN_PASSWORD) < 12:
        raise RuntimeError("ADMIN_PASSWORD must contain at least 12 characters.")
    if not SESSION_SECRET or len(SESSION_SECRET) < 32:
        raise RuntimeError("Set SESSION_SECRET to a random value of at least 32 characters.")
    if os.getenv("COOKIE_SECURE", "true").lower() != "true" and os.getenv("APP_ENV", "").lower() == "production":
        raise RuntimeError("COOKIE_SECURE must be true in production.")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

@app.post("/register/")
async def register_student(
    student: schemas.StudentRegisterBase,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(require_admin),
):
    result = await db.execute(
        select(models.Student.id).where(
            models.Student.enrollment_number == student.enrollment_number
        )
    )
    if result.scalars().first() is not None:
        raise HTTPException(status_code=409, detail="Student with this enrollment number already exists.")

    try:
        new_student = await StudentRepository.create_student(
            db,
            student.name,
            student.enrollment_number,
            student.face_embeddings,
        )
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Student with this enrollment number already exists.",
        ) from exc

    return {
        "status": "success",
        "id": new_student.id,
        "name": new_student.name,
        "enrollment_number": new_student.enrollment_number,
        "total_embeddings_saved": len(student.face_embeddings),
    }

@app.post("/recognize/")
async def recognize_student(
    probe: schemas.ProbeRequest,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(require_admin),
):
    distance_expr = models.StudentEmbedding.embedding.cosine_distance(probe.face_embedding)
    stmt = (
        select(models.Student, distance_expr.label("distance"))
        .join(models.StudentEmbedding, models.Student.id == models.StudentEmbedding.student_id)
        .order_by(distance_expr)
        .limit(1)
    )
    result = await db.execute(stmt)
    match = result.first()
    if match is None:
        return {"match_found": False}

    student, distance = match
    cosine_similarity = max(-1.0, min(1.0, 1.0 - float(distance)))
    angle = math.acos(cosine_similarity)
    confidence = (1.0 - (angle / math.pi)) * 100.0
    if confidence < MIN_CONFIDENCE:
        return {"match_found": False}

    return {
        "match_found": True,
        "student_name": student.name,
        "enrollment_number": student.enrollment_number,
        "confidence_score": round(confidence, 2),
    }

# --- 3. THE REGISTRATION ENDPOINT ---
@app.post("/register-video/")
async def register_student_video(
    name: str = Form(...),
    enrollment_number: str = Form(...),
    video_file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    _: None = Depends(require_admin),
):
    name = name.strip()
    enrollment_number = enrollment_number.strip()
    if not name or len(name) > 200 or not enrollment_number or len(enrollment_number) > 100:
        raise HTTPException(
            status_code=422,
            detail="Name must be 1-200 characters and enrollment number must be 1-100 characters.",
        )

    # 3a. Check if student already exists in the database
    result = await db.execute(select(models.Student).where(models.Student.enrollment_number == enrollment_number))
    existing_student = result.scalars().first()
    if existing_student:
        raise HTTPException(status_code=409, detail="Student with this enrollment number already exists.")

    # 3b. Save uploaded video to a temporary file (Required for OpenCV)
    temp_video_path = await save_upload(video_file, ".mp4", MAX_VIDEO_UPLOAD_BYTES)

    # 3c. Process the video and generate embeddings
    embeddings_list = []
    hash_history = []
    count = 0

    # ── DIAGNOSTIC: Counters for each filter stage ────────────────────────────
    total_candidates  = 0   # frames that reached processing (passed FRAME_SKIP)
    dropped_blur      = 0
    dropped_duplicate = 0
    dropped_retinaface_error = 0
    dropped_no_face   = 0
    dropped_embedding_error = 0
    clean_faces_saved = 0
    # ──────────────────────────────────────────────────────────────────────────

    try:
        vid = cv2.VideoCapture(temp_video_path)
        if not vid.isOpened():
            raise HTTPException(status_code=400, detail="Uploaded file is not a readable video.")
        if vid.get(cv2.CAP_PROP_FRAME_COUNT) > MAX_VIDEO_FRAMES:
            raise HTTPException(
                status_code=413,
                detail=f"Video exceeds the {MAX_VIDEO_FRAMES}-frame processing limit.",
            )
        while True:
            success, frame = vid.read()
            if not success:
                break
            if count >= MAX_VIDEO_FRAMES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Video exceeds the {MAX_VIDEO_FRAMES}-frame processing limit.",
                )
            if frame.shape[0] * frame.shape[1] > MAX_VIDEO_FRAME_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Video frame dimensions exceed the processing limit.",
                )

            if count % FRAME_SKIP == 0:
                total_candidates += 1
                # Filter Blurry
                if is_blurry(frame):
                    dropped_blur += 1
                    count += 1
                    continue

                # Filter Duplicates
                current_hash = get_image_hash(frame)
                is_duplicate = any(hamming_distance(current_hash, prev_hash) <= 2 for prev_hash in hash_history)
                if is_duplicate:
                    dropped_duplicate += 1
                    count += 1
                    continue

                hash_history.append(current_hash)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Detect and Align with RetinaFace
                try:
                    detected_faces = await run_face_model(
                        RetinaFace.extract_faces,
                        img_path=rgb_frame,
                        align=True,
                    )
                except Exception:
                    logger.exception("Face detection failed while registering video frame %s", count)
                    dropped_retinaface_error += 1
                    count += 1
                    continue

                if not isinstance(detected_faces, list) or len(detected_faces) != 1:
                    dropped_no_face += 1
                    count += 1
                    continue

                aligned_face = detected_faces[0]
                bgr_face = cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR)
                bgr_face = cv2.resize(bgr_face, (112, 112))

                # Augmentation Array
                faces_to_embed = [bgr_face]
                clean_faces_saved += 1

                for _ in range(2):
                    augmented = augmentor(image=bgr_face)['image']
                    faces_to_embed.append(augmented)

                # Extract Embeddings directly from memory array
                for face_img in faces_to_embed:
                    try:
                        # DeepFace accepts NumPy arrays directly, eliminating disk write/read time
                        embedding_objs = await run_face_model(
                            DeepFace.represent,
                            img_path=face_img,
                            model_name="ArcFace",
                            enforce_detection=False,
                        )
                        normalized_vector = normalize_embedding(embedding_objs[0]["embedding"])
                        embeddings_list.append(normalized_vector.tolist())
                    except Exception:
                        logger.exception("Embedding extraction failed for registration frame %s", count)
                        dropped_embedding_error += 1

            count += 1
    finally:
        if "vid" in locals():
            vid.release()
        # 3d. Always clean up and delete the temporary video file
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)

    # 3e. Failsafe if video was completely blurry or invalid
    if not embeddings_list:
        raise HTTPException(status_code=400, detail="Could not extract any valid face embeddings from the video.")

    # 3f. Save to PostgreSQL Database
    try:
        new_student = await StudentRepository.create_student(
            db,
            name,
            enrollment_number,
            embeddings_list,
        )
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Student with this enrollment number already exists.",
        ) from exc

    return {
    "status": "success",
    "name": new_student.name,
    "total_embeddings_saved": len(embeddings_list),
    "summary": {
        "total_candidates_sampled" : total_candidates,
        "dropped_blurry"           : dropped_blur,
        "dropped_duplicate"        : dropped_duplicate,
        "dropped_retinaface_error" : dropped_retinaface_error,
        "dropped_no_face"          : dropped_no_face,
        "dropped_embedding_error"  : dropped_embedding_error,
        "clean_faces_extracted"    : total_candidates - dropped_blur - dropped_duplicate - dropped_retinaface_error - dropped_no_face,
        "total_embeddings_saved"   : len(embeddings_list),
        "augmented_faces_generated" : clean_faces_saved * 2
    }
}

def align_and_crop(img_large, face_area, landmarks):
    lx1, ly1, lx2, ly2 = face_area
    orig_w = int(lx2 - lx1)
    orig_h = int(ly2 - ly1)

    # 1. Pad by 50% to prevent corner clipping during rotation
    pad_w = int(orig_w * 0.5)
    pad_h = int(orig_h * 0.5)

    crop_x1 = max(0, int(lx1 - pad_w))
    crop_y1 = max(0, int(ly1 - pad_h))
    crop_x2 = min(img_large.shape[1], int(lx2 + pad_w))
    crop_y2 = min(img_large.shape[0], int(ly2 + pad_h))          # FIX 1: shape[0]

    cropped = img_large[crop_y1:crop_y2, crop_x1:crop_x2].copy()

    if cropped.shape[0] < 10 or cropped.shape[1] < 10:            # FIX 2: shape[0]
        return None

    # 2. Localize landmarks relative to the padded crop
    visual_left_eye  = landmarks["right_eye"]
    visual_right_eye = landmarks["left_eye"]

    left_eye  = (visual_left_eye[0]  - crop_x1, visual_left_eye[1]  - crop_y1)   # FIX 3
    right_eye = (visual_right_eye[0] - crop_x1, visual_right_eye[1] - crop_y1)   # FIX 4

    # 3. Calculate angle
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]                               # FIX 5: [0]
    angle = math.degrees(math.atan2(dy, dx))

    # 4. Find the Eye Center
    eye_center = (
        int((left_eye[0] + right_eye[0]) / 2),                   # FIX 6: [0]
        int((left_eye[1] + right_eye[1]) / 2)
    )

    # 5. Rotate the padded image
    M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    rotated = cv2.warpAffine(
        cropped, M,
        (cropped.shape[1], cropped.shape[0]),                     # FIX 7: shape[0]
        flags=cv2.INTER_CUBIC
    )

    # 6. Re-crop tightly, anchored around the eye center
    new_x1 = max(0, eye_center[0] - orig_w // 2)                 # FIX 8: eye_center[0]
    new_x2 = min(rotated.shape[1], eye_center[0] + orig_w // 2)  # FIX 9: eye_center[0]
    new_y1 = max(0, eye_center[1] - int(orig_h * 0.4))
    new_y2 = min(rotated.shape[0], eye_center[1] + int(orig_h * 0.6))  # FIX 10: shape[0]

    final_face = rotated[new_y1:new_y2, new_x1:new_x2]

    # Failsafe resize
    if final_face.shape[0] < 10 or final_face.shape[1] < 10:     # FIX 11: shape[0]
        final_face = cv2.resize(cropped, (112, 112))
    else:
        final_face = cv2.resize(final_face, (112, 112))

    # 7. Apply CLAHE to restore contrast on small back-row faces
    lab = cv2.cvtColor(final_face, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    final_face = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    return final_face


@app.post("/analyze-group-photo/")
async def analyze_group_photo(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    _: None = Depends(require_admin),
):
    PROOFS_DIR.mkdir(parents=True, exist_ok=True)

    temp_img_path = await save_upload(file, ".jpg", MAX_IMAGE_UPLOAD_BYTES)

    try:
        # 1. Fetch and aggregate embeddings from PostgreSQL using pgvector's AVG()
        stmt = (
            select(
                models.Student.id,
                models.Student.name,
                models.Student.enrollment_number,
                func.avg(models.StudentEmbedding.embedding).label("avg_embedding")
            )
          .join(models.StudentEmbedding, models.Student.id == models.StudentEmbedding.student_id)
          .group_by(models.Student.id)
        )

        result = await db.execute(stmt)
        aggregated_students = result.all()
        if not aggregated_students:
            raise HTTPException(
                status_code=409,
                detail="Register at least one student before analyzing attendance.",
            )

        unique_students_ids = []
        unique_students_vectors = []
        checklist = {}

        # 2. Parse the vectors and build the UI checklist
        for row in aggregated_students:
            try:
                normalized_avg_vec = normalize_embedding(row.avg_embedding)
            except (TypeError, ValueError):
                logger.warning("Skipping invalid average embedding for student ID %s", row.id)
                continue

            unique_students_ids.append(row.id)
            unique_students_vectors.append(normalized_avg_vec)

            checklist[row.id] = {
                "student_id": row.id,
                "name": row.name,
                "enrollment_number": row.enrollment_number,
                "is_present": False,
                "confidence_score": 0.0
            }

        # 3. Read image and UPSCALE to catch small/occluded faces in the back rows
        try:
            with Image.open(temp_img_path) as uploaded_image:
                if uploaded_image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise HTTPException(
                        status_code=415,
                        detail="Upload a JPEG, PNG, or WEBP image.",
                    )
                width, height = uploaded_image.size
        except UnidentifiedImageError as exc:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc
        except Image.DecompressionBombError as exc:
            raise HTTPException(status_code=413, detail="Image dimensions exceed the processing limit.") from exc
        except OSError as exc:
            raise HTTPException(status_code=400, detail="Uploaded image could not be read.") from exc

        if width * height > MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail="Image dimensions exceed the processing limit.")

        img = cv2.imread(temp_img_path)
        if img is None:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

        scale_factor = min(MAX_IMAGE_LONG_EDGE / max(img.shape[:2]), 2.5)
        img_large = cv2.resize(img, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_large:
            temp_large_path = temp_large.name
        try:
            if not cv2.imwrite(temp_large_path, img_large):
                raise HTTPException(status_code=500, detail="Failed to prepare image for face detection.")
            detected_faces = await run_face_model(
                RetinaFace.detect_faces,
                temp_large_path,
                threshold=0.5,
            )
        finally:
            if os.path.exists(temp_large_path):
                os.remove(temp_large_path)

        # 4. Unified drawing list and embedding extraction
        face_boxes = []
        face_embeddings = []
        box_indices = [] # Maps the embedding index back to the face_boxes list

        if isinstance(detected_faces, dict):
            for face_data in detected_faces.values():
                lx1, ly1, lx2, ly2 = face_data["facial_area"]

                # Scale coordinates back down to the original image size for drawing
                x1, y1 = int(lx1 / scale_factor), int(ly1 / scale_factor)
                x2, y2 = int(lx2 / scale_factor), int(ly2 / scale_factor)

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)

                box_idx = len(face_boxes)
                face_boxes.append({
                    "coords": (x1, y1, x2, y2),
                    "label": "Unknown",
                    "color": (0, 0, 255)
                })

                # Prevent out-of-bounds cropping on the large image
                lx1, ly1 = max(0, lx1), max(0, ly1)
                lx2, ly2 = min(img_large.shape[1], lx2), min(img_large.shape[0], ly2)

                cropped_bgr = img_large[ly1:ly2, lx1:lx2].copy()

                if cropped_bgr.shape[0] < 10 or cropped_bgr.shape[1] < 10:
                    continue

                landmarks = face_data["landmarks"]
                try:
                    aligned_bgr = align_and_crop(
                        img_large,
                        (lx1, ly1, lx2, ly2),
                        landmarks,
                    )
                    if aligned_bgr is None:
                        aligned_bgr = cropped_bgr
                except Exception:
                    logger.exception("Face alignment failed; using the detected face crop.")
                    aligned_bgr = cropped_bgr # Fallback only if calculation fails

                # Standardize resolution for ArcFace
                aligned_bgr = cv2.resize(aligned_bgr, (112, 112))

                try:
                    # Pass the perfectly ALIGNED face to DeepFace
                    emb_objs = await run_face_model(
                        DeepFace.represent,
                        img_path=aligned_bgr,
                        model_name="ArcFace",
                        enforce_detection=False,
                    )
                    normalized_vector = normalize_embedding(emb_objs[0]["embedding"])

                    face_embeddings.append(normalized_vector)
                    box_indices.append(box_idx)
                except Exception:
                    logger.exception("Embedding extraction failed for detected classroom face.")
                    continue


# 5. Build Cost Matrix and run Hungarian Algorithm
        if len(face_embeddings) > 0 and len(unique_students_vectors) > 0:
            # Define your minimum confidence threshold
            # Convert confidence percentage back to cosine distance for the matrix
            min_angle = (1.0 - (MIN_CONFIDENCE / 100.0)) * math.pi
            threshold_distance = 1.0 - math.cos(min_angle)

            # Create the real cost matrix
            cost_matrix = np.zeros((len(face_embeddings), len(unique_students_vectors)))
            for i, face_vec in enumerate(face_embeddings):
                for j, student_vec in enumerate(unique_students_vectors):
                    cost_matrix[i, j] = scipy.spatial.distance.cosine(face_vec, student_vec)

            # THE FIX: Create a Dummy Matrix and pad the original matrix
            # We add N dummy columns, each with a fixed distance cost equal to our threshold
            dummy_matrix = np.full((len(face_embeddings), len(face_embeddings)), threshold_distance)
            padded_cost_matrix = np.hstack((cost_matrix, dummy_matrix))

            # Run Hungarian algorithm on the padded matrix
            row_indices, col_indices = linear_sum_assignment(padded_cost_matrix)

            # 6. Process Optimal Matches and UPGRADE to Green Boxes
            for row_idx, col_idx in zip(row_indices, col_indices):
                # Check if the algorithm assigned the face to a REAL student or a DUMMY
                if col_idx < len(unique_students_ids):
                    distance = padded_cost_matrix[row_idx, col_idx]
                    student_id = unique_students_ids[col_idx]
                    actual_box_idx = box_indices[row_idx]

                    cos_sim = max(-1.0, min(1.0, 1.0 - distance))
                    angle = math.acos(cos_sim)
                    confidence = (1.0 - (angle / math.pi)) * 100.0

                    # Double check the confidence passes the threshold
                    if confidence >= MIN_CONFIDENCE:
                        student_info = checklist[student_id]
                        student_info["is_present"] = True
                        student_info["confidence_score"] = round(confidence, 2)

                        face_boxes[actual_box_idx]["label"] = f"{student_info['name']} ({confidence:.1f}%)"
                        face_boxes[actual_box_idx]["color"] = (0, 255, 0)

        # 7. Draw ALL boxes cleanly in one single pass
        for box in face_boxes:
            x1, y1, x2, y2 = box["coords"]
            color = box["color"]
            label = box["label"]

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 8. Save and Return
        proof_filename = f"session_{uuid.uuid4().hex}.jpg"
        proof_filepath = PROOFS_DIR / proof_filename
        if not cv2.imwrite(str(proof_filepath), img):
            raise HTTPException(status_code=500, detail="Failed to save analyzed image.")

        proof_url = f"/proofs/{proof_filename}"

        return {
            "status": "success",
            "proof_image_url": proof_url,
            "checklist": list(checklist.values())
        }

    finally:
        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)

@app.post("/submit-attendance/")
async def submit_attendance(
    data: schemas.AttendanceSubmit,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(require_admin),
):
    student_ids = [record.student_id for record in data.records]
    if len(student_ids) != len(set(student_ids)):
        raise HTTPException(status_code=422, detail="Each student may appear only once per attendance session.")
    proof_filename = data.proof_image_url.rsplit("/", 1)[-1]
    if not (PROOFS_DIR / proof_filename).is_file():
        raise HTTPException(status_code=404, detail="Attendance proof image was not found.")

    new_session = models.AttendanceSession(
        subject_name=data.subject_name,
        proof_image_path=data.proof_image_url,
    )
    try:
        async with db.begin():
            db.add(new_session)
            await db.flush()

            if student_ids:
                result = await db.execute(
                    select(models.Student.id).where(models.Student.id.in_(student_ids))
                )
                found_ids = set(result.scalars().all())
                missing_ids = set(student_ids) - found_ids
                if missing_ids:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Unknown student ID(s): {', '.join(map(str, sorted(missing_ids)))}",
                    )

            db.add_all([
                models.AttendanceLog(
                    session_id=new_session.id,
                    student_id=record.student_id,
                    is_present=record.is_present,
                    confidence_score=record.confidence_score,
                )
                for record in data.records
            ])
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail="Attendance could not be saved because a referenced record conflicts with the database.",
        ) from exc

    return {"status": "success", "message": "Attendance successfully recorded.", "session_id": new_session.id}