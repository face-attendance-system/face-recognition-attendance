"""Offline registration: extract faces from a video, save them, embed them, and upload.

Configure with environment variables (see README) and run from the project directory:
    python scripts/data_collection.py
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import face_pipeline as fp  # noqa: E402

VIDEO_PATH = os.getenv("VIDEO_PATH", "")
STUDENT_NAME = os.getenv("STUDENT_NAME", "")
ENROLLMENT_NUM = os.getenv("ENROLLMENT_NUM", "")
OUTPUT_FOLDER = os.getenv("OUTPUT_FOLDER", str(Path("dataset") / STUDENT_NAME))
ATTENDANCE_API_URL = os.getenv("ATTENDANCE_API_URL", "http://127.0.0.1:8000")
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
# true: replace an existing student's face data (attendance history is kept) instead of registering.
REPLACE_EXISTING = os.getenv("REPLACE_EXISTING", "false").lower() == "true"


def save_image(path: str, image: np.ndarray) -> None:
    if not cv2.imwrite(path, image):
        raise OSError(f"Could not save extracted face: {path}")


def process_video() -> int:
    """Save clean and augmented face crops to OUTPUT_FOLDER; return the number of clean faces."""
    if not VIDEO_PATH or not os.path.isfile(VIDEO_PATH):
        raise FileNotFoundError("Set VIDEO_PATH to an existing video file.")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    vid = cv2.VideoCapture(VIDEO_PATH)
    if not vid.isOpened():
        print("FATAL: could not open the video file. Check the path.")
        vid.release()
        return 0
    total_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    print(
        f"Video: {total_frames} frames, {vid.get(cv2.CAP_PROP_FPS):.1f} FPS, "
        f"{int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))}; "
        f"sampling ~{total_frames // fp.FRAME_SKIP} frames (every {fp.FRAME_SKIP}th)."
    )

    counts = dict.fromkeys(("sampled", "blurry", "duplicate", "detector_error", "no_face"), 0)
    duplicates = fp.DuplicateFilter(capacity=fp.MAX_VIDEO_FRAMES // fp.FRAME_SKIP + 1)
    saved = 0
    index = 0
    print(f"Starting extraction for {STUDENT_NAME}...")
    try:
        while True:
            sampled = index % fp.FRAME_SKIP == 0
            ok, frame = vid.read() if sampled else (vid.grab(), None)
            if not ok:
                break
            if index >= fp.MAX_VIDEO_FRAMES:
                print(f"Video exceeds the {fp.MAX_VIDEO_FRAMES}-frame processing limit.")
                return 0
            index += 1
            if not sampled:
                continue

            counts["sampled"] += 1
            variance = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            if variance < fp.BLUR_THRESHOLD:
                print(f"  [BLUR] frame {index - 1}: variance {variance:.2f} < {fp.BLUR_THRESHOLD}")
                counts["blurry"] += 1
                continue
            if duplicates.seen(fp.average_hash(frame)):
                counts["duplicate"] += 1
                continue
            try:
                face = fp.detect_single_face(frame)
            except Exception as exc:
                print(f"  [RETINAFACE ERROR] frame {index - 1}: {exc}")
                counts["detector_error"] += 1
                continue
            if face is None:
                print(f"  [FACE COUNT] frame {index - 1}: expected exactly one face.")
                counts["no_face"] += 1
                continue

            save_image(os.path.join(OUTPUT_FOLDER, f"clean_{saved}.jpg"), face)
            for aug_idx in range(fp.AUGMENTED_COPIES):
                save_image(os.path.join(OUTPUT_FOLDER, f"aug_{saved}_{aug_idx}.jpg"), fp.augment(face))
            print(f"  [SAVED] frame {index - 1} -> clean_{saved}.jpg (variance {variance:.2f})")
            saved += 1
    finally:
        vid.release()

    print("\n" + "=" * 50)
    print(f"  EXTRACTION SUMMARY for {STUDENT_NAME}")
    print("=" * 50)
    print(f"  Total frames in video   : {total_frames}")
    print(f"  Candidate frames sampled: {counts['sampled']}")
    print(f"  Dropped - blurry        : {counts['blurry']}")
    print(f"  Dropped - duplicate     : {counts['duplicate']}")
    print(f"  Dropped - RetinaFace err: {counts['detector_error']}")
    print(f"  Dropped - not one face  : {counts['no_face']}")
    print(f"  Saved (clean)           : {saved}")
    print(f"  Saved (augmented)       : {saved * fp.AUGMENTED_COPIES}")
    print("=" * 50 + "\n")
    return saved


def generate_embeddings() -> list[list[float]]:
    """Embed every saved face crop in OUTPUT_FOLDER, in batches."""
    print("Generating ArcFace embeddings...")
    filenames = sorted(name for name in os.listdir(OUTPUT_FOLDER) if name.endswith(".jpg"))
    images, kept = [], []
    for name in filenames:
        image = cv2.imread(os.path.join(OUTPUT_FOLDER, name))
        if image is None:
            print(f"Skipping {name}: could not read the image.")
            continue
        images.append(image)
        kept.append(name)

    embeddings = []
    for name, vector in zip(kept, fp.embed_faces(images)):
        if vector is None:
            print(f"Skipping {name}: no usable embedding.")
            continue
        embeddings.append(vector.tolist())

    if embeddings:
        norms = np.linalg.norm(np.asarray(embeddings), axis=1)
        print(f"Generated {len(embeddings)} normalized embeddings "
              f"(dims {len(embeddings[0])}, L2 norms {norms.min():.6f}-{norms.max():.6f}).")
    return embeddings


def upload(embeddings: list[list[float]]) -> None:
    if REPLACE_EXISTING:
        endpoint, payload = "re-enroll", {"enrollment_number": ENROLLMENT_NUM, "face_embeddings": embeddings}
    else:
        endpoint = "register"
        payload = {"name": STUDENT_NAME, "enrollment_number": ENROLLMENT_NUM, "face_embeddings": embeddings}
    base_url = ATTENDANCE_API_URL.rstrip("/")
    with requests.Session() as session:  # the server must be running
        login = session.post(
            f"{base_url}/auth/login",
            json={"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD},
            timeout=30,
        )
        if not login.ok:
            raise RuntimeError(f"Attendance API login failed ({login.status_code}).")
        response = session.post(f"{base_url}/{endpoint}/", json=payload, timeout=60)

    if response.ok:
        print("Success:", response.json())
    elif response.status_code == 409:
        print("Duplicate student:", response.json()["detail"])
        print("To replace this student's face data, rerun with REPLACE_EXISTING=true.")
    elif response.status_code == 404 and REPLACE_EXISTING:
        print("Unknown student:", response.json()["detail"])
    else:
        print(f"Failed ({response.status_code}):", response.text)


if __name__ == "__main__":
    if not STUDENT_NAME or not ENROLLMENT_NUM:
        raise SystemExit("Set STUDENT_NAME and ENROLLMENT_NUM before running this script.")
    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        raise SystemExit("Set ADMIN_USERNAME and ADMIN_PASSWORD to sign in to the attendance API.")
    if not ATTENDANCE_API_URL.startswith(("http://", "https://")):
        raise SystemExit("ATTENDANCE_API_URL must start with http:// or https://.")

    if process_video() > 0:
        embeddings = generate_embeddings()
        if embeddings:
            print("\nUploading to the attendance API...")
            upload(embeddings)
        else:
            print("\nNo usable embeddings; nothing uploaded.")
    else:
        print("\nNo faces were saved; embeddings skipped. Fix the extraction stage first.")
