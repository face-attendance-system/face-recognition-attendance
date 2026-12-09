import asyncio
import hmac
import logging
import os
import re
import secrets
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pgvector.sqlalchemy import Vector
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import func
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware

import face_pipeline
import models
import schemas
from database import Base, engine, get_db
from repository import StudentRepository

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
PROOFS_DIR = STATIC_DIR / "proofs"
PROOF_FILENAME = re.compile(r"session_[0-9a-f]{32}\.jpg")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")
SESSION_SECRET = os.getenv("SESSION_SECRET")
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true").lower() == "true"

MAX_VIDEO_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_UPLOAD_BYTES = 15 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
DUPLICATE_STUDENT = "Student with this enrollment number already exists."
UNKNOWN_STUDENT = "No student with this enrollment number is registered."
NO_FACES_FOUND = "Could not extract any valid face embeddings from the video."


def validate_settings() -> None:
    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        raise RuntimeError("Set ADMIN_USERNAME and ADMIN_PASSWORD before starting the application.")
    if len(ADMIN_PASSWORD) < 12:
        raise RuntimeError("ADMIN_PASSWORD must contain at least 12 characters.")
    if not SESSION_SECRET or len(SESSION_SECRET) < 32:
        raise RuntimeError("Set SESSION_SECRET to a random value of at least 32 characters.")
    if not COOKIE_SECURE and os.getenv("APP_ENV", "").lower() == "production":
        raise RuntimeError("COOKIE_SECURE must be true in production.")


def _log_warm_up_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.error("Face model warm-up failed; models will load on first use.", exc_info=task.exception())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_settings()
    PROOFS_DIR.mkdir(parents=True, exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    # Load the TensorFlow models in the background so the first request is not slow.
    warm_up = asyncio.create_task(run_in_threadpool(face_pipeline.warm_up_models))
    warm_up.add_done_callback(_log_warm_up_failure)
    yield
    warm_up.cancel()
    await engine.dispose()


app = FastAPI(title="Automated Attendance Portal", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET or secrets.token_hex(32),
    session_cookie="attendance_session",
    max_age=8 * 60 * 60,
    same_site="strict",
    https_only=COOKIE_SECURE,
)


# --- Pages and authentication -------------------------------------------------------------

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
    # Evaluate both comparisons so timing does not reveal which field was wrong.
    username_ok = hmac.compare_digest(data.username.encode(), ADMIN_USERNAME.encode())
    password_ok = hmac.compare_digest(data.password.encode(), ADMIN_PASSWORD.encode())
    if not (username_ok and password_ok):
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


@app.get("/proofs/{filename}", dependencies=[Depends(require_admin)])
@app.get("/static/proofs/{filename}", dependencies=[Depends(require_admin)])
async def serve_proof(filename: str):
    proof_path = PROOFS_DIR / filename
    if not PROOF_FILENAME.fullmatch(filename) or not proof_path.is_file():
        raise HTTPException(status_code=404, detail="Proof image not found.")
    return FileResponse(proof_path, media_type="image/jpeg")


# --- Upload helpers -----------------------------------------------------------------------

def _too_large(max_bytes: int) -> HTTPException:
    return HTTPException(
        status_code=413,
        detail=f"Uploaded file exceeds the {max_bytes // (1024 * 1024)} MB limit.",
    )


async def read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload into memory, enforcing the size limit while streaming."""
    buffer = bytearray()
    try:
        while chunk := await upload.read(UPLOAD_CHUNK_BYTES):
            buffer += chunk
            if len(buffer) > max_bytes:
                raise _too_large(max_bytes)
    finally:
        await upload.close()
    if not buffer:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return bytes(buffer)


async def save_upload(upload: UploadFile, suffix: str, max_bytes: int) -> str:
    """Stream an upload to a temporary file (OpenCV needs a path for video) and return it."""
    temp_path = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            while chunk := await upload.read(UPLOAD_CHUNK_BYTES):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise _too_large(max_bytes)
                temp_file.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        return temp_path
    except BaseException:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    finally:
        await upload.close()


async def run_pipeline(function, *args):
    """Run CPU-bound face work in a worker thread, translating media errors to HTTP errors."""
    try:
        return await run_in_threadpool(function, *args)
    except face_pipeline.MediaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


async def enrollment_exists(db: AsyncSession, enrollment_number: str) -> bool:
    result = await db.execute(
        select(models.Student.id).where(models.Student.enrollment_number == enrollment_number)
    )
    return result.first() is not None


async def embeddings_from_video(video_file: UploadFile) -> face_pipeline.RegistrationResult:
    """Save the uploaded video, extract registration embeddings, and delete the file."""
    temp_video_path = await save_upload(video_file, ".mp4", MAX_VIDEO_UPLOAD_BYTES)
    try:
        return await run_pipeline(face_pipeline.extract_registration_embeddings, temp_video_path)
    finally:
        os.remove(temp_video_path)


def clean_enrollment_number(value: str) -> str:
    value = value.strip()
    if not value or len(value) > 100:
        raise HTTPException(status_code=422, detail="Enrollment number must be 1-100 characters.")
    return value


async def replace_embeddings(db: AsyncSession, enrollment_number: str, embeddings, augmented=None):
    replaced = await StudentRepository.replace_embeddings(db, enrollment_number, embeddings, augmented)
    if replaced is None:  # deleted while the video was being processed
        raise HTTPException(status_code=404, detail=UNKNOWN_STUDENT)
    return replaced


async def create_student(db: AsyncSession, name: str, enrollment_number: str, embeddings, augmented=None):
    try:
        return await StudentRepository.create_student(db, name, enrollment_number, embeddings, augmented)
    except IntegrityError as exc:  # enrollment number taken concurrently
        await db.rollback()
        raise HTTPException(status_code=409, detail=DUPLICATE_STUDENT) from exc


# --- Registration and recognition ---------------------------------------------------------

@app.post("/register/", dependencies=[Depends(require_admin)])
async def register_student(student: schemas.StudentRegisterBase, db: AsyncSession = Depends(get_db)):
    new_student = await create_student(db, student.name, student.enrollment_number, student.face_embeddings)
    return {
        "status": "success",
        "id": new_student.id,
        "name": new_student.name,
        "enrollment_number": new_student.enrollment_number,
        "total_embeddings_saved": len(student.face_embeddings),
    }


@app.post("/recognize/", dependencies=[Depends(require_admin)])
async def recognize_student(probe: schemas.ProbeRequest, db: AsyncSession = Depends(get_db)):
    distance = models.StudentEmbedding.embedding.cosine_distance(probe.face_embedding)
    result = await db.execute(
        select(models.Student, distance.label("distance"))
        .join(models.StudentEmbedding, models.Student.id == models.StudentEmbedding.student_id)
        .order_by(distance)
        .limit(1)
    )
    match = result.first()
    if match is None:
        return {"match_found": False}

    student, best_distance = match
    confidence = face_pipeline.distance_to_confidence(best_distance)
    if confidence < face_pipeline.MIN_CONFIDENCE:
        return {"match_found": False}
    return {
        "match_found": True,
        "student_name": student.name,
        "enrollment_number": student.enrollment_number,
        "confidence_score": round(confidence, 2),
    }


@app.post("/register-video/", dependencies=[Depends(require_admin)])
async def register_student_video(
    name: str = Form(...),
    enrollment_number: str = Form(...),
    video_file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    name = name.strip()
    enrollment_number = enrollment_number.strip()
    if not name or len(name) > 200 or not enrollment_number or len(enrollment_number) > 100:
        raise HTTPException(
            status_code=422,
            detail="Name must be 1-200 characters and enrollment number must be 1-100 characters.",
        )
    # Check before the expensive video processing; the unique constraint still guards the insert.
    if await enrollment_exists(db, enrollment_number):
        raise HTTPException(status_code=409, detail=DUPLICATE_STUDENT)
    await db.rollback()  # return the connection to the pool while the video is processed

    result = await embeddings_from_video(video_file)
    if not result.embeddings:
        raise HTTPException(status_code=400, detail=NO_FACES_FOUND)

    new_student = await create_student(db, name, enrollment_number, result.embeddings, result.augmented)
    return {
        "status": "success",
        "name": new_student.name,
        "total_embeddings_saved": len(result.embeddings),
        "summary": result.summary,
    }


# --- Re-enrolment: new face data for an existing student, attendance history kept ---------

@app.post("/re-enroll/", dependencies=[Depends(require_admin)])
async def re_enroll_student(data: schemas.StudentReEnroll, db: AsyncSession = Depends(get_db)):
    student, removed = await replace_embeddings(db, data.enrollment_number, data.face_embeddings)
    return {
        "status": "success",
        "id": student.id,
        "name": student.name,
        "enrollment_number": student.enrollment_number,
        "replaced_embeddings": removed,
        "total_embeddings_saved": len(data.face_embeddings),
    }


@app.post("/re-enroll-video/", dependencies=[Depends(require_admin)])
async def re_enroll_student_video(
    enrollment_number: str = Form(...),
    video_file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    enrollment_number = clean_enrollment_number(enrollment_number)
    # Check before the expensive video processing; replace_embeddings checks again under a lock.
    if not await enrollment_exists(db, enrollment_number):
        raise HTTPException(status_code=404, detail=UNKNOWN_STUDENT)
    await db.rollback()  # return the connection to the pool while the video is processed

    result = await embeddings_from_video(video_file)
    if not result.embeddings:
        raise HTTPException(status_code=400, detail=f"{NO_FACES_FOUND} The existing face data was kept.")

    student, removed = await replace_embeddings(db, enrollment_number, result.embeddings, result.augmented)
    return {
        "status": "success",
        "name": student.name,
        "enrollment_number": student.enrollment_number,
        "replaced_embeddings": removed,
        "total_embeddings_saved": len(result.embeddings),
        "summary": result.summary,
    }


# --- Attendance ---------------------------------------------------------------------------

@app.post("/analyze-group-photo/", dependencies=[Depends(require_admin)])
async def analyze_group_photo(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    data = await read_upload(file, MAX_IMAGE_UPLOAD_BYTES)

    # One centroid per student, averaged inside PostgreSQL by pgvector.
    rows = (await db.execute(
        select(
            models.Student.id,
            models.Student.name,
            models.Student.enrollment_number,
            func.avg(models.StudentEmbedding.embedding, type_=Vector(face_pipeline.EMBEDDING_DIM)).label("avg_embedding"),
        )
        .join(models.StudentEmbedding, models.Student.id == models.StudentEmbedding.student_id)
        .group_by(models.Student.id)
        .order_by(models.Student.id)
    )).all()
    await db.rollback()  # return the connection to the pool while the photo is processed
    if not rows:
        raise HTTPException(status_code=409, detail="Register at least one student before analyzing attendance.")

    students, vectors = [], []
    for row in rows:
        try:
            vectors.append(face_pipeline.normalize_embedding(row.avg_embedding))
        except (TypeError, ValueError):
            logger.warning("Skipping invalid average embedding for student ID %s", row.id)
            continue
        students.append(row)
    student_matrix = np.array(vectors).reshape(-1, face_pipeline.EMBEDDING_DIM)

    result = await run_pipeline(
        face_pipeline.analyze_classroom_photo, data, student_matrix, [s.name for s in students]
    )

    proof_filename = f"session_{uuid.uuid4().hex}.jpg"
    if not await run_in_threadpool(cv2.imwrite, str(PROOFS_DIR / proof_filename), result.annotated):
        raise HTTPException(status_code=500, detail="Failed to save analyzed image.")

    checklist = []
    for index, student in enumerate(students):
        confidence = result.matches.get(index)
        checklist.append({
            "student_id": student.id,
            "name": student.name,
            "enrollment_number": student.enrollment_number,
            "is_present": confidence is not None,
            "confidence_score": round(confidence, 2) if confidence is not None else 0.0,
        })
    return {
        "status": "success",
        "proof_image_url": f"/proofs/{proof_filename}",
        "faces_detected": result.faces_detected,
        "checklist": checklist,
    }


@app.post("/submit-attendance/", dependencies=[Depends(require_admin)])
async def submit_attendance(data: schemas.AttendanceSubmit, db: AsyncSession = Depends(get_db)):
    # The schema has already rejected duplicate students and untrusted proof paths.
    proof_filename = data.proof_image_url.rsplit("/", 1)[-1]
    if not (PROOFS_DIR / proof_filename).is_file():
        raise HTTPException(status_code=404, detail="Attendance proof image was not found.")

    student_ids = [record.student_id for record in data.records]
    new_session = models.AttendanceSession(
        subject_name=data.subject_name,
        proof_image_path=f"/proofs/{proof_filename}",
    )
    try:
        async with db.begin():
            found_ids = set((await db.execute(
                select(models.Student.id).where(models.Student.id.in_(student_ids))
            )).scalars())
            missing_ids = set(student_ids) - found_ids
            if missing_ids:
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown student ID(s): {', '.join(map(str, sorted(missing_ids)))}",
                )
            db.add(new_session)
            await db.flush()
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
