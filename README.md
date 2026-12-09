# Face Recognition Attendance System

FastAPI application for student registration, classroom-photo analysis, and attendance review. It stores ArcFace embeddings in PostgreSQL with pgvector.

## Requirements

- Python 3.10-3.13
- PostgreSQL with the pgvector extension
- A working OpenCV, RetinaFace, and DeepFace/TensorFlow environment

Install the application and development dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Create a PostgreSQL database and enable pgvector as a database administrator:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Copy `.env.example` to `.env`. Set a private database URL, a teacher username and password, and a random session secret of at least 32 characters. For local HTTP development, use `COOKIE_SECURE=false`; for HTTPS deployments use `COOKIE_SECURE=true` and set `APP_ENV=production`.

```text
DATABASE_URL=postgresql+asyncpg://USERNAME:PASSWORD@HOST:5432/attendance_db
ADMIN_USERNAME=choose-a-teacher-username
ADMIN_PASSWORD=choose-a-long-unique-password
SESSION_SECRET=generate-a-random-secret-of-at-least-32-characters
COOKIE_SECURE=false
APP_ENV=development
```

Generate a session secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Do not commit `.env` or use example credentials on a deployed service.

Start the application from the project directory:

```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/` to register students and `http://127.0.0.1:8000/attendance` to take attendance. Sign in with the configured teacher account. The API docs are available at `/docs`.

On startup the app loads the RetinaFace and ArcFace models in the background, so the first request does not wait for them. If loading fails (for example, the model weights cannot be downloaded), the error is logged and the models load on first use instead.

## Project layout

- `main.py`: FastAPI routes, settings, sign-in, uploads, and database access.
- `face_pipeline.py`: face detection, alignment, ArcFace embeddings, and face-to-student matching. It has no web or database code; the API runs it in worker threads and the data-collection script calls it directly.
- `models.py`, `database.py`, `repository.py`, `schemas.py`: tables, connection, inserts, and request validation.
- `static/`: the registration and attendance pages, and `auth.js` (sign-in overlay and shared helpers).
- `migrations/`: SQL for upgrading existing databases.
- `tests/`: unit and API tests that need neither PostgreSQL nor the face models.

## Tests

```bash
python -m pytest
```

The tests use fixed test credentials and a database URL that is never connected to, so they do not touch your database.

## API

- `POST /register-video/` registers a student from a video.
- `POST /register/` accepts either the original single `face_embedding` payload or the newer `face_embeddings` batch payload.
- `POST /re-enroll-video/` (form fields `enrollment_number`, `video_file`) and `POST /re-enroll/` (JSON `enrollment_number` plus `face_embeddings` or `face_embedding`) replace an existing student's face data. The student and their attendance records are kept; the old embeddings are swapped for the new ones in one transaction. An unknown enrollment number returns 404, and a video with no usable face returns 400 and keeps the existing face data.
- `POST /recognize/` compares a supplied embedding against stored embeddings.
- `POST /analyze-group-photo/` detects and matches faces in a classroom photo.
- `POST /submit-attendance/` stores the teacher-reviewed attendance records.
- `POST /auth/login` and `POST /auth/logout` manage the teacher session.

All registration, recognition, analysis, attendance, and proof-image routes require a signed teacher session. Proof images are not exposed through a public static-file mount.

## Existing GitHub database

The original GitHub version stored a single vector in `students.face_embedding`. The current app stores vectors in `student_embeddings`. Back up the database, then apply [`migrations/001_legacy_student_embeddings.sql`](migrations/001_legacy_student_embeddings.sql) to copy existing vectors and create the attendance tables before starting the current app. The migration keeps the original column and student rows. It will stop and roll back if existing records violate the required non-null or per-session uniqueness constraints; inspect and resolve those records before retrying.

Then apply [`migrations/002_drop_redundant_indexes.sql`](migrations/002_drop_redundant_indexes.sql). It adds the `student_embeddings.is_augmented` column (which marks embeddings of augmented registration copies) if it is missing, and drops five indexes that duplicate a primary key or the unique attendance index. Both migrations can be run more than once.

For a new database, enable pgvector first. The app creates missing tables on startup, so no migration is needed. Back up the database before applying schema changes; `create_all()` does not update existing tables.

Vectors are exchanged with PostgreSQL in pgvector's text format through the pgvector SQLAlchemy type. Do not register pgvector's binary asyncpg codec (`pgvector.asyncpg.register_vector`) on the engine: it cannot encode what the SQLAlchemy type sends, and queries with a vector parameter fail.

## Students registered before 2026-12-09

Registration used to pass video frames to RetinaFace in the wrong colour order, so embeddings stored before 2026-12-09 describe colour-swapped faces, while classroom analysis has always used correct colours. Registration is fixed; those students still match as well as before, but re-enrolling them gives more reliable matches. On the registration page, tick **Re-enrol an existing student**, enter the enrollment number, and upload a new video; or run the data-collection script with `REPLACE_EXISTING=true`. Attendance history is kept. (Do not delete and re-register a student: deleting a student also deletes their attendance records.)

## Data collection script

Set `VIDEO_PATH`, `STUDENT_NAME`, `ENROLLMENT_NUM`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and optionally `ATTENDANCE_API_URL`, `OUTPUT_FOLDER`, and `REPLACE_EXISTING=true` (to re-enrol an existing student instead of registering a new one), then run:

```bash
python scripts/data_collection.py
```

The script signs in to the protected API using the configured teacher account, then posts embeddings to `/register/` (or `/re-enroll/` with `REPLACE_EXISTING=true`).

## Deployment and privacy

The current app is a local/prototype implementation, not a fully production-ready service. Proof images are stored on local disk, logins use one shared teacher account, and there is no login rate limit or account management. Before public deployment, use durable private object storage, separate named accounts/roles, rate limiting, secure backups, and a documented retention/deletion policy for biometric data. Use a migration tool for ongoing database schema changes.
