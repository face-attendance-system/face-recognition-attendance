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

## API

- `POST /register-video/` registers a student from a video.
- `POST /register/` accepts either the original single `face_embedding` payload or the newer `face_embeddings` batch payload.
- `POST /recognize/` compares a supplied embedding against stored embeddings.
- `POST /analyze-group-photo/` detects and matches faces in a classroom photo.
- `POST /submit-attendance/` stores the teacher-reviewed attendance records.
- `POST /auth/login` and `POST /auth/logout` manage the teacher session.

All registration, recognition, analysis, attendance, and proof-image routes require a signed teacher session. Proof images are not exposed through a public static-file mount.

## Existing GitHub database

The original GitHub version stored a single vector in `students.face_embedding`. The current app stores vectors in `student_embeddings`. Back up the database, then apply [`migrations/001_legacy_student_embeddings.sql`](migrations/001_legacy_student_embeddings.sql) to copy existing vectors and create the attendance tables before starting the current app. The migration keeps the original column and student rows. It will stop and roll back if existing records violate the required non-null or per-session uniqueness constraints; inspect and resolve those records before retrying.

For a new database, enable pgvector first. The app creates missing tables on startup. Back up the database before applying schema changes; `create_all()` does not update existing tables.

## Data collection script

Set `VIDEO_PATH`, `STUDENT_NAME`, `ENROLLMENT_NUM`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and optionally `ATTENDANCE_API_URL` and `OUTPUT_FOLDER`, then run:

```bash
python scripts/data_collection.py
```

The script signs in to the protected API using the configured teacher account, then posts embeddings to `/register/`.

## Deployment and privacy

The current app is a local/prototype implementation, not a fully production-ready service. Proof images are stored on local disk, logins use one shared teacher account, and there is no login rate limit or account management. Before public deployment, use durable private object storage, separate named accounts/roles, rate limiting, secure backups, and a documented retention/deletion policy for biometric data. Use a migration tool for ongoing database schema changes.
