# Class Attendance — project context

Face-recognition attendance app. A teacher registers each student from a short video, uploads a classroom photo, the app matches faces to stored ArcFace embeddings in PostgreSQL (pgvector), and the teacher reviews a checklist and saves attendance. FastAPI backend, plain HTML/JS frontend served by the same app. Last updated 2026-12-09.

## Environment

- Windows 11; shells: Git Bash and PowerShell. **Not a git repository** — there is no history to diff or revert; snapshot files before large edits.
- Python: Anaconda 3.12 at `C:\Users\acer\anaconda3\python` (no venv). Installed: fastapi 0.135, SQLAlchemy 2.0.34, asyncpg 0.31, pgvector 0.4.2, deepface 0.0.99, retina-face 0.0.17, tensorflow 2.21 + tf-keras 2.21, numpy 1.26.4, pytest 7.4.4. These were installed 2026-04-09/10, with model weights in `~/.deepface/weights/`. (`requirements.txt` asks for numpy>=2.0 and pytest>=8; the installed env works but does not match, so `pip install -r requirements.txt` would upgrade numpy.)
- PostgreSQL 18.3 on `localhost:5432`, database `attendance_db`, pgvector 0.8.2. `psql`/`pg_dump` are in `C:\Program Files\PostgreSQL\18\bin` (not on PATH). Build a libpq URL from `.env` with `sed 's#postgresql+asyncpg://#postgresql://#'`.
- `.env` holds `DATABASE_URL`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `SESSION_SECRET`, `COOKIE_SECURE=false`, `APP_ENV=development`. Never print the password, the secret, or the DB password; mask them when showing `.env`.
- Edit HTML with UTF-8 explicitly (Python on Windows defaults to cp1252 and fails on the emoji). `static/attendance.html` and `static/auth.js` use CRLF; `static/index.html` uses LF.

## Commands

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000   # http://127.0.0.1:8000/  /attendance  /docs
python -m pytest                                          # 58 tests; no database or TensorFlow needed
```

Startup validates settings (password >= 12 chars, secret >= 32), runs `create_all()`, then loads RetinaFace and ArcFace in a background thread. Importing `main` takes ~3.5 s; TensorFlow loads after startup.

## Code map

- `main.py` — routes, settings, sign-in (one shared teacher account, signed session cookie, 8 h), uploads, DB access. CPU-bound face work runs via `run_pipeline()` in a worker thread, and `MediaError` maps to HTTP errors. DB connections are released (`await db.rollback()`) before long video or photo processing.
- `face_pipeline.py` — all face work, with no web or DB code: `extract_registration_embeddings` (video), `detect_classroom_faces` + `analyze_classroom_photo` (photo), `embed_faces` (batched ArcFace, 64 per batch, falls back to one face at a time), `match_faces` (Hungarian assignment over cosine distances, padded with "nobody" columns at the threshold), `decode_image` (in-memory, EXIF-aware), `align_and_crop` (eye levelling + CLAHE). RetinaFace, DeepFace and albumentations are imported lazily; a process-wide `threading.Lock` serialises model inference.
- `repository.py` — `create_student`, `replace_embeddings` (row lock `FOR UPDATE`, delete + bulk insert in one transaction).
- `schemas.py` — Pydantic: 512-dim, finite, non-zero embeddings; the legacy single `face_embedding` payload is accepted; proof URL pattern `/proofs/session_<32 hex>.jpg`.
- `models.py`, `database.py` — tables and the async engine (`pool_pre_ping`).
- `scripts/data_collection.py` — offline tool: video → saved face crops in `dataset/<name>/` → embeddings → `/register/`, or `/re-enroll/` with `REPLACE_EXISTING=true`. Uses `face_pipeline`.
- `static/` — `index.html` (registration + re-enrol checkbox), `attendance.html` (photo analysis + review), `auth.js` (sign-in overlay; shared `readJson` / `errorText` helpers). `static/proofs/` holds annotated output images, served only to signed-in users.
- `tests/` — `conftest.py` forces test credentials and an unused DB URL; `test_face_pipeline.py` (pure logic, plus a fake RetinaFace for the colour-order contract), `test_api.py` (auth and input checks via TestClient without lifespan), `test_schemas.py`.

## API

`POST /register-video/` (form: name, enrollment_number, video_file) · `POST /register/` (JSON embeddings) · `POST /re-enroll-video/` (form: enrollment_number, video_file) · `POST /re-enroll/` (JSON) · `POST /recognize/` · `POST /analyze-group-photo/` (returns checklist, `faces_detected`, `proof_image_url`) · `POST /submit-attendance/` · `GET /proofs/{file}` · `/auth/login|logout|session`. Everything except the pages and `/auth/*` requires sign-in.

Confidence = `(1 - angle/pi) * 100` between unit vectors; a match needs >= 68 (`MIN_CONFIDENCE`). Unrelated faces score ~50–56%. Classroom matching uses one pgvector `AVG()` centroid per student; `/recognize/` uses the single nearest embedding.

## Database

Tables: `students` (name varchar(200), enrollment_number varchar(100) unique), `student_embeddings` (vector(512), `is_augmented` bool), `attendance_sessions` (subject_name varchar(200), date, proof_image_path), `attendance_logs` (unique (session_id, student_id)). All FKs cascade on delete.

- Data on 2026-12-09: 22 students (enrollment numbers "1"–"22"), 637 embeddings, 6 sessions (Apr–Jun 2026, "test…" subjects), 132 logs. The 6 sessions' proof images are missing from disk and store old absolute `http://127.0.0.1:8000/static/proofs/...` URLs; new sessions store `/proofs/...`.
- Migrations: `001` and `002` are both applied to the local DB. 001 adds NOT NULL rules, length limits and the unique (session, student) index; 002 drops 5 redundant indexes. Both are idempotent. New databases get the schema from `create_all()`.
- Backups (pg_dump -Fc, contain biometric data, git-ignored): `backups/attendance_db_pre_001_20261209_072610.dump`, `backups/attendance_db_pre_002_20261209_080445.dump`.
- **Vectors travel as pgvector text via the SQLAlchemy `Vector` type. Never register `pgvector.asyncpg.register_vector`**: its binary codec cannot encode the text the type produces, so every query with a vector parameter fails (this made `/recognize/` return 500 before 2026-12-09). Because no codec is registered, a raw `func.avg(embedding)` returns a string, so give it `type_=Vector(512)`.
- The ID sequence has skipped values (`students_id_seq` reached 26) because of rolled-back test inserts; this is harmless.

## Face-pipeline facts (verified 2026-12-09)

- Use OpenCV BGR everywhere: RetinaFace and DeepFace expect BGR NumPy input; `RetinaFace.extract_faces` returns RGB crops.
- **Colour fix:** before 2026-12-09, registration passed RGB frames to RetinaFace, so all 637 stored embeddings (the 22 existing students) are of colour-swapped faces. This is now fixed in `detect_single_face`. Those students still match as before, but they should be **re-enrolled** (registration page checkbox, `/re-enroll-video/`, or the script with `REPLACE_EXISTING=true`). Never delete and re-register a student: the cascade deletes their attendance logs.
- `DeepFace.represent` re-detects with OpenCV on every 112×112 crop (`detector_backend="opencv"`, the default). `"skip"` is ~4.6× faster for embedding but changes embeddings relative to stored ones. **Not applied; awaiting the user's decision.**
- `DeepFace.represent(list)` returns a list of lists, but un-nests the result for a one-image list; `embed_faces` handles this.
- **`static/proofs/*.jpg` are annotated outputs** (boxes and labels drawn on faces). Drawing boxes drops a face's similarity to its unboxed self to ~61%, so these images are useless for judging accuracy and match nobody today. Ask the user for a raw classroom photo before evaluating accuracy.
- Measured speed after the 2026-12-09 rewrite: classroom photo (32 faces) ~13 s → ~4.5 s; registration from a 200-frame video ~48 s → ~39 s; embeddings identical to the old code.

## Working agreements

- The user approves each database change explicitly. Before any schema or data change: check the current state with psql, take a fresh `pg_dump -Fc` into `backups/`, apply in one transaction with `PGOPTIONS="-c lock_timeout=10s"`, then verify constraints and row counts.
- Keep migrations idempotent and numbered (`migrations/00N_*.sql`); update `models.py` to match.
- Verify behaviour changes against the real stack when possible: run the app in-process with `TestClient`, override `get_db` with a session bound to an outer transaction (`join_transaction_mode="create_savepoint"`) and roll it back. Capture state inside the override's teardown, and note that later requests under the same override run their own teardown too. Delete any proof images a test creates.
- Synthetic face videos cut from the proof photos need a tight crop (~1.35× the face) and a constant border; wider crops include neighbours and registration rejects frames with more than one face.

## Open items

- Re-enrol the 22 existing students with fresh videos (colour fix).
- Decide whether to switch DeepFace to `detector_backend="skip"` (faster; needs re-enrolment too, ideally done together).
- Get a raw classroom photo to measure real matching accuracy.
- From the README, before any public deployment: durable private storage for proof images, per-user accounts, login rate limiting, a retention policy for biometric data, and a migration tool.
