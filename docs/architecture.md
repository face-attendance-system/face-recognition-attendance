# Architecture and Workflow

## Current project status

This repository is an early backend prototype, not yet a complete attendance
product. It currently provides a FastAPI application, a PostgreSQL-backed
student record with a 512-dimensional pgvector embedding, endpoints to register
students and find the nearest stored embedding, and a basic HTML page for
manually entering embeddings.

The current recognition endpoint returns the nearest student if any student is
stored. It does not apply a confidence threshold, capture a face, generate an
embedding, or save an attendance event. OpenCV is listed in the README as a
planned technology, but camera and face-recognition integration are not
implemented in the current code.

## Architecture

```mermaid
flowchart TD
    Browser["Browser UI<br/>static/index.html"]
    API["FastAPI application<br/>main.py"]
    Schemas["Pydantic request/response schemas<br/>schemas.py"]
    Repo["Student repository<br/>repository.py"]
    ORM["SQLAlchemy student model<br/>models.py"]
    DB["PostgreSQL + pgvector<br/>students table"]

    Browser -->|"POST /register/ or /recognize/"| API
    API --> Schemas
    API --> Repo
    Repo --> ORM
    ORM --> DB
    DB -->|"created student or nearest embedding"| Repo
    Repo --> API
    API -->|"JSON response"| Browser
    Browser -->|"GET /"| API
    API -->|"serves static/index.html"| Browser
```

### Component responsibilities

| Component | Responsibility |
| --- | --- |
| `static/index.html` | Serves the current manual-entry UI and calls the API. |
| `main.py` | Creates the FastAPI app, serves the UI, configures CORS, and defines routes. |
| `schemas.py` | Defines request and response data shapes. |
| `repository.py` | Creates student records and queries for the nearest embedding. |
| `models.py` | Defines the SQLAlchemy `students` table and its 512-dimensional vector. |
| `database.py` | Loads database configuration and creates the SQLAlchemy engine/session dependency. |
| PostgreSQL/pgvector | Persists student data and calculates cosine distance for nearest-neighbor lookup. |

## Current workflows

### Student registration

1. A user enters a name, enrollment number, and comma-separated embedding in
   the browser.
2. The browser sends `POST /register/` with those values.
3. FastAPI validates the body using `StudentCreate`.
4. `StudentRepository` creates and commits a `StudentModel`.
5. The API returns the student's ID, name, and enrollment number.

Embedding generation and image capture are not part of this workflow yet.

### Face lookup (embedding lookup only)

1. A user enters a comma-separated probe embedding in the browser.
2. The browser sends `POST /recognize/`.
3. FastAPI validates the body using `ProbeRequest`.
4. The repository orders students by cosine distance and returns the nearest
   result.
5. The API returns the nearest student's name, or `match_found: false` if the
   database has no results.

This is currently a nearest-vector lookup, not a complete face recognition or
attendance workflow. There is no minimum similarity requirement and no
attendance record is created.

## Recent updates and current baseline

- The latest commit recorded in the repository history available for this
  snapshot is `1d9745c` (`Update README.md`, 2026-06-09).
- The current code baseline includes the FastAPI app, registration and
  embedding-lookup routes, SQLAlchemy/pgvector student storage, and a static
  manual-input page.
- There are no camera capture, face detector/embedding model, attendance
  session, attendance-history, authentication, or deployment features in the
  current implementation.

## Improvements to prioritize

1. **Make the existing API reliable:** validate non-empty names and enrollment
   numbers, enforce exactly 512 finite embedding values, catch and report
   expected database errors, and roll back failed transactions.
2. **Make matching meaningful:** configure and test a recognition threshold,
   return a confidence/distance value, and report no match when the closest
   candidate is not sufficiently similar.
3. **Implement real capture and recognition:** integrate a supported face
   detection/embedding pipeline and replace manual embedding fields with a
   camera capture flow. Keep model choice and data handling documented.
4. **Record attendance:** add course/class sessions and attendance events,
   prevent duplicate check-ins for the same student and session, and provide
   endpoints for attendance history and exports.
5. **Harden configuration and access:** remove database URL printing, validate
   required environment configuration, restrict CORS, add authentication and
   role-based access, and use migrations rather than creating tables at app
   import time.
6. **Test and operate the service:** add API/repository tests, structured
   logging, health checks, and a documented production deployment procedure.

## Add-on ideas

Once registration, recognition, and attendance recording are reliable, useful
add-ons include:

- Admin dashboard for students, classes, sessions, and attendance reports.
- CSV/Excel export and scheduled attendance summaries.
- Manual correction workflow with an audit trail.
- Multi-camera or kiosk mode with device health monitoring.
- Notifications for absences, late arrivals, or session completion.
- Analytics for attendance trends, subject to access and retention policies.
- Optional QR/PIN fallback for accessibility and camera/model failures.
- Docker-based local development and a managed production deployment.

Because face embeddings are biometric data, any real deployment should define
consent, purpose limitation, access controls, retention/deletion, and a
non-biometric alternative before collecting student data.
