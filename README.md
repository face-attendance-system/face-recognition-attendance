# Face Recognition Attendance System

A smart attendance system using Face Recognition with FastAPI, PostgreSQL, and pgvector.

This repository currently contains an early backend prototype. It supports
student registration and nearest-vector lookup; live face capture and
attendance recording are not implemented yet.

## Tech Stack Used

- FastAPI
- PostgreSQL
- pgvector
- SQLAlchemy
- OpenCV (Stage 2)

## Project Structure

.
├── main.py
├── database.py
├── models.py
├── schemas.py
├── repository.py
├── static/
│   └── index.html
├── requirements.txt

## Current Features

- FastAPI application with a basic HTML page.
- Student registration API backed by PostgreSQL and pgvector.
- Nearest stored face-embedding lookup using cosine distance.
- Manual embedding entry in the current UI; camera-based embedding generation
  is not implemented.

## Setup Instructions

1. Clone the repo:
git clone https://github.com/face-attendance-system/face-recognition-attendance.git

2. Create virtual environment:
python3 -m venv venv
source venv/bin/activate

3. Install dependencies:
pip install -r requirements.txt

4. Setup PostgreSQL:
- Create database: attendance_db
- Enable extension:
  CREATE EXTENSION vector;

5. Add .env file:
DATABASE_URL=postgresql://postgres:yourpassword@localhost:5432/attendance_db

6. Run server:
uvicorn main:app --reload


## API Endpoints

POST /register/ → Register student  
POST /recognize/ → Recognize face  
GET / → Frontend


## Future Improvements

- Add real camera capture and face-embedding generation.
- Apply a recognition threshold and validate embedding dimensions.
- Store attendance sessions and check-in events.
- Add authentication, tests, reporting, and production deployment.

See [Architecture and Workflow](docs/architecture.md) for the component
architecture, current workflows, recent repository baseline, prioritized
improvements, and add-on ideas.
