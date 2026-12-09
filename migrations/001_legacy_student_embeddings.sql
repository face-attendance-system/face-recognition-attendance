BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS student_embeddings (
    id SERIAL PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    embedding vector(512) NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_student_embeddings_student_id
    ON student_embeddings (student_id);

DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'students'
          AND column_name = 'face_embedding'
    ) THEN
        EXECUTE '
            INSERT INTO student_embeddings (student_id, embedding)
            SELECT s.id, s.face_embedding
            FROM students AS s
            WHERE s.face_embedding IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1
                  FROM student_embeddings AS e
                  WHERE e.student_id = s.id
                    AND e.embedding = s.face_embedding
              )
        ';
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS attendance_sessions (
    id SERIAL PRIMARY KEY,
    subject_name VARCHAR(200) NOT NULL,
    date TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    proof_image_path VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS attendance_logs (
    id SERIAL PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES attendance_sessions(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    is_present BOOLEAN NOT NULL DEFAULT FALSE,
    confidence_score FLOAT,
    CONSTRAINT uq_attendance_log_session_student UNIQUE (session_id, student_id)
);

CREATE INDEX IF NOT EXISTS ix_attendance_sessions_subject_name
    ON attendance_sessions (subject_name);
CREATE INDEX IF NOT EXISTS ix_attendance_logs_session_id
    ON attendance_logs (session_id);
CREATE INDEX IF NOT EXISTS ix_attendance_logs_student_id
    ON attendance_logs (student_id);

ALTER TABLE students ALTER COLUMN name TYPE VARCHAR(200);
ALTER TABLE students ALTER COLUMN enrollment_number TYPE VARCHAR(100);
ALTER TABLE attendance_sessions ALTER COLUMN subject_name TYPE VARCHAR(200);
ALTER TABLE students ALTER COLUMN name SET NOT NULL;
ALTER TABLE students ALTER COLUMN enrollment_number SET NOT NULL;
ALTER TABLE student_embeddings ALTER COLUMN student_id SET NOT NULL;
ALTER TABLE student_embeddings ALTER COLUMN embedding SET NOT NULL;
ALTER TABLE attendance_sessions ALTER COLUMN subject_name SET NOT NULL;
ALTER TABLE attendance_sessions ALTER COLUMN date SET NOT NULL;
ALTER TABLE attendance_sessions ALTER COLUMN proof_image_path SET NOT NULL;
ALTER TABLE attendance_logs ALTER COLUMN session_id SET NOT NULL;
ALTER TABLE attendance_logs ALTER COLUMN student_id SET NOT NULL;
ALTER TABLE attendance_logs ALTER COLUMN is_present SET NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_attendance_log_session_student
    ON attendance_logs (session_id, student_id);

COMMIT;
