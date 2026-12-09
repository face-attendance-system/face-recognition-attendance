-- Apply after 001. Safe to run more than once.
BEGIN;

-- Marks embeddings of augmented registration copies (set by the current app).
ALTER TABLE student_embeddings
    ADD COLUMN IF NOT EXISTS is_augmented BOOLEAN NOT NULL DEFAULT FALSE;

-- Each primary key already has its own unique index (<table>_pkey); these duplicate it.
DROP INDEX IF EXISTS ix_students_id;
DROP INDEX IF EXISTS ix_student_embeddings_id;
DROP INDEX IF EXISTS ix_attendance_sessions_id;
DROP INDEX IF EXISTS ix_attendance_logs_id;

-- uq_attendance_log_session_student (session_id, student_id) already serves lookups,
-- joins and cascading deletes by session_id; drop the single-column index only if it exists.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_indexes
        WHERE schemaname = current_schema()
          AND indexname = 'uq_attendance_log_session_student'
    ) THEN
        DROP INDEX IF EXISTS ix_attendance_logs_session_id;
    END IF;
END
$$;

COMMIT;
