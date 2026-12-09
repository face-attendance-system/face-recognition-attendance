from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint, false
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from database import Base

# Primary keys are indexed by PostgreSQL automatically, so they carry no extra index=True.


class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True)
    name = Column(String(200), nullable=False, index=True)
    enrollment_number = Column(String(100), nullable=False, unique=True, index=True)

    embeddings = relationship("StudentEmbedding", back_populates="student", cascade="all, delete-orphan")
    attendance_records = relationship("AttendanceLog", back_populates="student", cascade="all, delete-orphan")


class StudentEmbedding(Base):
    __tablename__ = "student_embeddings"

    id = Column(Integer, primary_key=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    embedding = Column(Vector(512), nullable=False)  # unit-length ArcFace embedding
    # True for embeddings of augmented copies made during video registration.
    is_augmented = Column(Boolean, nullable=False, default=False, server_default=false())

    student = relationship("Student", back_populates="embeddings")


class AttendanceSession(Base):
    __tablename__ = "attendance_sessions"

    id = Column(Integer, primary_key=True)
    subject_name = Column(String(200), nullable=False, index=True)
    date = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    proof_image_path = Column(String, nullable=False)

    logs = relationship("AttendanceLog", back_populates="session", cascade="all, delete-orphan")


class AttendanceLog(Base):
    __tablename__ = "attendance_logs"
    # The unique (session_id, student_id) index also serves lookups by session_id alone.
    __table_args__ = (
        UniqueConstraint("session_id", "student_id", name="uq_attendance_log_session_student"),
    )

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("attendance_sessions.id", ondelete="CASCADE"), nullable=False)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    is_present = Column(Boolean, nullable=False, default=False)
    confidence_score = Column(Float, nullable=True)  # percent, as shown in the review checklist

    session = relationship("AttendanceSession", back_populates="logs")
    student = relationship("Student", back_populates="attendance_records")
