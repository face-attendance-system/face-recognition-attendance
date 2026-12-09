import math
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

EMBEDDING_DIM = 512


def check_embedding(values: List[float], label: str) -> List[float]:
    if len(values) != EMBEDDING_DIM:
        raise ValueError(f"{label} has {len(values)} dims, expected {EMBEDDING_DIM}")
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{label} must contain only finite numbers")
    if not any(values):
        raise ValueError(f"{label} must not be a zero vector")
    return values


def strip_required(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("This field must not be blank")
    return value


class EmbeddingBatch(BaseModel):
    """A student's enrollment number and one or more ArcFace embeddings."""

    enrollment_number: str = Field(min_length=1, max_length=100)
    face_embeddings: List[List[float]] = Field(min_length=1, max_length=600)

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_embedding(cls, data):
        """Accept the original single `face_embedding` payload as a one-item batch."""
        if isinstance(data, dict) and "face_embeddings" not in data and "face_embedding" in data:
            data = data.copy()
            data["face_embeddings"] = [data.pop("face_embedding")]
        return data

    strip_enrollment = field_validator("enrollment_number")(strip_required)

    @field_validator("face_embeddings")
    @classmethod
    def check_embeddings(cls, embeddings):
        for i, embedding in enumerate(embeddings, start=1):
            check_embedding(embedding, f"Embedding #{i}")
        return embeddings


class StudentRegisterBase(EmbeddingBatch):
    """Registers a new student."""

    name: str = Field(min_length=1, max_length=200)

    strip_name = field_validator("name")(strip_required)


class StudentReEnroll(EmbeddingBatch):
    """Replaces an existing student's embeddings; the student and attendance records are kept."""


class ProbeRequest(BaseModel):
    face_embedding: List[float]

    @field_validator("face_embedding")
    @classmethod
    def check_probe_embedding(cls, embedding):
        return check_embedding(embedding, "Embedding")


class AdminLogin(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=256)


class StudentAttendanceUpdate(BaseModel):
    """One student's checkbox in the review checklist."""

    student_id: int = Field(gt=0)
    is_present: bool
    confidence_score: Optional[float] = Field(default=None, ge=0, le=100)


class AttendanceSubmit(BaseModel):
    """The payload sent when the teacher confirms attendance."""

    subject_name: str = Field(min_length=1, max_length=200)
    proof_image_url: str = Field(pattern=r"^/(?:proofs|static/proofs)/session_[0-9a-f]{32}\.jpg$")
    records: List[StudentAttendanceUpdate] = Field(min_length=1, max_length=1000)

    strip_subject = field_validator("subject_name")(strip_required)

    @model_validator(mode="after")
    def reject_duplicate_students(self):
        student_ids = [record.student_id for record in self.records]
        if len(student_ids) != len(set(student_ids)):
            raise ValueError("Each student may appear only once per attendance session")
        return self
