from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List, Optional
import math

class StudentRegisterBase(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    enrollment_number: str = Field(min_length=1, max_length=100)
    face_embeddings: List[List[float]] = Field(min_length=1, max_length=600)

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_embedding(cls, data):
        if isinstance(data, dict) and "face_embeddings" not in data and "face_embedding" in data:
            data = data.copy()
            data["face_embeddings"] = [data.pop("face_embedding")]
        return data

    @field_validator("name", "enrollment_number")
    @classmethod
    def strip_required_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("This field must not be blank")
        return value

    @field_validator("face_embeddings")
    @classmethod
    def check_embedding_dimensions(cls, embeddings):
        if not embeddings:
            raise ValueError("At least one face embedding is required")
        for i, emb in enumerate(embeddings):
            if len(emb) != 512:
                raise ValueError(f"Embedding #{i+1} has {len(emb)} dims, expected 512")
            if not all(math.isfinite(value) for value in emb):
                raise ValueError(f"Embedding #{i+1} must contain only finite numbers")
            if not any(value != 0 for value in emb):
                raise ValueError(f"Embedding #{i+1} must not be a zero vector")
        return embeddings

class ProbeRequest(BaseModel):
    face_embedding: List[float]

    @field_validator("face_embedding")
    @classmethod
    def check_probe_embedding(cls, embedding):
        if len(embedding) != 512:
            raise ValueError(f"Embedding has {len(embedding)} dims, expected 512")
        if not all(math.isfinite(value) for value in embedding):
            raise ValueError("Embedding must contain only finite numbers")
        if not any(value != 0 for value in embedding):
            raise ValueError("Embedding must not be a zero vector")
        return embedding

class AdminLogin(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=256)

# --- NEW STAGE 3 SCHEMAS ---

# Represents a single student's tick box on the frontend
class StudentAttendanceUpdate(BaseModel):
    student_id: int = Field(gt=0)
    is_present: bool
    confidence_score: Optional[float] = Field(default=None, ge=0, le=100)

# Represents the final payload sent when the teacher clicks "Mark Attendance"
class AttendanceSubmit(BaseModel):
    subject_name: str = Field(min_length=1, max_length=200)
    proof_image_url: str = Field(pattern=r"^/(?:proofs|static/proofs)/session_[0-9a-f]{32}\.jpg$")
    records: List[StudentAttendanceUpdate] = Field(min_length=1, max_length=1000)

    @field_validator("subject_name")
    @classmethod
    def strip_subject_name(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Subject name must not be blank")
        return value

    @model_validator(mode="after")
    def reject_duplicate_students(self):
        student_ids = [record.student_id for record in self.records]
        if len(student_ids) != len(set(student_ids)):
            raise ValueError("Each student may appear only once per attendance session")
        return self