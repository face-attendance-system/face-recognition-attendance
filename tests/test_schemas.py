import math

import pytest
from pydantic import ValidationError

from schemas import AttendanceSubmit, ProbeRequest, StudentRegisterBase


def valid_embedding():
    return [1.0] + [0.0] * 511


def test_registration_accepts_original_single_embedding_payload():
    student = StudentRegisterBase.model_validate({
        "name": "  Ada Lovelace  ",
        "enrollment_number": "  A-1 ",
        "face_embedding": valid_embedding(),
    })

    assert student.name == "Ada Lovelace"
    assert student.enrollment_number == "A-1"
    assert student.face_embeddings == [valid_embedding()]


@pytest.mark.parametrize(
    "embedding",
    [
        [1.0, 0.0],
        [0.0] * 512,
        [math.nan] + [0.0] * 511,
    ],
)
def test_registration_rejects_invalid_embeddings(embedding):
    with pytest.raises(ValidationError):
        StudentRegisterBase.model_validate({
            "name": "Ada",
            "enrollment_number": "A-1",
            "face_embeddings": [embedding],
        })


def test_probe_requires_valid_arcface_embedding():
    probe = ProbeRequest(face_embedding=valid_embedding())
    assert len(probe.face_embedding) == 512

    with pytest.raises(ValidationError):
        ProbeRequest(face_embedding=[0.0] * 512)


def test_attendance_rejects_duplicate_student_ids():
    payload = {
        "subject_name": "Math",
        "proof_image_url": "/proofs/session_0123456789abcdef0123456789abcdef.jpg",
        "records": [
            {"student_id": 1, "is_present": True, "confidence_score": 80},
            {"student_id": 1, "is_present": False, "confidence_score": 0},
        ],
    }

    with pytest.raises(ValidationError):
        AttendanceSubmit.model_validate(payload)


@pytest.mark.parametrize(
    "proof_url",
    [
        "https://example.invalid/proof.jpg",
        "/proofs/../../.env",
        "/proofs/session_not-a-uuid.jpg",
    ],
)
def test_attendance_rejects_untrusted_proof_paths(proof_url):
    with pytest.raises(ValidationError):
        AttendanceSubmit.model_validate({
            "subject_name": "Math",
            "proof_image_url": proof_url,
            "records": [{"student_id": 1, "is_present": True}],
        })


def test_re_enroll_accepts_single_or_batch_embeddings():
    from schemas import StudentReEnroll

    single = StudentReEnroll.model_validate({"enrollment_number": " A-1 ", "face_embedding": valid_embedding()})
    assert single.enrollment_number == "A-1"
    assert single.face_embeddings == [valid_embedding()]

    batch = StudentReEnroll.model_validate({"enrollment_number": "A-1", "face_embeddings": [valid_embedding()] * 3})
    assert len(batch.face_embeddings) == 3


@pytest.mark.parametrize("payload", [
    {"enrollment_number": "   ", "face_embeddings": [[1.0] + [0.0] * 511]},
    {"enrollment_number": "A-1", "face_embeddings": []},
    {"enrollment_number": "A-1", "face_embeddings": [[0.0] * 512]},
])
def test_re_enroll_rejects_invalid_payloads(payload):
    from schemas import StudentReEnroll

    with pytest.raises(ValidationError):
        StudentReEnroll.model_validate(payload)
