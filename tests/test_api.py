"""API behaviour that needs neither the database nor the face models.

TestClient is used without a `with` block, so the lifespan (database setup and model
warm-up) never runs; every request here is answered before any query is made.
"""
import pytest
from fastapi.testclient import TestClient

import main

PROOF = "session_" + "0" * 32 + ".jpg"
EMBEDDING = [1.0] + [0.0] * 511


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def signed_in(client):
    response = client.post("/auth/login", json={"username": "test-teacher", "password": "test-password-123"})
    assert response.status_code == 200
    return client


@pytest.mark.parametrize(
    "method, path, kwargs",
    [
        ("post", "/register/", {"json": {"name": "a", "enrollment_number": "1", "face_embedding": EMBEDDING}}),
        ("post", "/recognize/", {"json": {"face_embedding": EMBEDDING}}),
        ("post", "/analyze-group-photo/", {"files": {"file": ("a.jpg", b"x", "image/jpeg")}}),
        ("post", "/register-video/", {"data": {"name": "a", "enrollment_number": "1"},
                                      "files": {"video_file": ("a.mp4", b"x", "video/mp4")}}),
        ("post", "/submit-attendance/", {"json": {}}),
        ("post", "/re-enroll/", {"json": {"enrollment_number": "1", "face_embedding": EMBEDDING}}),
        ("post", "/re-enroll-video/", {"data": {"enrollment_number": "1"},
                                       "files": {"video_file": ("a.mp4", b"x", "video/mp4")}}),
        ("get", f"/proofs/{PROOF}", {}),
        ("get", f"/static/proofs/{PROOF}", {}),
    ],
)
def test_protected_routes_require_sign_in(client, method, path, kwargs):
    assert getattr(client, method)(path, **kwargs).status_code == 401


def test_wrong_password_is_rejected(client):
    response = client.post("/auth/login", json={"username": "test-teacher", "password": "wrong-password"})
    assert response.status_code == 401
    assert client.get("/auth/session").json() == {"authenticated": False}


def test_sign_in_and_out(signed_in):
    assert signed_in.get("/auth/session").json() == {"authenticated": True}
    assert signed_in.post("/auth/logout").json() == {"authenticated": False}
    assert signed_in.get("/auth/session").json() == {"authenticated": False}


def test_session_cookie_flags(client):
    response = client.post("/auth/login", json={"username": "test-teacher", "password": "test-password-123"})
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie


@pytest.mark.parametrize("path", ["/proofs/evil.jpg", f"/proofs/{PROOF}", f"/static/proofs/{PROOF}"])
def test_unknown_or_malformed_proofs_are_not_found(signed_in, path):
    assert signed_in.get(path).status_code == 404


def test_empty_photo_upload_is_rejected(signed_in):
    response = signed_in.post("/analyze-group-photo/", files={"file": ("a.jpg", b"", "image/jpeg")})
    assert response.status_code == 400


def test_registration_rejects_blank_name(signed_in):
    response = signed_in.post(
        "/register-video/",
        data={"name": "   ", "enrollment_number": "1"},
        files={"video_file": ("a.mp4", b"x", "video/mp4")},
    )
    assert response.status_code == 422


def test_attendance_requires_existing_proof_image(signed_in):
    response = signed_in.post("/submit-attendance/", json={
        "subject_name": "Math",
        "proof_image_url": f"/proofs/{PROOF}",
        "records": [{"student_id": 1, "is_present": True}],
    })
    assert response.status_code == 404


@pytest.mark.parametrize("path, content_type", [
    ("/", "text/html"), ("/attendance", "text/html"), ("/auth.js", "application/javascript"),
])
def test_pages_are_served(client, path, content_type):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)


def test_re_enrolment_rejects_blank_enrollment_number(signed_in):
    response = signed_in.post(
        "/re-enroll-video/",
        data={"enrollment_number": "   "},
        files={"video_file": ("a.mp4", b"x", "video/mp4")},
    )
    assert response.status_code == 422
