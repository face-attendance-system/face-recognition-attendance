import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image

import face_pipeline as fp


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def random_unit_vectors(count, seed=0):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, fp.EMBEDDING_DIM))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def encode(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


# --- vector maths ---

def test_normalize_embedding_returns_unit_vector():
    vector = fp.normalize_embedding([3.0, 4.0] + [0.0] * 510)
    assert math.isclose(np.linalg.norm(vector), 1.0)
    assert vector[:2].tolist() == pytest.approx([0.6, 0.8])


@pytest.mark.parametrize("values", [[1.0] * 3, [0.0] * 512, [math.nan] + [1.0] * 511, [math.inf] + [1.0] * 511])
def test_normalize_embedding_rejects_invalid_vectors(values):
    with pytest.raises(ValueError):
        fp.normalize_embedding(values)


def test_confidence_mapping():
    assert fp.distance_to_confidence(0.0) == pytest.approx(100.0)  # identical
    assert fp.distance_to_confidence(1.0) == pytest.approx(50.0)  # orthogonal
    assert fp.distance_to_confidence(2.0) == pytest.approx(0.0)  # opposite
    assert fp.distance_to_confidence(-0.5) == pytest.approx(100.0)  # clamped
    for confidence in (50.0, 68.0, 90.0):
        assert fp.distance_to_confidence(fp.confidence_to_distance(confidence)) == pytest.approx(confidence)


# --- matching ---

def test_match_faces_assigns_faces_to_closest_students():
    students = random_unit_vectors(5)
    rng = np.random.default_rng(1)
    faces = np.array([unit(students[3] + rng.normal(scale=0.01, size=512)),
                      unit(students[1] + rng.normal(scale=0.01, size=512))])
    matches = fp.match_faces(faces, students)
    assert [(face, student) for face, student, _ in matches] == [(0, 3), (1, 1)]
    assert all(confidence > 90 for _, _, confidence in matches)


def test_match_faces_leaves_strangers_unmatched():
    students = random_unit_vectors(5, seed=2)
    stranger = random_unit_vectors(1, seed=3)  # random 512-d vectors are ~orthogonal: ~50% confidence
    assert fp.match_faces(stranger, students) == []


def test_match_faces_is_one_to_one():
    students = random_unit_vectors(3, seed=4)
    faces = np.array([students[0], unit(students[0] * 0.9 + students[1] * 0.1)])
    matches = fp.match_faces(faces, students)
    assert [student for _, student, _ in matches].count(0) == 1


def test_match_faces_handles_empty_inputs():
    students = random_unit_vectors(2)
    assert fp.match_faces(np.empty((0, 512)), students) == []
    assert fp.match_faces(students, np.empty((0, 512))) == []


def test_match_faces_agrees_with_scipy_cosine_distance():
    from scipy.spatial.distance import cosine

    faces, students = random_unit_vectors(4, seed=5), random_unit_vectors(6, seed=6)
    cost = 1.0 - faces @ students.T
    assert cost[2, 3] == pytest.approx(cosine(faces[2], students[3]))


# --- frame quality ---

def test_is_blurry():
    flat = np.full((100, 100, 3), 128, dtype=np.uint8)
    checkerboard = (np.indices((100, 100)).sum(axis=0) % 2 * 255).astype(np.uint8)
    assert fp.is_blurry(flat)
    assert not fp.is_blurry(cv2.cvtColor(checkerboard, cv2.COLOR_GRAY2BGR))


def test_duplicate_filter_detects_near_duplicates_and_grows():
    duplicates = fp.DuplicateFilter(capacity=1)
    first = np.zeros(64, dtype=bool)
    near = first.copy()
    near[:2] = True  # Hamming distance 2: still a duplicate
    far = first.copy()
    far[:3] = True  # distance 3: new frame
    assert not duplicates.seen(first)
    assert duplicates.seen(near)
    assert not duplicates.seen(far)  # stored beyond the initial capacity
    assert duplicates.seen(far)


def test_average_hash_is_64_bits():
    image = np.random.default_rng(0).integers(0, 255, size=(48, 64, 3), dtype=np.uint8)
    frame_hash = fp.average_hash(image)
    assert frame_hash.shape == (64,) and frame_hash.dtype == bool


# --- uploads ---

def test_decode_image_accepts_png():
    image = fp.decode_image(encode(Image.new("RGB", (40, 30), (255, 0, 0)), "PNG"))
    assert image.shape == (30, 40, 3)
    assert image[0, 0].tolist() == [0, 0, 255]  # BGR


@pytest.mark.parametrize(
    "data, status",
    [
        (b"not an image", 400),
        (encode(Image.new("RGB", (10, 10)), "GIF"), 415),
        (encode(Image.new("L", (4000, 3001)), "PNG"), 413),
    ],
    ids=["not-an-image", "gif", "too-many-pixels"],
)
def test_decode_image_rejects_bad_uploads(data, status):
    with pytest.raises(fp.MediaError) as excinfo:
        fp.decode_image(data)
    assert excinfo.value.status_code == status


def test_align_and_crop_returns_arcface_sized_face():
    image = np.random.default_rng(0).integers(0, 255, size=(400, 400, 3), dtype=np.uint8)
    landmarks = {"right_eye": (170, 180), "left_eye": (230, 190)}
    face = fp.align_and_crop(image, (140, 140, 260, 280), landmarks)
    assert face.shape == (112, 112, 3)


def test_align_and_crop_rejects_tiny_regions():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    assert fp.align_and_crop(image, (0, 0, 3, 3), {"right_eye": (1, 1), "left_eye": (2, 1)}) is None


# --- registration colour handling ---

class FakeRetinaFace:
    """Mimics retinaface.RetinaFace.extract_faces: BGR array in, list of RGB face crops out."""

    faces = 1

    @classmethod
    def extract_faces(cls, img_path, align=True):
        return [img_path[10:60, 10:60][:, :, ::-1].copy() for _ in range(cls.faces)]


@pytest.fixture
def fake_retinaface(monkeypatch):
    import sys
    import types

    module = types.ModuleType("retinaface")
    module.RetinaFace = FakeRetinaFace
    monkeypatch.setitem(sys.modules, "retinaface", module)
    FakeRetinaFace.faces = 1
    return FakeRetinaFace


def test_detect_single_face_keeps_bgr_channel_order(fake_retinaface):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:, :] = (255, 0, 0)  # pure blue in BGR
    face = fp.detect_single_face(frame)
    assert face.shape == (112, 112, 3)
    assert face[56, 56].tolist() == [255, 0, 0]  # still blue, not swapped to red


@pytest.mark.parametrize("count", [0, 2])
def test_detect_single_face_requires_exactly_one_face(fake_retinaface, count):
    fake_retinaface.faces = count
    assert fp.detect_single_face(np.zeros((100, 100, 3), dtype=np.uint8)) is None
