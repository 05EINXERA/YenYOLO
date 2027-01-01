from pathlib import Path

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)
HAND = Path(__file__).parents[1] / "examples" / "hand.jpg"


def test_finds_the_clear_coins():
    found = client.post("/predict", files={"file": HAND.read_bytes()}).json()["detections"]
    sure = [d["class"] for d in found if d["confidence"] > 0.6]
    assert {"1", "10", "50"} <= set(sure)


def test_refuses_files_that_are_not_images():
    for bad in (b"not an image", b""):
        assert client.post("/predict", files={"file": ("x.jpg", bad)}).status_code == 400
