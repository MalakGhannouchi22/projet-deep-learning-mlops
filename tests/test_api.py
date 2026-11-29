import base64
from io import BytesIO
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app, service
from urban_skin.models.segmentation import TinyUNet

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_model_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "model_path", Path("__missing_test_model__.onnx"))
    monkeypatch.setattr(service, "_model_cache", {})


def test_health_reports_explicit_untrained_state() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is False


def test_model_metadata_is_typed_and_documented() -> None:
    response = client.get("/model/metadata")
    assert response.status_code == 200
    assert response.json()["task"] == "semantic segmentation"


def test_predict_returns_service_unavailable_without_weights() -> None:
    response = client.post(
        "/predict",
        files={"image": ("road.jpg", b"not-an-image", "image/jpeg")},
    )
    assert response.status_code == 503
    assert "No trained checkpoint" in response.json()["detail"]


def test_visualize_returns_class_colored_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_path = tmp_path / "tiny-test.pt"
    torch.manual_seed(7)
    model = TinyUNet(number_of_classes=2)
    torch.save(
        {
            "model_state": model.state_dict(),
            "number_of_classes": 2,
            "classes": ["Crack"],
            "architecture": "tiny_unet",
            "image_size": 16,
            "dataset": "dacl10k",
        },
        checkpoint_path,
    )
    monkeypatch.setattr(service, "model_path", checkpoint_path)
    image = BytesIO()
    Image.new("RGB", (20, 20), (120, 80, 60)).save(image, format="PNG")

    response = client.post(
        "/predict/visualize",
        files={"image": ("photo.png", image.getvalue(), "image/png")},
    )

    assert response.status_code == 200
    prediction = response.json()
    assert prediction["filename"] == "photo.png"
    media_type, encoded = prediction["overlay_data_url"].split(",", maxsplit=1)
    assert media_type == "data:image/jpeg;base64"
    with Image.open(BytesIO(base64.b64decode(encoded))) as overlay:
        assert overlay.format == "JPEG"
        assert overlay.size == (20, 20)


@pytest.mark.parametrize("endpoint", ["/analyze", "/predict/batch"])
@pytest.mark.parametrize("include_overlay", [False, True])
def test_batch_prediction_returns_per_class_inspection_summary(
    endpoint: str,
    include_overlay: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = tmp_path / "tiny-test.pt"
    torch.manual_seed(7)
    model = TinyUNet(number_of_classes=2)
    torch.save(
        {
            "model_state": model.state_dict(),
            "number_of_classes": 2,
            "classes": ["Crack"],
            "architecture": "tiny_unet",
            "image_size": 16,
            "dataset": "dacl10k",
        },
        checkpoint_path,
    )
    monkeypatch.setattr(service, "model_path", checkpoint_path)
    image = BytesIO()
    Image.new("RGB", (20, 20), (120, 80, 60)).save(image, format="PNG")

    response = client.post(
        endpoint,
        data={
            "dataset": "dacl10k",
            "area_name": "North bridge",
            "include_overlay": str(include_overlay).lower(),
        },
        files=[
            ("images", ("photo-a.png", image.getvalue(), "image/png")),
            ("images", ("photo-b.png", image.getvalue(), "image/png")),
            ("images", ("notes.txt", b"not an image", "text/plain")),
        ],
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image_count"] == 2
    assert result["area_name"] == "North bridge"
    assert len(result["ranked_photos"]) == 2
    assert "Crack" in result["average_class_percentages"]
    assert 0 <= result["average_affected_area_percent"] <= 100
    if include_overlay:
        assert all(
            photo["overlay_data_url"].startswith("data:image/jpeg;base64,")
            for photo in result["ranked_photos"]
        )
    else:
        assert all(photo["overlay_data_url"] is None for photo in result["ranked_photos"])
    assert result["errors"] == [
        {
            "filename": "notes.txt",
            "detail": "Only JPEG, PNG, and WebP images are accepted.",
        }
    ]
