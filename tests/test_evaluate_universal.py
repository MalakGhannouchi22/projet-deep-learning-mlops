import json
from argparse import Namespace
from pathlib import Path

import torch
from PIL import Image

from urban_skin.models.evaluate_universal import evaluate
from urban_skin.models.segmentation import build_segmentation_model


def test_evaluation_uses_manifest_classes_for_older_checkpoint(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (16, 16), (90, 100, 110)).save("image.png")
    Image.new("L", (16, 16), 1).save("mask.png")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "classes": ["crack"],
                "label_to_id": {"crack": 1},
                "records": [
                    {
                        "image": "image.png",
                        "mask": "mask.png",
                        "split": "validation",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    checkpoint_path = tmp_path / "checkpoint.pt"
    model = build_segmentation_model("tiny_unet", number_of_classes=2)
    torch.save(
        {
            "model_state": model.state_dict(),
            "number_of_classes": 2,
            "architecture": "tiny_unet",
            "image_size": 16,
            "dataset": "example",
        },
        checkpoint_path,
    )

    result = evaluate(
        Namespace(
            manifest=manifest_path,
            checkpoint=checkpoint_path,
            max_samples=None,
            batch_size=1,
            mlflow=False,
        )
    )

    assert "crack" in result["per_class"]
