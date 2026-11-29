"""Model loading and inference boundary for local PyTorch checkpoints."""

from __future__ import annotations

import base64
import colorsys
import io
import json
import os
import time
from pathlib import Path

import numpy as np
from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError

from urban_skin.decision.health import condition_score, priority

from .schemas import ModelMetadata, PredictionResponse

DATASETS = ("dacl10k", "walls", "facade", "corrosion", "floodnet")
DEFAULT_MODEL_PATHS = {
    "walls": "models/walls_tiny_unet_weighted.pt",
    "facade": "models/facade_tiny_unet_weighted.pt",
    "corrosion": "models/corrosion_tiny_unet_weighted.pt",
    "floodnet": "models/floodnet_tiny_unet.pt",
}


class InferenceService:
    def __init__(self) -> None:
        self.model_path = Path(
            os.getenv("MODEL_PATH", "models/dacl10k_tiny_unet_weighted.pt")
        )
        self.model_version = os.getenv("MODEL_VERSION", "dacl10k-weighted")
        self.model_paths = {
            "dacl10k": self.model_path,
            **{
                dataset: Path(
                    os.getenv(
                        f"{dataset.upper()}_MODEL_PATH",
                        DEFAULT_MODEL_PATHS[dataset],
                    )
                )
                for dataset in DEFAULT_MODEL_PATHS
            },
        }
        self._model_cache: dict[str, tuple[object, int, list[str], dict[str, object]]] = {}

    def _validate_dataset(self, dataset: str) -> None:
        if dataset not in DATASETS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Unknown dataset {dataset!r}. Choose from {', '.join(DATASETS)}.",
            )

    def _manifest_classes(self, dataset: str) -> list[str]:
        manifest_path = Path(f"data/processed/{dataset}_manifest.json")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            return list(manifest["classes"])
        return []

    def _model_path_for(self, dataset: str) -> Path:
        self._validate_dataset(dataset)
        if dataset == "dacl10k":
            return self.model_path
        return self.model_paths[dataset]

    @property
    def model_loaded(self) -> bool:
        return self._model_path_for("dacl10k").is_file()

    def _load_torch_model(
        self, dataset: str
    ) -> tuple[object, int, list[str], dict[str, object]]:
        if dataset not in self._model_cache:
            import torch

            from urban_skin.models.segmentation import build_segmentation_model

            model_path = self._model_path_for(dataset)
            if not model_path.is_file():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"No trained checkpoint is configured for {dataset}.",
                )
            if model_path.suffix != ".pt":
                raise HTTPException(
                    status_code=status.HTTP_501_NOT_IMPLEMENTED,
                    detail="ONNX inference integration is not implemented yet.",
                )
            torch.set_num_threads(min(8, max(1, os.cpu_count() or 1)))
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            model = build_segmentation_model(
                checkpoint.get("architecture", "tiny_unet"),
                checkpoint["number_of_classes"],
            )
            model.load_state_dict(checkpoint["model_state"])
            model.eval()
            with torch.inference_mode():
                model(torch.zeros(1, 3, checkpoint["image_size"], checkpoint["image_size"]))
            classes = checkpoint.get("classes") or self._manifest_classes(dataset)
            if len(classes) != checkpoint["number_of_classes"] - 1:
                raise ValueError(
                    f"Checkpoint class metadata does not match the {dataset} model output."
                )
            self._model_cache[dataset] = (
                model,
                checkpoint["image_size"],
                classes,
                checkpoint,
            )
        return self._model_cache[dataset]

    def metadata(self, dataset: str = "dacl10k") -> ModelMetadata:
        model_path = self._model_path_for(dataset)
        classes = self._manifest_classes(dataset)
        architecture = "PyTorch segmentation model"
        if model_path.is_file() and model_path.suffix == ".pt":
            _, _, checkpoint_classes, checkpoint = self._load_torch_model(dataset)
            classes = checkpoint_classes
            architecture = checkpoint.get("architecture", "tiny_unet")
        return ModelMetadata(
            name=f"urban-skin-{dataset}",
            architecture=architecture,
            task="semantic segmentation",
            model_loaded=model_path.is_file(),
            model_version=self.model_version if dataset == "dacl10k" else model_path.stem,
            classes=["background", *classes],
        )

    async def predict(
        self,
        image: UploadFile,
        dataset: str = "dacl10k",
        include_overlay: bool = False,
    ) -> PredictionResponse:
        model_path = self._model_path_for(dataset)
        if not model_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"No trained checkpoint is configured for {dataset}.",
            )
        if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only JPEG, PNG, and WebP images are accepted.",
            )
        contents = await image.read()
        try:
            with Image.open(io.BytesIO(contents)) as decoded:
                decoded.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is not a valid image.",
            ) from exc

        if model_path.suffix != ".pt":
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="ONNX inference integration is the next packaging milestone.",
            )
        import torch

        model, image_size, classes, checkpoint = self._load_torch_model(dataset)
        with Image.open(io.BytesIO(contents)) as decoded:
            original = decoded.convert("RGB")
            resized = original.resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            )
        image_array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = model(tensor)
            probabilities = logits.softmax(dim=1)
            prediction = logits.argmax(dim=1)[0].numpy()
        latency_ms = (time.perf_counter() - started) * 1000
        total_pixels = prediction.size
        class_percentages = {
            class_name: round(float((prediction == class_id).sum() / total_pixels * 100), 4)
            for class_id, class_name in enumerate(classes, start=1)
        }
        condition_classes = self._condition_classes(dataset, classes)
        affected_area_percent = round(
            sum(class_percentages.values()),
            4,
        )
        condition_area_fraction = sum(
            class_percentages[name] for name in condition_classes
        ) / 100
        predicted_confidence = float(probabilities.max(dim=1).values.mean().item())
        overlay_data_url = (
            self._create_overlay_data_url(original, prediction, len(classes))
            if include_overlay
            else None
        )
        score = None
        priority_label = None
        if condition_classes:
            if dataset == "corrosion":
                severity_weights = {
                    name: (3 if "severe" in name.lower() else 2 if "poor" in name.lower() else 1)
                    for name in condition_classes
                }
                severity_fraction = sum(
                    class_percentages[name] * severity_weights[name]
                    for name in condition_classes
                ) / 300
                score = condition_score(severity_fraction, confidence=predicted_confidence)
            else:
                score = condition_score(
                    condition_area_fraction,
                    confidence=predicted_confidence,
                )
            priority_label = priority(score)
        return PredictionResponse(
            filename=image.filename or "upload",
            dataset=dataset,
            model_version=str(checkpoint.get("model_version", model_path.stem)),
            latency_ms=round(latency_ms, 3),
            detections=[],
            class_percentages=class_percentages,
            affected_area_percent=affected_area_percent,
            mean_confidence=round(predicted_confidence, 4),
            condition_score=score,
            priority=priority_label,
            overlay_data_url=overlay_data_url,
        )

    @staticmethod
    def _create_overlay_data_url(
        original: Image.Image, prediction: np.ndarray, class_count: int
    ) -> str:
        max_side = 1024
        scale = min(1.0, max_side / max(original.size))
        size = (
            max(1, round(original.width * scale)),
            max(1, round(original.height * scale)),
        )
        base = original.resize(size, Image.Resampling.BILINEAR)
        mask = Image.fromarray(prediction.astype(np.uint8)).resize(
            size, Image.Resampling.NEAREST
        )
        base_array = np.asarray(base, dtype=np.uint8).copy()
        mask_array = np.asarray(mask, dtype=np.uint8)
        palette = np.zeros((class_count + 1, 3), dtype=np.uint8)
        for class_id in range(1, class_count + 1):
            hue = (class_id * 0.618033988749895) % 1
            palette[class_id] = np.asarray(
                colorsys.hsv_to_rgb(hue, 0.75, 0.95)
            ) * 255
        foreground = mask_array > 0
        if foreground.any():
            colored = palette[mask_array[foreground]]
            base_array[foreground] = (
                0.55 * base_array[foreground] + 0.45 * colored
            ).astype(np.uint8)
        output = io.BytesIO()
        Image.fromarray(base_array).save(output, format="JPEG", quality=86, optimize=True)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    @staticmethod
    def _condition_classes(dataset: str, classes: list[str]) -> list[str]:
        if dataset == "facade":
            return []
        if dataset == "dacl10k":
            damage_keywords = (
                "crack",
                "cavity",
                "efflorescence",
                "rebar",
                "graffiti",
                "hollow",
                "rockpocket",
                "rust",
                "spall",
                "corrosion",
                "weathering",
                "wetspot",
            )
            return [
                name for name in classes if any(word in name.lower() for word in damage_keywords)
            ]
        if dataset == "floodnet":
            relevant = {"building-flooded", "road-flooded", "water"}
            return [name for name in classes if name in relevant]
        return classes
