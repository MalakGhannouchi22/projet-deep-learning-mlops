"""FastAPI application for Urban Skin."""

import os
import platform

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .inference import DATASETS, InferenceService
from .schemas import (
    BatchPredictionResponse,
    HealthResponse,
    ModelMetadata,
    PredictionResponse,
)

app = FastAPI(
    title="Urban Skin API",
    version="0.1.0",
    description="Damage perception and explainable infrastructure-priority service.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
service = InferenceService()


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    device = os.getenv("DEVICE")
    if not device:
        try:
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    return HealthResponse(
        status="ok",
        model_loaded=service.model_loaded,
        model_version=service.model_version,
        device=device or platform.processor() or "cpu",
    )


@app.get("/model/metadata", response_model=ModelMetadata, tags=["model"])
async def model_metadata(dataset: str = "dacl10k") -> ModelMetadata:
    return service.metadata(dataset)


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(image: UploadFile, dataset: str = "dacl10k") -> PredictionResponse:
    return await service.predict(image, dataset)


@app.post(
    "/predict/visualize",
    response_model=PredictionResponse,
    tags=["inference"],
)
async def predict_visualize(
    image: UploadFile, dataset: str = "dacl10k"
) -> PredictionResponse:
    return await service.predict(image, dataset, include_overlay=True)


@app.post("/analyze", response_model=BatchPredictionResponse, tags=["inference"])
@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
async def predict_batch(
    images: list[UploadFile] = File(...),
    dataset: str = Form("dacl10k"),
    area_name: str = Form("Inspection area", min_length=1, max_length=100),
    include_overlay: bool = Form(False),
) -> BatchPredictionResponse:
    if dataset not in DATASETS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown dataset {dataset!r}. Choose from {', '.join(DATASETS)}.",
        )
    if not images or len(images) > 40:
        raise HTTPException(
            status_code=422,
            detail="Upload between 1 and 40 images per inspection.",
        )

    predictions = []
    errors = []
    for image in images:
        try:
            predictions.append(
                await service.predict(image, dataset, include_overlay=include_overlay)
            )
        except HTTPException as exc:
            if exc.status_code != 400:
                raise
            errors.append(
                {
                    "filename": image.filename or "upload",
                    "detail": str(exc.detail),
                }
            )
    if not predictions:
        raise HTTPException(
            status_code=400,
            detail={"message": "No valid images were uploaded.", "errors": errors},
        )
    priorities = ("urgent", "planned", "monitor")
    priority_counts = {
        label: sum(result.priority == label for result in predictions) for label in priorities
    }
    average_class_percentages = {
        class_name: round(
            sum(result.class_percentages.get(class_name, 0.0) for result in predictions)
            / len(predictions),
            4,
        )
        for class_name in predictions[0].class_percentages
    }
    scored = [
        result.condition_score
        for result in predictions
        if result.condition_score is not None
    ]
    rank = {"urgent": 0, "planned": 1, "monitor": 2, None: 3}
    ranked = sorted(
        predictions,
        key=lambda result: (
            rank[result.priority],
            -result.affected_area_percent,
        ),
    )
    return BatchPredictionResponse(
        dataset=dataset,
        area_name=area_name,
        image_count=len(predictions),
        average_affected_area_percent=round(
            sum(result.affected_area_percent for result in predictions) / len(predictions),
            4,
        ),
        average_condition_score=round(sum(scored) / len(scored), 2) if scored else None,
        priority_counts=priority_counts,
        average_class_percentages=average_class_percentages,
        ranked_photos=ranked,
        errors=errors,
    )
