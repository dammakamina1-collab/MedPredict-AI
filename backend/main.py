"""MedPredict AI local data-science API.

Parsed datasets and fitted models are held in process memory. The app does not
persist them to a database or keep an application-managed copy of the raw CSV.
"""

from __future__ import annotations

from math import isclose
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import ml_pipeline

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
PREVIEW_ROWS = 8

app = FastAPI(
    title="MedPredict AI API",
    description="Local CSV preprocessing, classification model training, evaluation, and prediction.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# In-memory stores are deliberately simple for this local learning app.
datasets: dict[str, pd.DataFrame] = {}
models_by_dataset: dict[str, dict[str, dict[str, Any]]] = {}


class TrainRequest(BaseModel):
    dataset_id: str
    target: str
    models: list[Literal["knn", "decision_tree"]] = Field(min_length=1)
    test_size: float = Field(default=0.20, gt=0.1, lt=0.5)


class PredictRequest(BaseModel):
    model: Literal["knn", "decision_tree"]
    records: list[dict[str, Any]] = Field(min_length=1, max_length=100)


def json_value(value: Any) -> Any:
    """Convert pandas/NumPy values to JSON-friendly Python values."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value.item() if isinstance(value, np.generic) else value


def require_dataset(dataset_id: str) -> pd.DataFrame:
    frame = datasets.get(dataset_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="This dataset is no longer in memory. Upload the CSV again.")
    return frame


def column_summary(frame: pd.DataFrame) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        kind = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
        summary.append({
            "name": str(name),
            "kind": kind,
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        })
    return summary


def preview(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): json_value(value) for key, value in record.items()}
        for record in frame.head(PREVIEW_ROWS).to_dict(orient="records")
    ]


def upload_limit_message() -> str:
    megabytes = MAX_UPLOAD_BYTES // (1024 * 1024)
    return f"The CSV exceeds the maximum upload size of {megabytes} MB ({MAX_UPLOAD_BYTES:,} bytes)."


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready",
        "service": "MedPredict AI API",
        "max_upload_bytes": MAX_UPLOAD_BYTES,
    }


@app.post("/api/datasets")
def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Choose a .csv file to upload.")

    # Starlette records the actual received size. Fall back to bounded reads for
    # compatible UploadFile implementations that do not expose that metadata.
    size = file.size
    if size is None:
        size = 0
        file.file.seek(0)
        while chunk := file.file.read(UPLOAD_CHUNK_BYTES):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=upload_limit_message())
        file.file.seek(0)

    if size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=upload_limit_message())
    if size == 0:
        raise HTTPException(status_code=400, detail="The selected CSV is empty.")

    try:
        file.file.seek(0)
        frame = pd.read_csv(file.file)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not read this CSV: {exc}") from exc

    if frame.empty or len(frame.columns) < 2:
        raise HTTPException(status_code=400, detail="The CSV needs at least one data row and two columns (features plus a target).")
    if frame.columns.has_duplicates:
        raise HTTPException(status_code=400, detail="Column names must be unique. Rename duplicate headers and upload again.")
    if any(not str(name).strip() for name in frame.columns):
        raise HTTPException(status_code=400, detail="Every CSV column needs a non-empty header.")

    try:
        frame, source_row_count, duplicates_removed = ml_pipeline.prepare_uploaded_dataset(frame)
    except ml_pipeline.DataValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    dataset_id = str(uuid4())
    datasets[dataset_id] = frame
    models_by_dataset[dataset_id] = {}
    return {
        "dataset_id": dataset_id,
        "filename": file.filename,
        "row_count": int(len(frame)),
        "source_row_count": int(source_row_count),
        "duplicates_removed": int(duplicates_removed),
        "column_count": int(len(frame.columns)),
        "missing_cells": int(frame.isna().sum().sum()),
        "columns": column_summary(frame),
        "preview": preview(frame),
    }


@app.post("/api/train")
def train(request: TrainRequest) -> dict[str, Any]:
    frame = require_dataset(request.dataset_id)
    if request.target != ml_pipeline.TARGET_COLUMN:
        raise HTTPException(
            status_code=400,
            detail="This notebook workflow predicts the 'risk' target. Choose risk and train again.",
        )
    if not isclose(request.test_size, ml_pipeline.NOTEBOOK_TEST_SIZE):
        raise HTTPException(
            status_code=400,
            detail="This notebook workflow uses a fixed 20% test split. Select 20% and train again.",
        )

    try:
        response, fitted_models = ml_pipeline.train_models(frame, request.models)
    except ml_pipeline.DataValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    stored = models_by_dataset.setdefault(request.dataset_id, {})
    for model_key, fitted_model in fitted_models.items():
        stored[model_key] = {
            "pipeline": fitted_model,
            "feature_columns": list(ml_pipeline.FEATURE_COLUMNS),
            "numeric_columns": list(ml_pipeline.FEATURE_COLUMNS),
            "categorical_columns": [],
            "classes": list(ml_pipeline.CLASS_VALUES),
            "target": ml_pipeline.TARGET_COLUMN,
        }

    return {"dataset_id": request.dataset_id, **response}


@app.post("/api/datasets/{dataset_id}/predict")
def predict(dataset_id: str, request: PredictRequest) -> dict[str, Any]:
    require_dataset(dataset_id)
    model_bundle = models_by_dataset.get(dataset_id, {}).get(request.model)
    if model_bundle is None:
        raise HTTPException(status_code=400, detail="Train this model on the current dataset before making predictions.")

    try:
        input_frame = ml_pipeline.validate_prediction_records(request.records)
    except ml_pipeline.DataValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pipeline = model_bundle["pipeline"]
    try:
        predicted = pipeline.predict(input_frame)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"The prediction inputs could not be processed: {exc}") from exc
    try:
        probabilities = pipeline.predict_proba(input_frame)
        model_classes = pipeline.classes_
    except (AttributeError, ValueError):
        probabilities = None
        model_classes = []

    output = []
    for index, label in enumerate(predicted):
        scores = None
        if probabilities is not None:
            scores = {
                str(json_value(class_name)): float(probabilities[index][class_index])
                for class_index, class_name in enumerate(model_classes)
            }
        output.append({
            "prediction": json_value(label),
            "prediction_label": ml_pipeline.CLASS_LABELS[int(label)],
            "class_scores": scores,
        })
    return {
        "model": request.model,
        "target": model_bundle["target"],
        "predictions": output,
        "notice": "Class scores are model outputs, not calibrated clinical risk estimates.",
    }


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, str]:
    datasets.pop(dataset_id, None)
    models_by_dataset.pop(dataset_id, None)
    return {"status": "deleted"}
