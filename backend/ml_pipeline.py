"""Notebook-matched preprocessing, training, and prediction helpers.

The notebook's Drive path is intentionally absent. Callers supply the CSV data
that the user uploaded through the web application.
"""

from __future__ import annotations

from math import ceil
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

TARGET_COLUMN = "risk"
FEATURE_COLUMNS = (
    "heart_rate",
    "respiratory_rate",
    "body_temperature",
    "spo2",
    "systolic_bp",
    "diastolic_bp",
    "age",
    "gender_male",
    "weight_kg",
    "height_m",
)
CANONICAL_COLUMNS = (*FEATURE_COLUMNS, TARGET_COLUMN)
CLASS_VALUES = (0, 1)
CLASS_LABELS = ("Low Risk (0)", "High Risk (1)")
NOTEBOOK_TEST_SIZE = 0.20
NOTEBOOK_RANDOM_STATE = 42
KNN_NEIGHBORS = 15

DROP_COLUMNS = (
    "Derived_BMI",
    "Derived_MAP",
    "Derived_Pulse_Pressure",
    "Derived_HRV",
    "Patient ID",
    "Timestamp",
)
RAW_SYSTOLIC_COLUMN = "Systolic Blood Pressure"
RAW_DIASTOLIC_COLUMN = "Diastolic Blood Pressure"

MODEL_NAMES = {
    "knn": "K-Nearest Neighbors (k=15)",
    "decision_tree": "Decision Tree",
}


class DataValidationError(ValueError):
    """Raised when uploaded or prediction data fail notebook requirements."""


def _row_numbers(mask: pd.Series, *, offset: int = 2, limit: int = 5) -> list[int]:
    """Return human-readable CSV line numbers for a boolean mask."""
    return [int(index) + offset for index in np.flatnonzero(mask.to_numpy())[:limit]]


def _format_rows(rows: Iterable[int]) -> str:
    shown = list(rows)
    return ", ".join(str(row) for row in shown)


def _coerce_numeric_column(series: pd.Series, column: str) -> pd.Series:
    converted = pd.to_numeric(series, errors="coerce")
    empty = series.isna() | series.astype("string").str.strip().eq("").fillna(False)

    invalid = converted.isna() & ~empty
    if invalid.any():
        rows = _format_rows(_row_numbers(invalid))
        values = series.loc[invalid].astype(str).drop_duplicates().head(3).tolist()
        raise DataValidationError(
            f"Column '{column}' contains non-numeric values at CSV row(s) {rows}: {values}. "
            "Use valid numeric values and upload the CSV again."
        )

    if empty.any():
        rows = _format_rows(_row_numbers(empty))
        raise DataValidationError(
            f"Column '{column}' has missing values at CSV row(s) {rows}. "
            "The notebook workflow does not fill missing values; correct the CSV and upload it again."
        )

    non_finite = converted.map(lambda value: not np.isfinite(float(value)))
    if non_finite.any():
        rows = _format_rows(_row_numbers(non_finite))
        raise DataValidationError(
            f"Column '{column}' contains infinite or non-finite values at CSV row(s) {rows}. "
            "Replace them with valid finite numbers."
        )

    return converted.astype(float)


def _map_category(series: pd.Series, column: str, mapping: dict[str, int]) -> pd.Series:
    normalized = series.astype("string").str.strip().str.title()
    mapped = normalized.map(mapping)
    invalid = mapped.isna()
    if invalid.any():
        rows = _format_rows(_row_numbers(invalid))
        missing = series.isna() | series.astype("string").str.strip().eq("").fillna(False)
        if (invalid & missing).any():
            raise DataValidationError(
                f"Column '{column}' is missing at CSV row(s) {_format_rows(_row_numbers(invalid & missing))}. "
                "The notebook requires every row to have a value."
            )
        invalid_values = series.loc[invalid & ~missing].astype(str).drop_duplicates().head(5).tolist()
        allowed = ", ".join(mapping.keys())
        raise DataValidationError(
            f"Column '{column}' contains unsupported value(s) {invalid_values} at CSV row(s) {rows}. "
            f"Expected one of: {allowed}."
        )
    return mapped.astype(int)


def validate_canonical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the notebook's 10 features plus binary target."""
    missing_columns = [column for column in CANONICAL_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise DataValidationError(
            "The processed dataset is missing required notebook column(s): "
            f"{', '.join(missing_columns)}."
        )

    cleaned = frame.loc[:, list(CANONICAL_COLUMNS)].copy()
    for column in FEATURE_COLUMNS:
        cleaned[column] = _coerce_numeric_column(cleaned[column], column)

    risk = _coerce_numeric_column(cleaned[TARGET_COLUMN], TARGET_COLUMN)
    unsupported_risk = ~risk.isin(CLASS_VALUES)
    if unsupported_risk.any():
        values = risk.loc[unsupported_risk].drop_duplicates().head(5).tolist()
        rows = _format_rows(_row_numbers(unsupported_risk))
        raise DataValidationError(
            f"Target 'risk' contains unsupported value(s) {values} at CSV row(s) {rows}. "
            "Expected 0 (Low Risk) or 1 (High Risk)."
        )
    cleaned[TARGET_COLUMN] = risk.astype(int)

    invalid_gender = ~cleaned["gender_male"].isin((0.0, 1.0))
    if invalid_gender.any():
        values = cleaned.loc[invalid_gender, "gender_male"].drop_duplicates().head(5).tolist()
        rows = _format_rows(_row_numbers(invalid_gender))
        raise DataValidationError(
            f"Feature 'gender_male' contains unsupported value(s) {values} at CSV row(s) {rows}. "
            "Expected 0 (Female) or 1 (Male)."
        )

    invalid_pressure = cleaned["systolic_bp"] <= cleaned["diastolic_bp"]
    if invalid_pressure.any():
        rows = _format_rows(_row_numbers(invalid_pressure))
        raise DataValidationError(
            "Systolic blood pressure must be greater than diastolic blood pressure. "
            f"The notebook's sanity check failed at CSV row(s) {rows}."
        )

    return cleaned


def prepare_uploaded_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Apply the notebook's cleaning, encodings, checks, renaming, and dedupe.

    Returns the cleaned frame, original row count, and number of duplicate rows
    removed. Also accepts an already notebook-shaped CSV with canonical headers.
    """
    source_rows = len(frame)
    if source_rows == 0:
        raise DataValidationError("The uploaded CSV has no data rows.")

    if set(CANONICAL_COLUMNS).issubset(frame.columns):
        cleaned = validate_canonical_frame(frame)
    else:
        missing_drop_columns = [column for column in DROP_COLUMNS if column not in frame.columns]
        if missing_drop_columns:
            raise DataValidationError(
                "This CSV does not match the notebook's raw input schema. Missing column(s) "
                f"that the notebook drops: {', '.join(missing_drop_columns)}. "
                "Upload the source human_vital_signs_dataset_2024.csv or a CSV with the notebook's canonical columns."
            )

        raw = frame.drop(columns=list(DROP_COLUMNS)).copy()
        expected_count = len(CANONICAL_COLUMNS)
        if len(raw.columns) != expected_count:
            raise DataValidationError(
                "After the notebook's six column drops, the CSV should contain exactly "
                f"{expected_count} columns in notebook order; found {len(raw.columns)}."
            )

        # The notebook renames the remaining columns by position. Verify the
        # named columns it uses for encoding and the blood-pressure sanity check
        # are in those expected positions before applying that positional rename.
        positional_checks = {
            4: RAW_SYSTOLIC_COLUMN,
            5: RAW_DIASTOLIC_COLUMN,
            7: "Gender",
            10: "Risk Category",
        }
        for position, expected_name in positional_checks.items():
            if raw.columns[position] != expected_name:
                raise DataValidationError(
                    "The CSV columns are not in the order expected by the notebook. "
                    f"Column {position + 1} after the notebook's drops should be '{expected_name}', "
                    f"but is '{raw.columns[position]}'."
                )

        raw["Gender"] = _map_category(raw["Gender"], "Gender", {"Female": 0, "Male": 1})
        raw["Risk Category"] = _map_category(
            raw["Risk Category"],
            "Risk Category",
            {"Low Risk": 0, "High Risk": 1},
        )
        raw.columns = list(CANONICAL_COLUMNS)
        cleaned = validate_canonical_frame(raw)

    before_deduplication = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_deduplication - len(cleaned)
    if cleaned.empty:
        raise DataValidationError("No rows remain after the notebook's duplicate-row removal step.")
    return cleaned, source_rows, duplicates_removed


def validate_prediction_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Validate required prediction inputs without imputing missing values."""
    if not records:
        raise DataValidationError("Provide at least one prediction record.")

    rows: list[dict[str, float]] = []
    for record_number, record in enumerate(records, start=1):
        missing = [
            column for column in FEATURE_COLUMNS
            if column not in record or record[column] is None or str(record[column]).strip() == ""
        ]
        if missing:
            raise DataValidationError(
                f"Prediction record {record_number} is missing required feature(s): {', '.join(missing)}."
            )

        row: dict[str, float] = {}
        for column in FEATURE_COLUMNS:
            value = record[column]
            if isinstance(value, bool):
                raise DataValidationError(f"Prediction feature '{column}' must be numeric, not boolean.")
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                raise DataValidationError(
                    f"Prediction feature '{column}' in record {record_number} must be a valid number."
                ) from None
            if not np.isfinite(numeric_value):
                raise DataValidationError(
                    f"Prediction feature '{column}' in record {record_number} must be finite."
                )
            row[column] = numeric_value

        if row["gender_male"] not in (0.0, 1.0):
            raise DataValidationError(
                f"Prediction feature 'gender_male' in record {record_number} must be 0 (Female) or 1 (Male)."
            )
        if row["systolic_bp"] <= row["diastolic_bp"]:
            raise DataValidationError(
                f"Prediction record {record_number} must have systolic_bp greater than diastolic_bp."
            )
        rows.append(row)

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def train_models(
    frame: pd.DataFrame,
    model_names: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train selected notebook models and return UI results plus fitted models."""
    validated = validate_canonical_frame(frame)
    if not model_names:
        raise DataValidationError("Select KNN, Decision Tree, or both models to train.")
    unknown_models = sorted(set(model_names) - set(MODEL_NAMES))
    if unknown_models:
        raise DataValidationError(f"Unknown model selection(s): {', '.join(unknown_models)}.")

    y = validated[TARGET_COLUMN]
    class_counts = y.value_counts().reindex(CLASS_VALUES, fill_value=0)
    absent_classes = [class_value for class_value, count in class_counts.items() if count == 0]
    if absent_classes:
        raise DataValidationError("The target must contain both classes: 0 (Low Risk) and 1 (High Risk).")
    if class_counts.min() < 2:
        raise DataValidationError(
            "The stratified 80/20 split needs at least two records for each risk class. "
            "Add valid source rows and upload again."
        )

    X = validated.loc[:, list(FEATURE_COLUMNS)]
    test_rows = ceil(NOTEBOOK_TEST_SIZE * len(validated))
    train_rows = len(validated) - test_rows
    if train_rows < KNN_NEIGHBORS:
        minimum_rows = KNN_NEIGHBORS + ceil(KNN_NEIGHBORS * NOTEBOOK_TEST_SIZE / (1 - NOTEBOOK_TEST_SIZE))
        raise DataValidationError(
            f"KNN requires {KNN_NEIGHBORS} training rows for n_neighbors=15. "
            f"This 80/20 split would leave {train_rows}; upload at least about {minimum_rows} valid rows."
        )
    if test_rows < len(CLASS_VALUES):
        raise DataValidationError(
            "The 20% test split is too small to include both classes. Upload more valid rows."
        )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=NOTEBOOK_TEST_SIZE,
            random_state=NOTEBOOK_RANDOM_STATE,
            stratify=y,
        )
    except ValueError as exc:
        raise DataValidationError(f"Could not create the notebook's stratified 80/20 split: {exc}") from exc

    selected = list(dict.fromkeys(model_names))
    fitted: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    target_names = list(CLASS_LABELS)

    for model_key in selected:
        if model_key == "knn":
            model = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS, n_jobs=-1),
            )
        else:
            model = DecisionTreeClassifier(max_depth=5, random_state=NOTEBOOK_RANDOM_STATE)

        try:
            model.fit(X_train, y_train)
            predicted = model.predict(X_test)
        except (ValueError, TypeError) as exc:
            raise DataValidationError(f"{MODEL_NAMES[model_key]} could not train on this CSV: {exc}") from exc

        report = classification_report(
            y_test,
            predicted,
            labels=list(CLASS_VALUES),
            target_names=target_names,
            digits=4,
            zero_division=0,
        )
        report_values = classification_report(
            y_test,
            predicted,
            labels=list(CLASS_VALUES),
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )
        macro = report_values["macro avg"]
        metrics = {
            "accuracy": float(report_values["accuracy"]),
            "precision_macro": float(macro["precision"]),
            "recall_macro": float(macro["recall"]),
            "f1_macro": float(macro["f1-score"]),
        }
        matrix = confusion_matrix(y_test, predicted, labels=list(CLASS_VALUES))
        fitted[model_key] = model
        results.append({
            "key": model_key,
            "name": MODEL_NAMES[model_key],
            "metrics": metrics,
            "confusion_matrix": matrix.astype(int).tolist(),
            "class_labels": list(CLASS_LABELS),
            "classification_report": report,
        })

    response = {
        "target": TARGET_COLUMN,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "dropped_target_rows": 0,
        "dropped_empty_features": [],
        "numeric_features": list(FEATURE_COLUMNS),
        "categorical_features": [],
        "split_note": None,
        "preprocessing": {
            "numeric": "All ten notebook features are validated numeric values; no missing values are imputed.",
            "categorical": "Gender and risk text labels are normalized and encoded during CSV preprocessing.",
            "fit_scope": "KNN StandardScaler is fitted on the training split only. Decision Tree uses the unscaled notebook features.",
        },
        "results": results,
    }
    return response, fitted
