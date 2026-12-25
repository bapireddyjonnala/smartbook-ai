from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.ml.features import FEATURE_COLUMNS, build_booking_features
from app.ml.train import _humanize_feature_name, extract_coefficients
from app.models.booking import Booking

_model_cache: dict[str, tuple[float, dict[str, Any]]] = {}


class ModelNotTrainedError(Exception):
    """Raised when no trained no-show model artifact exists yet."""


def _load_artifact(model_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(model_path or get_settings().MODEL_PATH)
    if not path.is_file():
        raise ModelNotTrainedError(
            "No-show prediction model has not been trained yet. "
            "Run 'python -m app.ml.train' after seeding or collecting past bookings."
        )

    cache_key = str(path.resolve())
    mtime = path.stat().st_mtime
    cached = _model_cache.get(cache_key)
    if cached is not None and cached[0] == mtime:
        return cached[1]

    artifact = joblib.load(path)
    _model_cache[cache_key] = (mtime, artifact)
    return artifact


def is_model_available(model_path: str | Path | None = None) -> bool:
    """Return True if a trained joblib artifact file exists on disk."""
    path = Path(model_path or get_settings().MODEL_PATH)
    return path.is_file()


def get_model_metadata(model_path: str | Path | None = None) -> dict[str, Any]:
    """Return metrics, timestamps, and global feature coefficients for the active model."""
    artifact = _load_artifact(model_path)
    pipeline: Pipeline = artifact["pipeline"]
    coefficients = artifact.get("coefficients")
    if not coefficients:
        coefficients = extract_coefficients(pipeline)

    return {
        "trained_at": artifact.get("trained_at"),
        "sample_count": int(artifact.get("sample_count", 0)),
        "no_show_rate": artifact.get("no_show_rate"),
        "metrics": artifact.get("metrics", {"accuracy": None, "roc_auc": None}),
        "coefficients": coefficients,
    }


def _risk_level(probability: float) -> str:
    if probability >= 0.65:
        return "high"
    if probability >= 0.35:
        return "medium"
    return "low"


def recommended_action(risk_level: str) -> str:
    if risk_level == "high":
        return "High risk: send an SMS + personal confirmation call 24h prior, or keep a backup standby slot."
    if risk_level == "medium":
        return "Medium risk: send an automated reminder 24h and 3h before the appointment."
    return "Low risk: standard booking confirmation is sufficient."


def _compute_local_factors(
    pipeline: Pipeline, features_df: Any, top_k: int = 5
) -> list[dict[str, Any]]:
    """Compute exact log-odds feature contributions for a single prediction."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier: LogisticRegression = pipeline.named_steps["classifier"]

    transformed = preprocessor.transform(features_df)
    if hasattr(transformed, "toarray"):
        values = np.asarray(transformed.toarray()[0], dtype=float)
    else:
        values = np.asarray(transformed[0], dtype=float)

    weights = np.asarray(classifier.coef_[0], dtype=float)
    names = list(preprocessor.get_feature_names_out())

    factors = []
    for name, val, weight in zip(names, values, weights):
        contribution = float(val * weight)
        if abs(contribution) < 1e-6:
            continue
        factors.append(
            {
                "feature": name,
                "label": _humanize_feature_name(name),
                "contribution": round(contribution, 4),
                "direction": "increases_risk" if contribution > 0 else "reduces_risk",
            }
        )
    factors.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return factors[:top_k]


def predict_no_show_risk(
    db: Session,
    booking: Booking,
    *,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Predict no-show probability and local contributing factors for a booking."""
    artifact = _load_artifact(model_path)
    pipeline: Pipeline = artifact["pipeline"]
    features_df = build_booking_features(db, booking)
    probability = float(pipeline.predict_proba(features_df)[0][1])
    probability = round(probability, 4)
    level = _risk_level(probability)

    return {
        "booking_id": booking.id,
        "no_show_probability": probability,
        "risk_level": level,
        "recommendation": recommended_action(level),
        "features": features_df.iloc[0].to_dict(),
        "top_factors": _compute_local_factors(pipeline, features_df),
        "model_trained_at": artifact.get("trained_at"),
    }


def simulate_no_show_risk(
    *,
    day_of_week: int,
    hour: int,
    lead_time_days: float,
    past_no_show_count: int,
    service_type: str,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run real-time 'what-if' risk prediction for hypothetical booking parameters."""
    artifact = _load_artifact(model_path)
    pipeline: Pipeline = artifact["pipeline"]
    row = {
        "day_of_week": int(day_of_week),
        "hour": int(hour),
        "lead_time_days": float(lead_time_days),
        "past_no_show_count": int(past_no_show_count),
        "service_type": str(service_type),
    }
    features_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    probability = round(float(pipeline.predict_proba(features_df)[0][1]), 4)
    level = _risk_level(probability)

    return {
        "no_show_probability": probability,
        "risk_level": level,
        "recommendation": recommended_action(level),
        "features": row,
        "top_factors": _compute_local_factors(pipeline, features_df),
        "model_trained_at": artifact.get("trained_at"),
    }
