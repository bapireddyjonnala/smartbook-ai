from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.ml.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_training_dataset,
)


def _build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _humanize_feature_name(raw_name: str) -> str:
    cleaned = raw_name
    for prefix in ("num__", "cat__"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    labels = {
        "day_of_week": "Day of week",
        "hour": "Appointment hour",
        "lead_time_days": "Lead time (days)",
        "past_no_show_count": "Past no-shows",
    }
    if cleaned in labels:
        return labels[cleaned]
    if cleaned.startswith("service_type_"):
        return f"Service: {cleaned[len('service_type_'):]}"
    return cleaned.replace("_", " ").capitalize()


def extract_coefficients(pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extract sorted logistic regression feature coefficients for interpretability."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier: LogisticRegression = pipeline.named_steps["classifier"]
    names = list(preprocessor.get_feature_names_out())
    weights = np.asarray(classifier.coef_[0], dtype=float)

    items = [
        {
            "feature": name,
            "label": _humanize_feature_name(name),
            "coefficient": round(float(weight), 4),
            "direction": "increases_risk" if weight > 0 else "reduces_risk",
        }
        for name, weight in zip(names, weights)
    ]
    items.sort(key=lambda item: abs(item["coefficient"]), reverse=True)
    return items


def train_model(
    db: Session,
    *,
    model_path: str | Path | None = None,
    min_samples: int = 10,
) -> dict[str, Any]:
    """Fit a logistic regression no-show model and persist it with joblib."""
    X, y = build_training_dataset(db)

    if len(X) < min_samples:
        raise ValueError(
            f"Need at least {min_samples} finalized bookings to train (found {len(X)})."
        )

    if y.nunique() < 2:
        raise ValueError(
            "Training data must contain both 'completed' and 'no_show' bookings."
        )

    metrics: dict[str, float | None] = {"accuracy": None, "roc_auc": None}
    min_class_count = int(y.value_counts().min())
    if len(X) >= 20 and min_class_count >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        eval_pipeline = _build_pipeline()
        eval_pipeline.fit(X_train, y_train)
        y_pred = eval_pipeline.predict(X_test)
        y_prob = eval_pipeline.predict_proba(X_test)[:, 1]
        metrics["accuracy"] = round(float(accuracy_score(y_test, y_pred)), 4)
        if y_test.nunique() == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(y_test, y_prob)), 4)

    final_pipeline = _build_pipeline()
    final_pipeline.fit(X, y)
    coefficients = extract_coefficients(final_pipeline)

    target_path = Path(model_path or get_settings().MODEL_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    trained_at = datetime.now(timezone.utc).isoformat()
    artifact = {
        "pipeline": final_pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "trained_at": trained_at,
        "sample_count": int(len(X)),
        "no_show_rate": round(float(y.mean()), 4),
        "metrics": metrics,
        "coefficients": coefficients,
    }
    joblib.dump(artifact, target_path)

    return {
        "model_path": str(target_path),
        "trained_at": trained_at,
        "sample_count": int(len(X)),
        "no_show_rate": artifact["no_show_rate"],
        "metrics": metrics,
        "coefficients": coefficients,
    }


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    session_factory = get_session_factory()
    with session_factory() as db:
        summary = train_model(db)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
