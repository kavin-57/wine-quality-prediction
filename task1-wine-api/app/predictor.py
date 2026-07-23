from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd


FEATURES_API_NAMES = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

FEATURES_TRAIN_NAMES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]


class PredictorService:
    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.model = None
        self.scaler = None
        self.model_info: Dict = {}
        self.metrics: Dict = {}

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.scaler is not None

    def load(self) -> None:
        model_path = self.artifacts_dir / "model.joblib"
        scaler_path = self.artifacts_dir / "scaler.joblib"
        model_info_path = self.artifacts_dir / "model_info.json"
        metrics_path = self.artifacts_dir / "metrics.json"

        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run `python train.py` first to create artifacts/model.joblib and artifacts/scaler.joblib."
            )

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

        if model_info_path.exists():
            with open(model_info_path, "r", encoding="utf-8") as f:
                self.model_info = json.load(f)
        else:
            self.model_info = {
                "model_version": "unknown",
                "model_type": type(self.model).__name__,
                "features": FEATURES_API_NAMES,
                "target_definition": "Binary classification: good vs not_good",
            }

        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)
        else:
            self.metrics = {}

    def _to_dataframe(self, records: List[Dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        missing = [col for col in FEATURES_API_NAMES if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")

        # Keep exact feature order
        df = df[FEATURES_API_NAMES]

        rename_map = dict(zip(FEATURES_API_NAMES, FEATURES_TRAIN_NAMES))
        df = df.rename(columns=rename_map)
        return df

    def predict(self, record: Dict) -> Dict:
        predictions = self.predict_batch([record])
        return predictions[0]

    def predict_batch(self, records: List[Dict]) -> List[Dict]:
        if not self.is_ready:
            raise RuntimeError("Model is not loaded.")

        df = self._to_dataframe(records)
        X_scaled = self.scaler.transform(df)

        y_pred = self.model.predict(X_scaled)

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X_scaled)
            confidence = np.max(proba, axis=1)
        else:
            confidence = np.ones(shape=(len(y_pred),), dtype=float)

        model_version = self.model_info.get("model_version", "unknown")

        output: List[Dict] = []
        for pred, conf in zip(y_pred, confidence):
            pred_int = int(pred)
            output.append(
                {
                    "prediction": pred_int,
                    "label": "good" if pred_int == 1 else "not_good",
                    "confidence": float(conf),
                    "model_version": model_version,
                }
            )

        return output
