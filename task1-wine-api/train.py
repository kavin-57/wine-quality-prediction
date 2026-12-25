from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
MODEL_VERSION = "1.1.0"
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"

RED_WINE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
WHITE_WINE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"

FEATURE_COLUMNS = [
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


def ensure_directories() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_and_load_data() -> pd.DataFrame:
    red_path = DATA_DIR / "winequality-red.csv"
    white_path = DATA_DIR / "winequality-white.csv"

    if not red_path.exists():
        pd.read_csv(RED_WINE_URL, sep=";").to_csv(red_path, sep=";", index=False)
    if not white_path.exists():
        pd.read_csv(WHITE_WINE_URL, sep=";").to_csv(white_path, sep=";", index=False)

    red_df = pd.read_csv(red_path, sep=";")
    white_df = pd.read_csv(white_path, sep=";")

    red_df["wine_type"] = "red"
    white_df["wine_type"] = "white"

    df = pd.concat([red_df, white_df], ignore_index=True)
    return df


def run_eda(df: pd.DataFrame) -> None:
    print("=== Basic EDA ===")
    print("Shape:", df.shape)
    print("Missing values per column:\n", df.isna().sum())

    quality_dist = df["quality"].value_counts().sort_index()
    print("Quality distribution:\n", quality_dist)

    # Plot 1: Target distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="quality", hue="quality", palette="viridis", legend=False)
    plt.title("Wine Quality Distribution")
    plt.xlabel("Quality Score")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "quality_distribution.png", dpi=200)
    plt.close()

    # Plot 2: Correlation heatmap
    plt.figure(figsize=(12, 8))
    corr = df[FEATURE_COLUMNS + ["quality"]].corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    # The dataset repeats many rows. A copy in both train and test would inflate scores.
    unique = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {len(df) - len(unique)} duplicate rows")

    # Classification target: good wine if quality >= 7
    y = (unique["quality"] >= 7).astype(int)
    X = unique[FEATURE_COLUMNS]
    return X, y


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float | List[List[int]]]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main() -> None:
    ensure_directories()

    df = download_and_load_data()
    run_eda(df)

    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Each candidate is a pipeline, so scaling is learned from training folds only.
    candidates = {
        "logistic_regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
            {"logisticregression__C": [0.1, 1.0, 10.0],
             "logisticregression__class_weight": [None, "balanced"]},
        ),
        "random_forest": (
            make_pipeline(StandardScaler(), RandomForestClassifier(random_state=RANDOM_STATE)),
            {"randomforestclassifier__n_estimators": [200],
             "randomforestclassifier__max_depth": [None, 12],
             "randomforestclassifier__min_samples_leaf": [1, 2, 4],
             "randomforestclassifier__class_weight": [None, "balanced"]},
        ),
    }

    searches = {}
    for name, (pipeline, grid) in candidates.items():
        searches[name] = GridSearchCV(pipeline, grid, scoring="f1", cv=cv, n_jobs=-1)
        searches[name].fit(X_train, y_train)
        print(f"{name}: cross-validated F1 = {searches[name].best_score_:.3f}")

    # Choose by cross-validation only; the test set is used once, at the end.
    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best_model = searches[best_name].best_estimator_
    test_metrics = evaluate_model(
        y_test.to_numpy(), best_model.predict(X_test), best_model.predict_proba(X_test)[:, 1])

    # Save confusion matrix plot for tuned model
    cm = np.array(test_metrics["confusion_matrix"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix (test set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    # One file holds the scaler and the model together.
    joblib.dump(best_model, ARTIFACTS_DIR / "model.joblib", compress=3)

    metrics_payload = {
        "model_version": MODEL_VERSION,
        "random_state": RANDOM_STATE,
        "rows_total": len(df),
        "rows_after_removing_duplicates": len(X),
        "target_definition": "good if quality >= 7 else not_good",
        "class_distribution": {"not_good": int((y == 0).sum()), "good": int((y == 1).sum())},
        "cross_validated_f1": {n: float(s.best_score_) for n, s in searches.items()},
        "selected_model": best_name,
        "best_params": searches[best_name].best_params_,
        "final_test_metrics": test_metrics,
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    model_info = {
        "model_version": MODEL_VERSION,
        "model_type": type(best_model[-1]).__name__,
        "features": FEATURES_API_NAMES,
        "target_definition": "Binary classification: good (quality >= 7) vs not_good",
        "threshold": 0.5,
    }

    with open(ARTIFACTS_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)

    print("\nTraining complete.")
    print(f"Best model: {best_name}")
    print("Final test metrics:", test_metrics)
    print(f"Artifacts saved in: {ARTIFACTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
