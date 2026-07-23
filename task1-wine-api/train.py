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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"
ARTIFACTS_DIR = Path("artifacts")
DATA_DIR = Path("data")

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


def clip_outliers_iqr(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    clipped = df.copy()
    for col in columns:
        q1 = clipped[col].quantile(0.25)
        q3 = clipped[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        clipped[col] = clipped[col].clip(lower=lower, upper=upper)
    return clipped


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    cleaned = df.copy()

    # Fill missing values (if any) with median
    for col in FEATURE_COLUMNS:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    # Outlier handling via IQR clipping
    cleaned = clip_outliers_iqr(cleaned, FEATURE_COLUMNS)

    # Classification target: good wine if quality >= 7
    y = (cleaned["quality"] >= 7).astype(int)
    X = cleaned[FEATURE_COLUMNS]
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


def cross_val_summary(model, X: np.ndarray, y: pd.Series, cv) -> Dict[str, float]:
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return {f"cv_{metric}": float(scores[f"test_{metric}"].mean()) for metric in scoring}


def main() -> None:
    ensure_directories()

    df = download_and_load_data()
    run_eda(df)

    X, y = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    lr = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)

    lr_cv = cross_val_summary(lr, X_train_scaled, y_train, cv)
    rf_cv = cross_val_summary(rf, X_train_scaled, y_train, cv)

    lr.fit(X_train_scaled, y_train)
    rf.fit(X_train_scaled, y_train)

    lr_pred = lr.predict(X_test_scaled)
    rf_pred = rf.predict(X_test_scaled)

    lr_proba = lr.predict_proba(X_test_scaled)[:, 1]
    rf_proba = rf.predict_proba(X_test_scaled)[:, 1]

    lr_test_metrics = evaluate_model(y_test.to_numpy(), lr_pred, lr_proba)
    rf_test_metrics = evaluate_model(y_test.to_numpy(), rf_pred, rf_proba)

    # Choose best by F1 on test before tuning
    baseline_best_name = "random_forest" if rf_test_metrics["f1"] >= lr_test_metrics["f1"] else "logistic_regression"

    if baseline_best_name == "random_forest":
        base_model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
        param_grid = {
            "n_estimators": [150, 250],
            "max_depth": [None, 12],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "class_weight": [None, "balanced"],
        }
    else:
        base_model = LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
        param_grid = {
            "C": [0.01, 0.1, 1.0, 5.0, 10.0],
            "solver": ["lbfgs"],
            "class_weight": [None, "balanced"],
        }

    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train_scaled, y_train)

    best_model = grid.best_estimator_
    tuned_pred = best_model.predict(X_test_scaled)
    tuned_proba = best_model.predict_proba(X_test_scaled)[:, 1]
    tuned_metrics = evaluate_model(y_test.to_numpy(), tuned_pred, tuned_proba)

    # Save confusion matrix plot for tuned model
    cm = np.array(tuned_metrics["confusion_matrix"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Tuned Model Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    # Persist artifacts
    joblib.dump(best_model, ARTIFACTS_DIR / "model.joblib")
    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.joblib")

    metrics_payload = {
        "model_version": MODEL_VERSION,
        "random_state": RANDOM_STATE,
        "dataset_shape": list(df.shape),
        "target_definition": "good if quality >= 7 else not_good",
        "class_distribution": {
            "not_good": int((y == 0).sum()),
            "good": int((y == 1).sum()),
        },
        "baseline_models": {
            "logistic_regression": {
                "cv": lr_cv,
                "test": lr_test_metrics,
            },
            "random_forest": {
                "cv": rf_cv,
                "test": rf_test_metrics,
            },
        },
        "selected_model_for_tuning": baseline_best_name,
        "grid_search": {
            "best_params": grid.best_params_,
            "best_cv_f1": float(grid.best_score_),
        },
        "final_test_metrics": tuned_metrics,
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    model_info = {
        "model_version": MODEL_VERSION,
        "model_type": type(best_model).__name__,
        "features": FEATURES_API_NAMES,
        "target_definition": "Binary classification: good (quality >= 7) vs not_good",
        "threshold": 0.5,
    }

    with open(ARTIFACTS_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)

    print("\nTraining complete.")
    print(f"Best model: {type(best_model).__name__}")
    print(f"Best params: {grid.best_params_}")
    print("Final test metrics:", tuned_metrics)
    print(f"Artifacts saved in: {ARTIFACTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
