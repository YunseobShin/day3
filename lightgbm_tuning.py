from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
OUT_DIR = PROJECT_DIR / "outputs" / "lgbm_tuning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_RANDOM_STATE = 42
RANDOM_STATE = 42


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    binary_cols = [c for c in ["hypertension", "heart_disease"] if c in X_train.columns]
    continuous_cols = [c for c in ["age", "avg_glucose_level", "bmi"] if c in X_train.columns]
    categorical_cols = [c for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"] if c in X_train.columns]
    missing_cols = [c for c in X_train.columns if X_train[c].isna().any()]

    return ColumnTransformer(
        transformers=[
            (
                "continuous",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                continuous_cols,
            ),
            (
                "binary",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                    ]
                ),
                binary_cols,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            ),
            (
                "missing_indicator",
                MissingIndicator(features="missing-only"),
                missing_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def metrics(y_true, y_pred, y_prob):
    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["stroke", "id"])
    y = df["stroke"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SPLIT_RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    n_pos = int(y_train.sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / n_pos

    grid = [
        {"label": "baseline", "n_estimators": 200, "max_depth": -1, "min_child_samples": 20},
        {"label": "more_trees", "n_estimators": 300, "max_depth": -1, "min_child_samples": 20},
        {"label": "shallower", "n_estimators": 200, "max_depth": 4, "min_child_samples": 20},
        {"label": "stricter_leaf", "n_estimators": 200, "max_depth": -1, "min_child_samples": 40},
        {"label": "riskier_overfit", "n_estimators": 500, "max_depth": -1, "min_child_samples": 5},
    ]

    rows = []
    for cfg in grid:
        model = LGBMClassifier(
            n_estimators=cfg["n_estimators"],
            learning_rate=0.05,
            max_depth=cfg["max_depth"],
            min_child_samples=cfg["min_child_samples"],
            feature_fraction=0.85,
            bagging_fraction=0.85,
            bagging_freq=1,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            force_col_wise=True,
            verbosity=-1,
        )
        start = time.perf_counter()
        model.fit(X_train_t, np.asarray(y_train))
        fit_sec = time.perf_counter() - start

        train_prob = model.predict_proba(X_train_t)[:, 1]
        test_prob = model.predict_proba(X_test_t)[:, 1]
        train_pred = (train_prob >= 0.5).astype(int)
        test_pred = (test_prob >= 0.5).astype(int)

        train_auc = roc_auc_score(y_train, train_prob)
        test_metrics = metrics(y_test, test_pred, test_prob)

        rows.append(
            {
                "model": "LightGBM",
                "setting": cfg["label"],
                "n_estimators": cfg["n_estimators"],
                "max_depth": cfg["max_depth"],
                "min_samples_leaf": cfg["min_child_samples"],
                "train_time_sec": fit_sec,
                "train_auroc": train_auc,
                "auroc": test_metrics["auroc"],
                "auprc": test_metrics["auprc"],
                "f1": test_metrics["f1"],
                "sensitivity": test_metrics["sensitivity"],
                "precision": test_metrics["precision"],
                "gap_train_test": train_auc - test_metrics["auroc"],
            }
        )

    result = pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    out_path = OUT_DIR / "tuning_results.csv"
    result.to_csv(out_path, index=False)

    print(result.to_string(index=False))
    print("\nSAVED", out_path)


if __name__ == "__main__":
    main()
