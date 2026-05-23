from pathlib import Path
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    binary_cols = [c for c in ["hypertension", "heart_disease"] if c in X_train.columns]
    continuous_cols = [c for c in ["age", "avg_glucose_level", "bmi"] if c in X_train.columns]
    categorical_cols = [
        c
        for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
        if c in X_train.columns
    ]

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
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def metrics_from_predictions(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
        "specificity": specificity,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
    }


def main():
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
    out_dir = project_dir / "outputs" / "stroke_model_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X = df.drop(columns=["stroke", "id"])
    y = df["stroke"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
        ),
    }

    metrics_rows = []
    prob_tables = []

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = metrics_from_predictions(y_test, y_pred, y_prob)
        metrics_rows.append({"model": model_name, "train_time_sec": fit_seconds, **metrics})

        prob_tables.append(
            pd.DataFrame(
                {
                    "row_index": X_test.index,
                    "y_true": y_test.values,
                    "y_prob": y_prob,
                    "model": model_name,
                }
            )
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("model").reset_index(drop=True)
    probs_df = pd.concat(prob_tables, ignore_index=True)

    metrics_path = out_dir / "model_metrics.csv"
    probs_path = out_dir / "test_y_prob.csv"
    split_path = out_dir / "split_summary.csv"

    metrics_df.to_csv(metrics_path, index=False)
    probs_df.to_csv(probs_path, index=False)
    pd.DataFrame(
        [
            {"split": "train", "rows": len(X_train), "positive": int(y_train.sum()), "positive_rate": y_train.mean()},
            {"split": "test", "rows": len(X_test), "positive": int(y_test.sum()), "positive_rate": y_test.mean()},
        ]
    ).to_csv(split_path, index=False)

    for model_name in models:
        safe_name = model_name.lower().replace(" ", "_")
        probs_df[probs_df["model"] == model_name].to_csv(out_dir / f"{safe_name}_y_prob.csv", index=False)

    print("SPLIT_SUMMARY")
    print(pd.read_csv(split_path).to_string(index=False))
    print("\nMODEL_METRICS")
    print(metrics_df.to_string(index=False))
    print("\nSAVED_FILES")
    for p in [metrics_path, probs_path, split_path]:
        print(p)


if __name__ == "__main__":
    main()
