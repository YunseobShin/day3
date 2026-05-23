from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
OUT_DIR = PROJECT_DIR / "outputs" / "indicator_experiment"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_RANDOM_STATE = 42
SEEDS = list(range(10))


def build_preprocessor(X_train: pd.DataFrame, add_indicator: bool) -> ColumnTransformer:
    binary_cols = [c for c in ["hypertension", "heart_disease"] if c in X_train.columns]
    continuous_cols = [c for c in ["age", "avg_glucose_level", "bmi"] if c in X_train.columns]
    categorical_cols = [c for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"] if c in X_train.columns]
    missing_cols = [c for c in X_train.columns if X_train[c].isna().any()]

    transformers = [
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
    ]

    if add_indicator and missing_cols:
        transformers.append(
            (
                "missing_indicator",
                MissingIndicator(features="missing-only"),
                missing_cols,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_metrics(y_true, y_pred, y_prob):
    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def summarize_diff(base: np.ndarray, ind: np.ndarray):
    diff = ind - base
    mean_diff = float(diff.mean())
    std_diff = float(diff.std(ddof=1))
    if len(diff) > 1:
        se = std_diff / np.sqrt(len(diff))
        ci_low, ci_high = stats.t.interval(0.95, df=len(diff) - 1, loc=mean_diff, scale=se)
    else:
        ci_low = ci_high = np.nan

    t_res = stats.ttest_rel(ind, base)
    try:
        w_res = stats.wilcoxon(ind, base, zero_method="wilcox", alternative="two-sided", mode="auto")
        wilcoxon_p = float(w_res.pvalue)
    except ValueError:
        wilcoxon_p = np.nan

    return {
        "base_mean": float(base.mean()),
        "ind_mean": float(ind.mean()),
        "base_std": float(base.std(ddof=1)),
        "ind_std": float(ind.std(ddof=1)),
        "diff_mean": mean_diff,
        "diff_std": std_diff,
        "diff_ci95_low": float(ci_low),
        "diff_ci95_high": float(ci_high),
        "paired_t_pvalue": float(t_res.pvalue),
        "wilcoxon_pvalue": wilcoxon_p,
        "improved_count": int((diff > 0).sum()),
        "degraded_count": int((diff < 0).sum()),
        "ties_count": int((diff == 0).sum()),
    }


def run_experiment():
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

    base_preprocessor = build_preprocessor(X_train, add_indicator=False)
    ind_preprocessor = build_preprocessor(X_train, add_indicator=True)

    records = []

    for seed in SEEDS:
        for condition_name, preprocessor in [
            ("base", base_preprocessor),
            ("indicator", ind_preprocessor),
        ]:
            model = LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                feature_fraction=0.85,
                bagging_fraction=0.85,
                bagging_freq=1,
                random_state=seed,
                n_jobs=-1,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model),
                ]
            )
            start = time.perf_counter()
            pipeline.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - start
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            metrics = get_metrics(y_test, y_pred, y_prob)
            records.append(
                {
                    "seed": seed,
                    "condition": condition_name,
                    "train_time_sec": fit_seconds,
                    **metrics,
                }
            )

    results = pd.DataFrame(records)
    results_path = OUT_DIR / "seed_results.csv"
    results.to_csv(results_path, index=False)

    summary_rows = []
    for metric in ["auroc", "auprc", "f1"]:
        pivot = results.pivot(index="seed", columns="condition", values=metric)
        base = pivot["base"].to_numpy()
        ind = pivot["indicator"].to_numpy()
        summary_rows.append({"metric": metric, **summarize_diff(base, ind)})

    summary = pd.DataFrame(summary_rows)
    summary_path = OUT_DIR / "summary_stats.csv"
    summary.to_csv(summary_path, index=False)

    split_summary = pd.DataFrame(
        [
            {"split": "train", "rows": len(X_train), "positive": int(y_train.sum()), "positive_rate": float(y_train.mean())},
            {"split": "test", "rows": len(X_test), "positive": int(y_test.sum()), "positive_rate": float(y_test.mean())},
        ]
    )
    split_path = OUT_DIR / "split_summary.csv"
    split_summary.to_csv(split_path, index=False)

    print("SPLIT")
    print(split_summary.to_string(index=False))
    print("\nPER-SEED RESULTS")
    print(results.sort_values(["condition", "seed"]).to_string(index=False))
    print("\nSUMMARY")
    print(summary.to_string(index=False))
    print("\nSAVED")
    for p in [results_path, summary_path, split_path]:
        print(p)


if __name__ == "__main__":
    run_experiment()
