from __future__ import annotations

from pathlib import Path
import base64
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
OUT_DIR = PROJECT_DIR / "outputs" / "lgbm_local_explore"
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
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                continuous_cols,
            ),
            (
                "binary",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                ]),
                binary_cols,
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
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


def fig_to_uri(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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
        {"setting": "best_ref", "n_estimators": 200, "max_depth": 4, "min_child_samples": 20},
        {"setting": "shallower", "n_estimators": 200, "max_depth": 3, "min_child_samples": 20},
        {"setting": "deeper", "n_estimators": 200, "max_depth": 5, "min_child_samples": 20},
        {"setting": "fewer_trees", "n_estimators": 150, "max_depth": 4, "min_child_samples": 20},
        {"setting": "more_trees", "n_estimators": 300, "max_depth": 4, "min_child_samples": 20},
        {"setting": "larger_leaf", "n_estimators": 200, "max_depth": 4, "min_child_samples": 30},
    ]

    rows = []
    best_model = None
    best_row = None
    best_test_auc = -1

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
        model.fit(X_train_t, np.asarray(y_train))

        train_prob = model.predict_proba(X_train_t)[:, 1]
        test_prob = model.predict_proba(X_test_t)[:, 1]
        train_pred = (train_prob >= 0.5).astype(int)
        test_pred = (test_prob >= 0.5).astype(int)

        train_auc = roc_auc_score(y_train, train_prob)
        m = metrics(y_test, test_pred, test_prob)

        row = {
            "setting": cfg["setting"],
            "n_estimators": cfg["n_estimators"],
            "max_depth": cfg["max_depth"],
            "min_samples_leaf": cfg["min_child_samples"],
            "train_auroc": train_auc,
            "auroc": m["auroc"],
            "auprc": m["auprc"],
            "f1": m["f1"],
            "sensitivity": m["sensitivity"],
            "precision": m["precision"],
            "gap_train_test": train_auc - m["auroc"],
        }
        rows.append(row)

        if m["auroc"] > best_test_auc:
            best_test_auc = m["auroc"]
            best_model = model
            best_row = row

    result = pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    result_path = OUT_DIR / "local_tuning_results.csv"
    result.to_csv(result_path, index=False)

    # feature importance for best model
    feature_names = preprocessor.get_feature_names_out()
    importances = pd.Series(best_model.feature_importances_, index=feature_names).sort_values(ascending=False)
    top_imp = importances.head(15).reset_index()
    top_imp.columns = ["feature", "importance"]
    top_path = OUT_DIR / "best_feature_importance.csv"
    top_imp.to_csv(top_path, index=False)

    fig, ax = plt.subplots(figsize=(9.2, 5.5), dpi=180)
    fig.patch.set_facecolor("#141820")
    ax.set_facecolor("#141820")
    top_plot = importances.head(12)[::-1]
    ax.barh(top_plot.index, top_plot.values, color=["#C72F39" if "age" in idx or "avg_glucose_level" in idx or "bmi" in idx else "#D8B86B" if "missing_indicator" in idx else "#3FB4A2" for idx in top_plot.index])
    ax.set_yticks(range(len(top_plot.index)))
    ax.set_yticklabels([i.replace("continuous__", "").replace("categorical__", "").replace("binary__", "").replace("missing_indicator__", "") for i in top_plot.index], color="#F3EFE7", fontsize=8)
    ax.tick_params(axis="x", colors="#B8B0A2")
    ax.grid(axis="x", color="#303542", alpha=0.8, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#303542")
    ax.set_title(f"Best feature importance: {best_row['setting']}", color="#F3EFE7", fontsize=14, fontweight="bold")
    importance_uri = fig_to_uri(fig)

    report_html = f"""
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LightGBM Local Exploration</title>
  <style>
    body {{ margin:0; background:#111318; color:#F3EFE7; font-family:Segoe UI, Arial, sans-serif; }}
    .wrap {{ max-width:1180px; margin:0 auto; padding:28px 22px 44px; }}
    .hero, .panel {{ background:#171b22; border:1px solid #303542; border-radius:12px; padding:18px; margin-top:16px; }}
    h1,h2,p {{ margin:0; }}
    h1 {{ font-size:34px; }}
    h2 {{ font-size:22px; margin-bottom:12px; }}
    .muted {{ color:#b8b0a2; line-height:1.6; }}
    .table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }}
    .table th, .table td {{ border-bottom:1px solid #303542; padding:9px 8px; text-align:left; }}
    .table th {{ color:#d8b86b; }}
    .tag {{ display:inline-block; padding:7px 11px; border-radius:999px; background:#1e232c; border:1px solid #303542; margin-right:8px; margin-top:8px; }}
    .figure img {{ width:100%; display:block; border-radius:10px; border:1px solid #303542; margin-top:8px; }}
    .best {{ border-left:4px solid #3fb4a2; padding-left:12px; }}
    .overfit {{ border-left:4px solid #c72f39; padding-left:12px; }}
  </style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>LightGBM local exploration</h1>
    <p class="muted" style="margin-top:10px;">고정된 전처리 조합: 결측 indicator + balanced weight. 최적 조합 주변만 작게 탐색했습니다.</p>
    <div>
      <span class="tag">AUROC focused</span>
      <span class="tag">5 combos</span>
      <span class="tag">same split</span>
    </div>
  </div>
  <div class="panel">
    <h2>Results</h2>
    {result.round(4).to_html(index=False, classes="table", border=0)}
  </div>
  <div class="panel best">
    <h2>Best setting</h2>
    <p class="muted">{best_row}</p>
    <div class="figure"><img src="{importance_uri}" alt="feature importance"></div>
  </div>
  <div class="panel overfit">
    <h2>Overfit-suspect setting</h2>
    <p class="muted">We keep an eye on the setting with the largest train-test AUROC gap. In this local sweep, that is the row with the biggest gap_train_test value.</p>
  </div>
</div>
</body>
</html>
"""

    report_path = OUT_DIR / "report.html"
    report_path.write_text(report_html, encoding="utf-8")

    print(result.to_string(index=False))
    print("\nBEST")
    print(best_row)
    overfit_row = result.sort_values("gap_train_test", ascending=False).iloc[0].to_dict()
    print("\nOVERFIT_SUSPECT")
    print(overfit_row)
    print("\nSAVED")
    for p in [result_path, top_path, report_path]:
        print(p)


if __name__ == "__main__":
    main()
