from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
OUT_DIR = PROJECT_DIR / "outputs" / "imbalance_strategy_experiment"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_RANDOM_STATE = 42
SEEDS = list(range(5))


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    binary_cols = [c for c in ["hypertension", "heart_disease"] if c in X_train.columns]
    continuous_cols = [c for c in ["age", "avg_glucose_level", "bmi"] if c in X_train.columns]
    categorical_cols = [c for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"] if c in X_train.columns]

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
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_model(seed: int, scale_pos_weight: float | None = None) -> LGBMClassifier:
    params = dict(
        n_estimators=200,
        learning_rate=0.05,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=1,
        random_state=seed,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    return LGBMClassifier(**params)


def get_metrics(y_true, y_pred, y_prob):
    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def expand_rows(X_train_t, y_train, strategy: str, seed: int):
    y_arr = np.asarray(y_train)
    if strategy == "original":
        return X_train_t, y_arr

    if strategy == "oversampling":
        neg = np.flatnonzero(y_arr == 0)
        pos = np.flatnonzero(y_arr == 1)
        target_n = len(neg)
        pos_upsampled = resample(pos, replace=True, n_samples=target_n, random_state=seed)
        idx = np.concatenate([neg, pos_upsampled])
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        return X_train_t[idx], y_arr[idx]

    if strategy == "undersampling":
        neg = np.flatnonzero(y_arr == 0)
        pos = np.flatnonzero(y_arr == 1)
        neg_down = resample(neg, replace=False, n_samples=len(pos), random_state=seed)
        idx = np.concatenate([neg_down, pos])
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        return X_train_t[idx], y_arr[idx]

    if strategy == "smote":
        smote = SMOTE(random_state=seed, k_neighbors=5)
        return smote.fit_resample(X_train_t, y_arr)

    raise ValueError(f"Unknown strategy: {strategy}")


def summarize_stats(df: pd.DataFrame):
    rows = []
    for metric in ["auroc", "auprc", "f1"]:
        pivot = df.pivot(index="seed", columns="strategy", values=metric)
        base = pivot["original"].to_numpy()
        for strategy in ["oversampling", "undersampling", "smote", "balanced_weight"]:
            vals = pivot[strategy].to_numpy()
            diff = vals - base
            try:
                wilcoxon_p = float(stats.wilcoxon(vals, base, zero_method="wilcox", alternative="two-sided", mode="auto").pvalue)
            except ValueError:
                wilcoxon_p = np.nan
            t_p = float(stats.ttest_rel(vals, base).pvalue)
            rows.append(
                {
                    "metric": metric,
                    "strategy": strategy,
                    "base_mean": float(base.mean()),
                    "strategy_mean": float(vals.mean()),
                    "diff_mean": float(diff.mean()),
                    "diff_std": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                    "paired_t_pvalue": t_p,
                    "wilcoxon_pvalue": wilcoxon_p,
                    "improved_count": int((diff > 0).sum()),
                    "degraded_count": int((diff < 0).sum()),
                    "ties_count": int((diff == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def fig_to_data_uri(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_plots(results: pd.DataFrame):
    palette = {
        "original": "#C72F39",
        "oversampling": "#D8B86B",
        "undersampling": "#3FB4A2",
        "smote": "#7A97C8",
        "balanced_weight": "#D9D1C7",
    }

    summary = results.groupby("strategy")[["auroc", "auprc", "f1"]].agg(["mean", "std"]).reset_index()

    bar_chart_uri = None
    box_chart_uri = None

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=180)
    fig.patch.set_facecolor("#141820")
    for ax, metric in zip(axes, ["auroc", "auprc", "f1"]):
        means = results.groupby("strategy")[metric].mean().reindex(palette.keys())
        stds = results.groupby("strategy")[metric].std().reindex(palette.keys())
        xs = np.arange(len(means))
        colors = [palette[k] for k in means.index]
        ax.bar(xs, means.values, yerr=stds.values, capsize=3, color=colors, edgecolor="#EDE6D9", linewidth=0.5)
        ax.set_title(metric.upper(), color="#F3EFE7", fontsize=13, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([k.replace("_", "\n") for k in means.index], color="#F3EFE7", fontsize=8)
        ax.tick_params(axis="y", colors="#B8B0A2")
        ax.grid(axis="y", color="#303542", alpha=0.8, linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_color("#303542")
        ax.set_ylim(0, max(1.0, float((means + stds).max()) * 1.12))
    fig.suptitle("Imbalance strategy comparison: mean ± std across 5 seeds", color="#F3EFE7", fontsize=15, fontweight="bold")
    fig.tight_layout()
    bar_chart_uri = fig_to_data_uri(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=180)
    fig.patch.set_facecolor("#141820")
    for ax, metric in zip(axes, ["auroc", "auprc", "f1"]):
        data = [results.loc[results["strategy"] == s, metric].values for s in palette.keys()]
        bp = ax.boxplot(data, patch_artist=True, labels=[k.replace("_", "\n") for k in palette.keys()], showmeans=True)
        for patch, color in zip(bp["boxes"], palette.values()):
            patch.set_facecolor(color)
            patch.set_edgecolor("#EDE6D9")
        for element in ["whiskers", "caps", "medians", "means"]:
            for item in bp[element]:
                item.set_color("#EDE6D9")
        ax.set_title(metric.upper(), color="#F3EFE7", fontsize=13, fontweight="bold")
        ax.tick_params(axis="x", colors="#F3EFE7", labelsize=8)
        ax.tick_params(axis="y", colors="#B8B0A2")
        ax.grid(axis="y", color="#303542", alpha=0.8, linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_color("#303542")
    fig.suptitle("Per-seed distribution", color="#F3EFE7", fontsize=15, fontweight="bold")
    fig.tight_layout()
    box_chart_uri = fig_to_data_uri(fig)

    return bar_chart_uri, box_chart_uri, summary


def write_html_report(results: pd.DataFrame, stats_df: pd.DataFrame, split_summary: pd.DataFrame, bar_uri: str, box_uri: str):
    overall = results.groupby("strategy")[["auroc", "auprc", "f1", "train_time_sec"]].agg(["mean", "std"]).round(4)
    overall.columns = [f"{a}_{b}" for a, b in overall.columns]
    overall = overall.reset_index()

    def df_html(df: pd.DataFrame):
        return df.to_html(index=False, classes="table", border=0, escape=False)

    note = (
        "SMOTE is applied after one-hot encoding here, so synthetic samples can contain fractional values in encoded columns. "
        "That is acceptable for a benchmark-style comparison, but it is worth remembering if you later move to a production-grade pipeline."
    )

    html = f"""
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Imbalance Strategy Report</title>
  <style>
    :root {{
      --bg: #111318;
      --panel: #171b22;
      --panel2: #1e232c;
      --text: #f3efe7;
      --muted: #b8b0a2;
      --accent: #c72f39;
      --gold: #d8b86b;
      --teal: #3fb4a2;
      --line: #303542;
    }}
    body {{
      margin: 0;
      background: linear-gradient(180deg, #0d0f13 0%, #111318 100%);
      color: var(--text);
      font-family: "Segoe UI", Arial, sans-serif;
    }}
    .wrap {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 28px 24px 48px;
    }}
    .hero {{
      padding: 24px;
      border: 1px solid var(--line);
      background: radial-gradient(circle at 18% 18%, rgba(199,47,57,0.17), transparent 30%), var(--panel);
      border-radius: 12px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.35);
    }}
    h1,h2,h3,p {{ margin: 0; }}
    h1 {{ font-size: 38px; letter-spacing: 0; }}
    h2 {{ font-size: 22px; margin: 22px 0 12px; }}
    p.lede {{ color: var(--muted); margin-top: 10px; line-height: 1.6; max-width: 950px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }}
    .chip {{
      display: inline-flex; align-items: center; gap: 8px;
      padding: 9px 12px; border-radius: 999px; background: var(--panel2);
      border: 1px solid var(--line); color: var(--text); font-size: 13px;
    }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
    .panel {{
      margin-top: 18px; border: 1px solid var(--line); background: var(--panel);
      border-radius: 12px; padding: 18px;
    }}
    .table {{
      width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px;
    }}
    .table th, .table td {{
      border-bottom: 1px solid var(--line); padding: 10px 9px; text-align: left;
      vertical-align: top;
    }}
    .table th {{ color: var(--gold); font-weight: 700; background: rgba(255,255,255,0.02); }}
    .table td {{ color: var(--text); }}
    .table tr:hover td {{ background: rgba(255,255,255,0.02); }}
    .muted {{ color: var(--muted); }}
    .figure {{
      width: 100%; border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
      background: #141820; margin-top: 10px;
    }}
    .caption {{ color: var(--muted); font-size: 12px; margin-top: 8px; }}
    .note {{
      border-left: 4px solid var(--teal); padding: 12px 14px; background: rgba(63,180,162,0.08);
      color: var(--text); border-radius: 10px; margin-top: 10px; line-height: 1.55;
    }}
    .small {{ font-size: 12px; color: var(--muted); }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>불균형 처리 전략 비교 리포트</h1>
      <p class="lede">
        같은 train/test split을 고정하고, LightGBM 동일 설정으로 다섯 가지 전략을 5개 시드로 반복 실험했습니다.
        AUROC를 주지표로 보고, AUPRC와 F1도 함께 살펴봤습니다.
      </p>
      <div class="chips">
        <div class="chip"><strong>Split</strong> train 4,088 / test 1,022</div>
        <div class="chip"><strong>Positive</strong> train 199 / test 50</div>
        <div class="chip"><strong>Seeds</strong> 5</div>
        <div class="chip"><strong>Strategies</strong> 5</div>
      </div>
    </div>

    <div class="panel">
      <h2>Experimental Design</h2>
      <div class="grid2">
        <div>
          <p class="small"><strong>Strategies</strong></p>
          <ul class="small">
            <li>Original ratio</li>
            <li>Oversampling</li>
            <li>Undersampling</li>
            <li>SMOTE</li>
            <li>Balanced weight via `scale_pos_weight`</li>
          </ul>
        </div>
        <div>
          <p class="small"><strong>Note</strong></p>
          <div class="note">{note}</div>
        </div>
      </div>
    </div>

    <div class="panel">
      <h2>Mean Performance</h2>
      {df_html(overall.round(4))}
      <div class="figure"><img src="{bar_uri}" alt="Mean comparison" style="width:100%;display:block;"></div>
      <div class="caption">Mean ± std across five seeds.</div>
    </div>

    <div class="panel">
      <h2>Per-Seed Distribution</h2>
      <div class="figure"><img src="{box_uri}" alt="Per-seed boxplots" style="width:100%;display:block;"></div>
      <div class="caption">Each strategy was run with five different random seeds on the same split.</div>
    </div>

    <div class="panel">
      <h2>Statistical Tests vs Original</h2>
      {df_html(stats_df.round(6))}
      <p class="caption">Paired t-test and Wilcoxon signed-rank test compare each strategy against the original-ratio baseline.</p>
    </div>

    <div class="panel">
      <h2>Raw Results</h2>
      {df_html(results.round(6))}
    </div>

    <div class="panel">
      <h2>Split Summary</h2>
      {df_html(split_summary)}
    </div>
  </div>
</body>
</html>
"""

    report_path = OUT_DIR / "report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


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

    strategies = ["original", "oversampling", "undersampling", "smote", "balanced_weight"]
    records = []

    for seed in SEEDS:
        for strategy in strategies:
            if strategy == "balanced_weight":
                X_fit = X_train_t
                y_fit = np.asarray(y_train)
            elif strategy == "original":
                X_fit = X_train_t
                y_fit = np.asarray(y_train)
            elif strategy == "oversampling":
                neg = np.flatnonzero(np.asarray(y_train) == 0)
                pos = np.flatnonzero(np.asarray(y_train) == 1)
                pos_up = resample(pos, replace=True, n_samples=len(neg), random_state=seed)
                idx = np.concatenate([neg, pos_up])
                rng = np.random.default_rng(seed)
                rng.shuffle(idx)
                X_fit = X_train_t[idx]
                y_fit = np.asarray(y_train)[idx]
            elif strategy == "undersampling":
                neg = np.flatnonzero(np.asarray(y_train) == 0)
                pos = np.flatnonzero(np.asarray(y_train) == 1)
                neg_down = resample(neg, replace=False, n_samples=len(pos), random_state=seed)
                idx = np.concatenate([neg_down, pos])
                rng = np.random.default_rng(seed)
                rng.shuffle(idx)
                X_fit = X_train_t[idx]
                y_fit = np.asarray(y_train)[idx]
            elif strategy == "smote":
                smote = SMOTE(random_state=seed, k_neighbors=5)
                X_fit, y_fit = smote.fit_resample(X_train_t, np.asarray(y_train))
            else:
                raise ValueError(strategy)

            model = make_model(seed, scale_pos_weight=scale_pos_weight if strategy == "balanced_weight" else None)
            pipeline_start = time.perf_counter()
            model.fit(X_fit, y_fit)
            train_time = time.perf_counter() - pipeline_start

            y_prob = model.predict_proba(X_test_t)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            metrics = get_metrics(y_test, y_pred, y_prob)

            records.append(
                {
                    "seed": seed,
                    "strategy": strategy,
                    "train_time_sec": train_time,
                    "train_rows_after": int(len(y_fit)),
                    "train_pos_after": int(np.asarray(y_fit).sum()),
                    **metrics,
                }
            )

    results = pd.DataFrame(records)
    results_path = OUT_DIR / "seed_results.csv"
    results.to_csv(results_path, index=False)

    stats_df = summarize_stats(results)
    stats_path = OUT_DIR / "summary_stats.csv"
    stats_df.to_csv(stats_path, index=False)

    split_summary = pd.DataFrame(
        [
            {"split": "train", "rows": len(X_train), "positive": int(y_train.sum()), "positive_rate": float(y_train.mean())},
            {"split": "test", "rows": len(X_test), "positive": int(y_test.sum()), "positive_rate": float(y_test.mean())},
            {"split": "train_after_preprocess", "rows": int(X_train_t.shape[0]), "positive": int(y_train.sum()), "positive_rate": float(y_train.mean())},
        ]
    )
    split_path = OUT_DIR / "split_summary.csv"
    split_summary.to_csv(split_path, index=False)

    bar_uri, box_uri, _ = make_plots(results)
    report_path = write_html_report(results, stats_df, split_summary, bar_uri, box_uri)

    print("SAVED")
    for p in [results_path, stats_path, split_path, report_path]:
        print(p)
    print("\nSUMMARY")
    print(stats_df.to_string(index=False))


if __name__ == "__main__":
    main()
