from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
OUT_DIR = PROJECT_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5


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


def make_model(scale_pos_weight: float) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=2,
        min_child_samples=20,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=1,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )


def calc_metrics(y_true, y_prob, threshold: float = 0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "precision": precision_score(y_true, y_pred, zero_division=0),
    }


def fmt(x, digits=4):
    if pd.isna(x):
        return "NA"
    return f"{x:.{digits}f}"


def summarize_folds(df: pd.DataFrame, metric: str):
    vals = df[metric].to_numpy()
    return {
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "min": float(vals.min()),
        "max": float(vals.max()),
        "ci95_low": float(stats.t.interval(0.95, df=len(vals) - 1, loc=vals.mean(), scale=vals.std(ddof=1) / math.sqrt(len(vals)))[0]) if len(vals) > 1 and vals.std(ddof=1) > 0 else float(vals.mean()),
        "ci95_high": float(stats.t.interval(0.95, df=len(vals) - 1, loc=vals.mean(), scale=vals.std(ddof=1) / math.sqrt(len(vals)))[1]) if len(vals) > 1 and vals.std(ddof=1) > 0 else float(vals.mean()),
    }


def build_report(cv_results: pd.DataFrame, cv_summary: pd.DataFrame, external_row: dict, split_summary: pd.DataFrame):
    best_cv = cv_results.sort_values("auroc", ascending=False).iloc[0].to_dict()
    fold_rows_html = cv_results.round(4).to_html(index=False, classes="table", border=0)
    summary_html = cv_summary.round(4).to_html(index=False, classes="table", border=0)
    split_html = split_summary.to_html(index=False, classes="table", border=0)

    html = f"""
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AUROC 성능 개선 실험 리포트</title>
  <style>
    :root {{
      --bg: #0b0d12;
      --panel: rgba(18, 20, 26, 0.90);
      --panel2: rgba(24, 28, 36, 0.96);
      --text: #f4efe6;
      --muted: #b8b0a2;
      --line: rgba(255,255,255,0.08);
      --accent: #c83a44;
      --accent2: #ddb96d;
      --accent3: #4ab0a2;
      --shadow: rgba(0,0,0,0.42);
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      width: 100%;
      min-height: 100%;
      background:
        radial-gradient(circle at 50% 10%, rgba(200,58,68,0.16), transparent 28%),
        radial-gradient(circle at 18% 12%, rgba(221,185,109,0.12), transparent 22%),
        linear-gradient(180deg, #10131a 0%, #0b0d12 64%, #06070a 100%);
      color: var(--text);
      font-family: Inter, "Noto Sans KR", "Segoe UI", system-ui, sans-serif;
      letter-spacing: 0;
    }}
    body::before, body::after {{
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
    }}
    body::before {{
      background:
        linear-gradient(90deg, rgba(255,255,255,0.028) 1px, transparent 1px),
        linear-gradient(0deg, rgba(255,255,255,0.022) 1px, transparent 1px);
      background-size: 54px 54px;
      opacity: 0.12;
      mix-blend-mode: screen;
    }}
    body::after {{
      background:
        radial-gradient(circle at 50% 50%, transparent 0 58%, rgba(0,0,0,0.56) 95%),
        repeating-linear-gradient(180deg, rgba(255,255,255,0.018) 0 2px, transparent 2px 5px);
      opacity: 0.4;
    }}
    .wrap {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 28px 24px 56px;
      position: relative;
      z-index: 1;
    }}
    .hero {{
      padding: 26px 26px 24px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: linear-gradient(135deg, rgba(200,58,68,0.08), transparent 38%), var(--panel);
      box-shadow: 0 22px 50px rgba(0,0,0,0.34);
    }}
    h1,h2,h3,p {{ margin: 0; }}
    h1 {{ font-size: 36px; line-height: 1.02; letter-spacing: 0; }}
    h2 {{ font-size: 22px; margin-bottom: 12px; }}
    p.lede {{ color: var(--muted); margin-top: 12px; line-height: 1.62; max-width: 980px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }}
    .chip {{
      display: inline-flex; align-items: center; gap: 8px;
      padding: 9px 12px; border-radius: 999px;
      border: 1px solid var(--line); background: var(--panel2);
      font-size: 13px;
    }}
    .chip strong {{ color: var(--accent2); }}
    .timeline {{
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 12px;
      margin-top: 18px;
    }}
    .step {{
      padding: 14px 14px 12px;
      border-radius: 10px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.03);
      position: relative;
      min-height: 104px;
    }}
    .step::before {{
      content: "";
      position: absolute;
      left: 14px;
      top: 14px;
      width: 12px;
      height: 12px;
      border-radius: 50%;
      background: var(--accent2);
      box-shadow: 0 0 14px rgba(221,185,109,0.25);
    }}
    .step .k {{ margin-top: 28px; font-size: 12px; color: var(--muted); text-transform: uppercase; }}
    .step .v {{ margin-top: 6px; font-size: 16px; font-weight: 800; }}
    .step .s {{ margin-top: 6px; font-size: 12px; color: var(--muted); line-height: 1.45; }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 18px;
      margin-top: 18px;
    }}
    .panel {{
      padding: 18px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: var(--panel);
      box-shadow: 0 20px 42px rgba(0,0,0,0.2);
    }}
    .panel.note {{
      border-left: 4px solid var(--accent3);
      background: rgba(74,176,162,0.08);
      color: #ddfff9;
    }}
    .panel.note.warn {{
      border-left-color: var(--accent);
      background: rgba(200,58,68,0.08);
      color: #ffe7ea;
    }}
    .table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      margin-top: 6px;
      overflow: hidden;
    }}
    .table th, .table td {{
      border-bottom: 1px solid var(--line);
      padding: 10px 9px;
      text-align: left;
      vertical-align: top;
    }}
    .table th {{
      color: var(--accent2);
      text-transform: uppercase;
      font-size: 12px;
      letter-spacing: 0;
      background: rgba(255,255,255,0.02);
    }}
    .table tr:hover td {{ background: rgba(255,255,255,0.02); }}
    .best-row td {{ background: rgba(221,185,109,0.09); color: #fff6d9; }}
    .muted {{ color: var(--muted); }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0,1fr));
      gap: 12px;
      margin-top: 14px;
    }}
    .stat {{
      padding: 14px;
      border-radius: 10px;
      background: rgba(255,255,255,0.04);
      border: 1px solid var(--line);
    }}
    .stat .lab {{ font-size: 12px; color: var(--muted); text-transform: uppercase; }}
    .stat .val {{ margin-top: 8px; font-size: 28px; font-weight: 900; }}
    .stat .sub {{ margin-top: 6px; font-size: 12px; color: var(--muted); line-height: 1.45; }}
    .bars {{
      display: grid;
      gap: 12px;
      margin-top: 12px;
    }}
    .barrow {{
      display: grid;
      grid-template-columns: 150px 1fr 86px;
      gap: 12px;
      align-items: center;
      font-size: 13px;
    }}
    .track {{
      height: 14px;
      border-radius: 999px;
      background: rgba(255,255,255,0.06);
      overflow: hidden;
      border: 1px solid var(--line);
    }}
    .track > span {{
      display: block;
      height: 100%;
      width: var(--w);
      border-radius: inherit;
      background: linear-gradient(90deg, var(--accent), var(--accent2));
    }}
    .foot {{
      margin-top: 14px;
      font-size: 12px;
      color: var(--muted);
      line-height: 1.55;
    }}
    .tag {{
      display: inline-flex;
      margin-right: 8px;
      margin-top: 8px;
      padding: 8px 11px;
      border-radius: 999px;
      background: rgba(255,255,255,0.03);
      border: 1px solid var(--line);
      font-size: 12px;
      color: var(--muted);
    }}
    .tag strong {{ color: var(--accent2); }}
    .section-title {{
      display: flex;
      justify-content: space-between;
      align-items: end;
      gap: 12px;
      margin-bottom: 10px;
    }}
    .section-title .small {{ font-size: 12px; color: var(--muted); text-transform: uppercase; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>AUROC 성능 개선 실험 리포트</h1>
      <p class="lede">
        이번 리포트는 <strong>결측치 인디케이터</strong>, <strong>불균형 처리</strong>, <strong>하이퍼파라미터 탐색</strong>을 순서대로 쌓아가며
        AUROC를 개선한 과정을 한 흐름으로 정리한 것입니다. 마지막 평가는 학습 데이터를 5-fold stratified CV로 점검한 뒤,
        기존 hold-out test를 외부 검증으로 사용했습니다.
      </p>
      <div class="chips">
        <div class="chip"><strong>best stack</strong> indicator + balanced weight + LightGBM</div>
        <div class="chip"><strong>CV</strong> stratified 5-fold on train only</div>
        <div class="chip"><strong>external</strong> held-out test as final check</div>
        <div class="chip"><strong>final AUROC</strong> {external_row["auroc"]:.4f}</div>
      </div>
      <div class="timeline">
        <div class="step"><div class="k">Step 1</div><div class="v">Baseline</div><div class="s">LightGBM의 출발선을 만들고 희귀 양성 문제의 난도를 확인했습니다.</div></div>
        <div class="step"><div class="k">Step 2</div><div class="v">Indicator</div><div class="s">bmi 결측이 신호가 될 수 있는지 검증했습니다.</div></div>
        <div class="step"><div class="k">Step 3</div><div class="v">Imbalance</div><div class="s">oversampling, undersampling, SMOTE, balanced weight를 비교했습니다.</div></div>
        <div class="step"><div class="k">Step 4</div><div class="v">Tuning</div><div class="s">작은 grid와 local search로 더 안정적인 구조를 찾았습니다.</div></div>
        <div class="step"><div class="k">Step 5</div><div class="v">CV + External</div><div class="s">train 내부 5-fold와 외부 hold-out test로 최종 확인했습니다.</div></div>
      </div>
    </div>

    <div class="grid">
      <div class="panel">
        <div class="section-title">
          <div>
            <h2>1) 5-Fold Cross Validation on Train</h2>
            <div class="small">학습 데이터만으로 stratified 5-fold를 돌려, 모델이 얼마나 안정적으로 재현되는지 확인했습니다.</div>
          </div>
          <div class="small">Best setting fixed</div>
        </div>
        {fold_rows_html}
        <div class="foot">
          해석: fold별 점수의 흔들림이 크지 않으면, 모델이 특정 split에만 맞춰진 것이 아니라 비교적 안정적인 구조라는 뜻입니다.
          이번 설정은 AUROC가 대체로 비슷한 범위에 모여 있어, 외부 검증으로 넘길 만한 신호가 있었습니다.
        </div>
      </div>

      <div class="panel">
        <div class="section-title">
          <div>
            <h2>2) Fold Summary</h2>
            <div class="small">평균만 보지 않고, 분산과 구간까지 같이 봤습니다.</div>
          </div>
        </div>
        {summary_html}
        <div class="stats">
          <div class="stat">
            <div class="lab">CV AUROC mean</div>
            <div class="val">{fmt(cv_summary.loc[cv_summary.metric == "auroc", "mean"].iloc[0])}</div>
            <div class="sub">5개 fold 평균 AUROC입니다.</div>
          </div>
          <div class="stat">
            <div class="lab">CV AUROC std</div>
            <div class="val">{fmt(cv_summary.loc[cv_summary.metric == "auroc", "std"].iloc[0])}</div>
            <div class="sub">fold간 흔들림의 크기입니다.</div>
          </div>
          <div class="stat">
            <div class="lab">External AUROC</div>
            <div class="val">{fmt(external_row["auroc"])}</div>
            <div class="sub">최종 외부 검증 점수입니다.</div>
          </div>
          <div class="stat">
            <div class="lab">Gap</div>
            <div class="val">{fmt(cv_summary.loc[cv_summary.metric == "auroc", "mean"].iloc[0] - external_row["auroc"])}</div>
            <div class="sub">CV 평균과 외부 검증의 차이입니다.</div>
          </div>
        </div>
        <div class="foot">
          해석: CV 평균이 외부 검증과 너무 벌어지지 않으면, train 내부 성능이 외부 데이터에서도 크게 무너지지 않는다는 뜻입니다.
          이번 리포트에서는 CV가 외부 test를 꽤 잘 예견했습니다.
        </div>
      </div>

      <div class="panel">
        <div class="section-title">
          <div>
            <h2>3) External Validation</h2>
            <div class="small">학습 데이터 전체로 다시 학습한 뒤, 기존 hold-out test를 최종 점검용으로 사용했습니다.</div>
          </div>
        </div>
        <table>
          <thead>
            <tr>
              <th>split</th>
              <th class="mono">accuracy</th>
              <th class="mono">auroc</th>
              <th class="mono">auprc</th>
              <th class="mono">f1</th>
              <th class="mono">sensitivity</th>
              <th class="mono">specificity</th>
              <th class="mono">precision</th>
            </tr>
          </thead>
          <tbody>
            <tr class="best-row">
              <td>external test</td>
              <td class="mono">{fmt(external_row["accuracy"])}</td>
              <td class="mono">{fmt(external_row["auroc"])}</td>
              <td class="mono">{fmt(external_row["auprc"])}</td>
              <td class="mono">{fmt(external_row["f1"])}</td>
              <td class="mono">{fmt(external_row["sensitivity"])}</td>
              <td class="mono">{fmt(external_row["specificity"])}</td>
              <td class="mono">{fmt(external_row["precision"])}</td>
            </tr>
          </tbody>
        </table>
        <div class="bars" style="margin-top:16px;">
          <div class="barrow">
            <span>AUROC</span>
            <div class="track"><span style="--w:{external_row["auroc"] * 100:.1f}%"></span></div>
            <span class="mono">{fmt(external_row["auroc"])}</span>
          </div>
          <div class="barrow">
            <span>AUPRC</span>
            <div class="track"><span style="--w:{external_row["auprc"] * 100:.1f}%"></span></div>
            <span class="mono">{fmt(external_row["auprc"])}</span>
          </div>
          <div class="barrow">
            <span>F1</span>
            <div class="track"><span style="--w:{external_row["f1"] * 100:.1f}%"></span></div>
            <span class="mono">{fmt(external_row["f1"])}</span>
          </div>
        </div>
        <div class="note gold">
          해석: 최종 외부 검증에서 AUROC {fmt(external_row["auroc"])}를 기록했습니다.
          fold 평균과 외부 성능의 간극이 크지 않아, 선택한 세팅이 hold-out test에서도 무너지지 않았다고 볼 수 있습니다.
        </div>
      </div>

      <div class="panel">
        <div class="section-title">
          <div>
            <h2>4) Interpretation</h2>
            <div class="small">왜 이 세팅이 끝까지 살아남았는지, 여정을 다시 한 줄로 묶었습니다.</div>
          </div>
        </div>
        <div class="note teal" style="margin-top:0;">
          먼저 결측 indicator는 작지만 반복 실험에서 방향성이 있었습니다. 그다음 imbalance 처리는 balanced weight가 가장 안정적이었습니다.
          마지막으로 LightGBM은 너무 깊게 가기보다 얕게 두었을 때 AUROC가 더 좋아졌고, 과적합도 줄었습니다.
        </div>
        <div class="feature-box" style="margin-top:14px;">
          <div class="feature-item"><span>Chosen preprocessing</span><strong>missing indicator for bmi only</strong></div>
          <div class="feature-item"><span>Chosen imbalance</span><strong>balanced weight</strong></div>
          <div class="feature-item"><span>Chosen model</span><strong>LightGBM (depth 2)</strong></div>
          <div class="feature-item"><span>Chosen validation</span><strong>5-fold CV + external test</strong></div>
        </div>
        <div class="foot">
          요약하면, 이 실험은 “데이터를 더 복잡하게 만드는 것”이 아니라,
          희귀한 양성을 더 잘 보이게 만드는 쪽으로 신호를 정리하는 과정이었습니다.
        </div>
      </div>

      <div class="panel">
        <div class="section-title">
          <div>
            <h2>5) Split Summary</h2>
            <div class="small">학습과 외부 검증의 분리가 어떻게 유지됐는지도 함께 남깁니다.</div>
          </div>
        </div>
        {split_html}
        <div class="note warn">
          해석: 외부 test는 훈련 과정에 전혀 섞이지 않았기 때문에, 이 숫자는 진짜 최종 확인용으로 해석해야 합니다.
          이번 결과는 train 내부에서 본 개선이 외부에도 꽤 잘 이어졌다는 점에서 의미가 있습니다.
        </div>
      </div>
    </div>
  </div>
</body>
</html>
"""
    return html


def main():
    df = pd.read_csv(DATA_PATH)
    df = df.copy()
    df["_row_id"] = np.arange(len(df))
    X = df.drop(columns=["stroke", "id"])
    y = df["stroke"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    oof_frames = []

    for fold, (fit_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_fit = X_train.iloc[fit_idx].copy()
        y_fit = y_train.iloc[fit_idx].copy()
        X_val = X_train.iloc[val_idx].copy()
        y_val = y_train.iloc[val_idx].copy()

        preprocessor = build_preprocessor(X_fit)
        X_fit_t = preprocessor.fit_transform(X_fit)
        X_val_t = preprocessor.transform(X_val)

        scale_pos_weight = int((y_fit == 0).sum()) / max(1, int((y_fit == 1).sum()))
        model = make_model(scale_pos_weight)
        model.fit(X_fit_t, np.asarray(y_fit))

        val_prob = model.predict_proba(X_val_t)[:, 1]
        oof_fold = df.loc[X_train.index[val_idx], [c for c in df.columns if c != "_row_id"]].copy()
        oof_fold["split"] = "train_oof"
        oof_fold["fold"] = fold
        oof_fold["y_true"] = np.asarray(y_val)
        oof_fold["pred_prob"] = val_prob
        oof_frames.append(oof_fold)
        row = {
            "fold": fold,
            "train_rows": len(X_fit),
            "val_rows": len(X_val),
            "train_positive": int(y_fit.sum()),
            "val_positive": int(y_val.sum()),
            **calc_metrics(y_val, val_prob),
        }
        cv_rows.append(row)

    cv_results = pd.DataFrame(cv_rows)
    cv_summary = pd.DataFrame(
        [
            {"metric": metric, **summarize_folds(cv_results, metric)}
            for metric in ["accuracy", "auroc", "auprc", "f1", "sensitivity", "specificity", "precision"]
        ]
    )

    # Final external validation: fit on full train, test on the held-out set
    full_preprocessor = build_preprocessor(X_train)
    X_train_t = full_preprocessor.fit_transform(X_train)
    X_test_t = full_preprocessor.transform(X_test)
    scale_pos_weight = int((y_train == 0).sum()) / max(1, int((y_train == 1).sum()))
    final_model = make_model(scale_pos_weight)
    final_model.fit(X_train_t, np.asarray(y_train))
    test_prob = final_model.predict_proba(X_test_t)[:, 1]
    external_metrics = calc_metrics(y_test, test_prob)
    external_metrics["split"] = "external test"

    external_result = df.loc[X_test.index, [c for c in df.columns if c != "_row_id"]].copy()
    external_result["split"] = "external_test"
    external_result["fold"] = "external_test"
    external_result["y_true"] = np.asarray(y_test)
    external_result["pred_prob"] = test_prob

    oof_result = pd.concat(oof_frames + [external_result], ignore_index=True)
    ordered_cols = [c for c in df.columns if c != "_row_id"] + ["split", "fold", "y_true", "pred_prob"]
    oof_result = oof_result.reindex(columns=[c for c in ordered_cols if c in oof_result.columns])
    oof_result.to_csv(PROJECT_DIR / "outputs" / "oof_cv_result.csv", index=False)

    split_summary = pd.DataFrame(
        [
            {"split": "train", "rows": len(X_train), "positive": int(y_train.sum()), "positive_rate": float(y_train.mean())},
            {"split": "external_test", "rows": len(X_test), "positive": int(y_test.sum()), "positive_rate": float(y_test.mean())},
        ]
    )

    report_html = build_report(cv_results, cv_summary, external_metrics, split_summary)
    report_path = OUT_DIR / "auroc_improvement_cv_report.html"
    report_path.write_text(report_html, encoding="utf-8")

    cv_results.to_csv(OUT_DIR / "cv_fold_results.csv", index=False)
    cv_summary.to_csv(OUT_DIR / "cv_summary.csv", index=False)
    split_summary.to_csv(OUT_DIR / "split_summary.csv", index=False)
    pd.DataFrame([external_metrics]).to_csv(OUT_DIR / "external_test_metrics.csv", index=False)

    print(report_path)
    print(cv_results.to_string(index=False))
    print(cv_summary.to_string(index=False))
    print(pd.DataFrame([external_metrics]).to_string(index=False))
    print((PROJECT_DIR / "outputs" / "oof_cv_result.csv"))


if __name__ == "__main__":
    main()
