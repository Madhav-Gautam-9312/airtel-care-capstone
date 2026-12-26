"""Part D: Churn Model, Leakage Check, Imbalance Handling, Thresholding, and OOF Scoring."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]
CLEAN_CANDIDATES = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES
LEAK_CANDIDATES = ["retention_offer_declined", "cancellation_reason"]


def _to_binary_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float)
    lowered = s.fillna("").astype(str).str.strip().str.lower()
    mapped = lowered.map(
        {
            "1": 1.0,
            "true": 1.0,
            "yes": 1.0,
            "y": 1.0,
            "0": 0.0,
            "false": 0.0,
            "no": 0.0,
            "n": 0.0,
            "": 0.0,
        }
    )
    return mapped.fillna(0.0).astype(float)


def _encode_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    sub = df[columns].copy()
    for col in ("autopay", "retention_offer_declined", "churned"):
        if col in sub.columns:
            sub[col] = _to_binary_series(sub[col])
    if "cancellation_reason" in sub.columns:
        txt = sub["cancellation_reason"].fillna("").astype(str).str.strip()
        sub["cancellation_reason"] = (txt != "").astype(float)

    cat_cols = [c for c in CATEGORICAL_CANDIDATES if c in sub.columns]
    for col in NUMERIC_CANDIDATES:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")

    encoded = pd.get_dummies(sub, columns=cat_cols, drop_first=True)
    for col in encoded.columns:
        encoded[col] = pd.to_numeric(encoded[col], errors="coerce")
    return encoded.astype(float)


def _build_models() -> dict[str, Any]:
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3, p=2),
        "knn_k5": KNeighborsClassifier(n_neighbors=5, p=2),
        "knn_k7": KNeighborsClassifier(n_neighbors=7, p=2),
        "knn_k9": KNeighborsClassifier(n_neighbors=9, p=2),
        "knn_k11": KNeighborsClassifier(n_neighbors=11, p=2),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED
        ),
    }


def _smote_resample(X_scaled: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        from imblearn.over_sampling import SMOTE  # type: ignore

        return SMOTE(random_state=SEED).fit_resample(X_scaled, y)
    except ImportError:
        rng = np.random.default_rng(SEED)
        y_arr = np.asarray(y)
        classes, counts = np.unique(y_arr, return_counts=True)
        maj_count = int(counts.max())
        X_parts = [X_scaled]
        y_parts = [y_arr]
        for cls, cnt in zip(classes, counts):
            needed = maj_count - int(cnt)
            if needed <= 0:
                continue
            cls_idx = np.where(y_arr == cls)[0]
            X_cls = X_scaled[cls_idx]
            synth = np.empty((needed, X_scaled.shape[1]), dtype=float)
            for i in range(needed):
                base = X_cls[rng.integers(0, len(X_cls))]
                nbr = X_cls[rng.integers(0, len(X_cls))]
                lam = rng.random()
                synth[i] = base + lam * (nbr - base)
            X_parts.append(synth)
            y_parts.append(np.full(needed, cls, dtype=y_arr.dtype))
        return np.vstack(X_parts), np.concatenate(y_parts)


def run_part_d(
    features_csv: str = "outputs/subscriber_features.csv",
    out_dir: str = "outputs",
) -> None:
    out_path = Path(out_dir)
    os.makedirs(out_path, exist_ok=True)

    # Read strictly in file order without sorting or shuffling.
    df = pd.read_csv(features_csv)

    # Fill empty counts before anything else.
    for count_col in ("tickets_90d", "high_priority_tickets"):
        if count_col in df.columns:
            df[count_col] = pd.to_numeric(df[count_col], errors="coerce").fillna(0)

    y = _to_binary_series(df["churned"]).astype(int).to_numpy()
    X_clean = _encode_features(df, CLEAN_CANDIDATES)
    clean_cols = list(X_clean.columns)

    # Task 1: Split and baseline
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y, test_size=0.2, random_state=SEED, stratify=y
    )
    lazy_preds = np.zeros_like(y_test)
    baseline_summary: dict[str, Any] = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_preds)), 4),
        "lazy_recall": int(recall_score(y_test, lazy_preds, zero_division=0)),
    }

    # Task 2: Hunt for leakage (11 rows: 9 numeric candidates + 2 leak columns)
    leak_rows: list[dict[str, Any]] = []
    for col in NUMERIC_CANDIDATES + LEAK_CANDIDATES:
        if col == "cancellation_reason":
            feat_vals = (df[col].fillna("").astype(str).str.strip() != "").astype(float).to_numpy()
        else:
            feat_vals = _to_binary_series(df[col]).to_numpy()
        if np.isnan(feat_vals).any():
            med = float(np.nanmedian(feat_vals)) if np.isfinite(feat_vals).any() else 0.0
            feat_vals = np.where(np.isnan(feat_vals), med, feat_vals)
        raw_auc = float(roc_auc_score(y, feat_vals))
        auc = max(raw_auc, 1.0 - raw_auc)
        leak_rows.append(
            {
                "feature": col,
                "single_feature_auc": round(auc, 4),
                "flagged": bool(auc >= 0.90),
            }
        )
    pd.DataFrame(leak_rows).to_csv(out_path / "leakage_scan.csv", index=False)

    # Clean vs with_leaks logistic regression comparison
    leak_df_part = _encode_features(df, LEAK_CANDIDATES)
    X_with_leaks = pd.concat([X_clean, leak_df_part], axis=1)
    X_leak_train, X_leak_test, y_leak_train, y_leak_test = train_test_split(
        X_with_leaks, y, test_size=0.2, random_state=SEED, stratify=y
    )

    leak_comp_rows: list[dict[str, Any]] = []
    for variant, X_tr, X_te, y_tr, y_te in (
        ("clean", X_train, X_test, y_train, y_test),
        ("with_leaks", X_leak_train, X_leak_test, y_leak_train, y_leak_test),
    ):
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]
        test_auc = float(roc_auc_score(y_te, probs))
        coefs = np.abs(pipe.named_steps["model"].coef_[0])
        largest = float(np.max(coefs))
        others = np.sort(coefs)[:-1] if len(coefs) > 1 else coefs
        median_other = float(np.median(others))
        leak_comp_rows.append(
            {
                "variant": variant,
                "test_auc": round(test_auc, 4),
                "largest_abs_coefficient": round(largest, 4),
                "median_abs_other_coefficients": round(median_other, 4),
            }
        )
    pd.DataFrame(leak_comp_rows).to_csv(out_path / "leakage_model_comparison.csv", index=False)

    # Task 3: Compare 16 model families with 5-fold StratifiedKFold CV on training rows
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model_rows: list[dict[str, Any]] = []

    for name, est in _build_models().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        t0 = time.perf_counter()
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"f1": "f1", "roc_auc": "roc_auc", "accuracy": "accuracy"},
            return_train_score=True,
        )
        elapsed_mean = (time.perf_counter() - t0) / 5.0
        auc_mean = float(np.mean(scores["test_roc_auc"]))
        auc_std = float(np.std(scores["test_roc_auc"], ddof=1))
        model_rows.append(
            {
                "model": name,
                "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
                "cv_f1_std": round(float(np.std(scores["test_f1"], ddof=1)), 4),
                "cv_auc_mean": round(auc_mean, 4),
                "cv_auc_std": round(auc_std, 4),
                "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
                "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
                "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
                "train_accuracy_mean": round(float(np.mean(scores["train_accuracy"])), 4),
                "fit_seconds_mean": round(float(elapsed_mean), 4),
            }
        )
    pd.DataFrame(model_rows).to_csv(out_path / "model_comparison.csv", index=False)

    # Task 4: Imbalance strategies (none, class_weight_balanced, smote)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    imb_rows: list[dict[str, Any]] = []

    lr_none = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_train_scaled, y_train)
    probs_none = lr_none.predict_proba(X_test_scaled)[:, 1]
    preds_none = (probs_none >= 0.5).astype(int)
    imb_rows.append(
        {
            "strategy": "none",
            "accuracy": round(float(accuracy_score(y_test, preds_none)), 4),
            "precision": round(float(precision_score(y_test, preds_none, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds_none, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds_none, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs_none)), 4),
        }
    )

    lr_bal = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=SEED
    ).fit(X_train_scaled, y_train)
    probs_bal = lr_bal.predict_proba(X_test_scaled)[:, 1]
    preds_bal = (probs_bal >= 0.5).astype(int)
    imb_rows.append(
        {
            "strategy": "class_weight_balanced",
            "accuracy": round(float(accuracy_score(y_test, preds_bal)), 4),
            "precision": round(float(precision_score(y_test, preds_bal, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds_bal, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds_bal, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs_bal)), 4),
        }
    )

    X_smote, y_smote = _smote_resample(X_train_scaled, y_train)
    lr_smote = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_smote, y_smote)
    probs_smote = lr_smote.predict_proba(X_test_scaled)[:, 1]
    preds_smote = (probs_smote >= 0.5).astype(int)
    imb_rows.append(
        {
            "strategy": "smote",
            "accuracy": round(float(accuracy_score(y_test, preds_smote)), 4),
            "precision": round(float(precision_score(y_test, preds_smote, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds_smote, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds_smote, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs_smote)), 4),
        }
    )
    pd.DataFrame(imb_rows).to_csv(out_path / "imbalance_comparison.csv", index=False)

    baseline_summary["smote_train_rows"] = int(len(y_smote))
    baseline_summary["smote_train_churners"] = int(np.sum(y_smote == 1))
    (out_path / "split_and_baseline.json").write_text(
        json.dumps(baseline_summary, indent=2), encoding="utf-8"
    )

    # Task 5: Threshold table by economics on plain LR test probabilities
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    thresh_rows: list[dict[str, Any]] = []
    best_net_row: dict[str, Any] | None = None
    best_f1_row: dict[str, Any] | None = None

    for t in thresholds:
        preds = (probs_none >= t).astype(int)
        _, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
        f1_val = float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        net_val = float(tp * 0.35 * 4800.0 - (tp + fp) * 500.0)

        row = {
            "threshold": t,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1_val, 4),
            "net_value_inr": round(net_val, 2),
        }
        thresh_rows.append(row)

        if best_net_row is None or row["net_value_inr"] > best_net_row["net_value_inr"]:
            best_net_row = row
        if best_f1_row is None or row["f1"] > best_f1_row["f1"]:
            best_f1_row = row

    pd.DataFrame(thresh_rows).to_csv(out_path / "threshold_table.csv", index=False)
    assert best_net_row is not None and best_f1_row is not None
    chosen_payload = {
        "threshold": best_net_row["threshold"],
        "net_value_inr": best_net_row["net_value_inr"],
        "f1_optimal_threshold": best_f1_row["threshold"],
        "net_value_at_f1_optimal_inr": best_f1_row["net_value_inr"],
    }
    (out_path / "chosen_threshold.json").write_text(
        json.dumps(chosen_payload, indent=2), encoding="utf-8"
    )

    # Task 6: Coefficients, OOF scores, and summary
    coef_df = pd.DataFrame(
        {"feature": clean_cols, "coefficient": np.round(lr_none.coef_[0], 4)}
    )
    coef_df.to_csv(out_path / "lr_coefficients.csv", index=False)

    lr_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    oof_probs = cross_val_predict(
        clone(lr_pipe), X_clean, y, cv=cv, method="predict_proba"
    )[:, 1]
    oof_auc = float(roc_auc_score(y, oof_probs))

    T = float(chosen_payload["threshold"])
    med_cutoff = T / 2.0
    bands = np.where(
        oof_probs >= T,
        "High",
        np.where(oof_probs >= med_cutoff, "Medium", "Low"),
    )

    scores_df = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_probability": np.round(oof_probs, 4),
            "risk_band": bands,
        }
    )
    scores_df.to_csv(out_path / "churn_scores.csv", index=False)

    rows_per_band: dict[str, int] = {}
    churn_rate_per_band: dict[str, float] = {}
    for band in ("High", "Medium", "Low"):
        mask = bands == band
        rows_per_band[band] = int(np.sum(mask))
        churn_rate_per_band[band] = round(float(np.mean(y[mask])), 4) if np.any(mask) else 0.0

    scores_summary = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": T,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    (out_path / "churn_scores_summary.json").write_text(
        json.dumps(scores_summary, indent=2), encoding="utf-8"
    )

    print("Part D complete. Chosen threshold:", chosen_payload)
    print("OOF summary:", scores_summary)


if __name__ == "__main__":
    run_part_d()
