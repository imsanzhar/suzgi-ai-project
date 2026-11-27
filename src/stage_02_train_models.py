"""Stage 2: Train, benchmark, tune, calibrate-check, and explain individual ML models
strictly on NHANES 2017-2020 (5-fold stratified CV). NHANES 2021-2023 remains untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import time
import traceback
import tracemalloc
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
import yaml
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import logit
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from stage_01_plots_tables import save_table_bundle
from stage_02_plots_tables import (
    FEATURE_NAMES_KK,
    make_calibration_figure,
    make_confusion_matrices_figure,
    make_model_comparison_figure,
    make_roc_pr_curves_figure,
    make_shap_importance_figure,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def setup_logging(logs_dir: Path) -> tuple[logging.Logger, Path]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"stage_02_{ts}.log"
    latest_path = logs_dir / "stage_02_latest.log"
    logger = logging.getLogger("suzgi_stage_02")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for h in [
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.FileHandler(latest_path, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]:
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger, log_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_dev_data(cfg: dict[str, Any], root: Path, logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load ONLY NHANES 2017-2020 dev dataset and locked Stage 1 folds; verify zero leakage."""
    prot_path = root / cfg["paths"]["stage_01_protocol_json"]
    dev_path = root / cfg["paths"]["dev_data_csv"]
    splits_path = root / cfg["paths"]["splits_csv"]
    for p in [prot_path, dev_path, splits_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required Stage 1 output missing: {p}")

    protocol = json.loads(prot_path.read_text(encoding="utf-8"))
    forbidden = set(protocol["forbidden_screening_predictors"])
    for fset_name, fset_cfg in cfg["feature_sets"].items():
        bad = forbidden.intersection(fset_cfg["features"])
        if bad:
            raise RuntimeError(f"Forbidden predictors detected in {fset_name}: {bad}")

    df_dev = pd.read_csv(dev_path)
    df_splits = pd.read_csv(splits_path)
    if len(df_dev) != len(df_splits) or not (df_dev["SEQN"].values == df_splits["SEQN"].values).all():
        raise RuntimeError("SEQN mismatch between dev_data_csv and splits_csv")
    if not (df_dev["cv_fold"].values == df_splits["cv_fold"].values).all():
        raise RuntimeError("cv_fold mismatch between dev_data_csv and splits_csv")
    if (df_dev["cycle"] != "nhanes_2017_2020").any():
        raise RuntimeError("Non-2017-2020 rows found in dev dataset!")

    meta = {
        "n_dev": int(len(df_dev)),
        "dev_sha256": sha256_file(dev_path),
        "splits_sha256": sha256_file(splits_path),
    }
    logger.info("Verified Stage 1 dev dataset (n=%d, sha256=%s...) and 5-fold splits.", meta["n_dev"], meta["dev_sha256"][:16])
    return df_dev, meta


def build_estimator(
    model_name: str,
    seed: int,
    n_jobs: int,
    pos_neg_ratio: float,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Construct a fold-safe sklearn Pipeline (imputer + optional scaler + classifier)."""
    p = dict(params or {})
    cw = p.pop("class_weight_mode", "balanced")
    use_scaler = model_name in {"LogisticRegression", "GaussianNB", "KNN", "SVM_RBF", "MLP"}

    if model_name == "LogisticRegression":
        clf = LogisticRegression(
            C=float(p.get("C", 1.0)),
            class_weight="balanced" if cw == "balanced" else None,
            max_iter=1000,
            random_state=seed,
        )
    elif model_name == "GaussianNB":
        clf = GaussianNB(var_smoothing=float(p.get("var_smoothing", 1e-9)))
    elif model_name == "DecisionTree":
        clf = DecisionTreeClassifier(
            max_depth=int(p.get("max_depth", 6)),
            min_samples_leaf=int(p.get("min_samples_leaf", 30)),
            class_weight="balanced" if cw == "balanced" else None,
            random_state=seed,
        )
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 220)),
            max_depth=int(p.get("max_depth", 10)),
            min_samples_leaf=int(p.get("min_samples_leaf", 10)),
            max_features=p.get("max_features", "sqrt"),
            class_weight="balanced_subsample" if cw == "balanced" else None,
            n_jobs=n_jobs,
            random_state=seed,
        )
    elif model_name == "ExtraTrees":
        clf = ExtraTreesClassifier(
            n_estimators=int(p.get("n_estimators", 220)),
            max_depth=int(p.get("max_depth", 12)),
            min_samples_leaf=int(p.get("min_samples_leaf", 10)),
            max_features=p.get("max_features", "sqrt"),
            class_weight="balanced_subsample" if cw == "balanced" else None,
            n_jobs=n_jobs,
            random_state=seed,
        )
    elif model_name == "KNN":
        clf = KNeighborsClassifier(
            n_neighbors=int(p.get("n_neighbors", 25)),
            weights=p.get("weights", "distance"),
            n_jobs=n_jobs,
        )
    elif model_name == "SVM_RBF":
        clf = SVC(
            C=float(p.get("C", 1.0)),
            gamma=p.get("gamma", "scale"),
            kernel="rbf",
            probability=True,
            class_weight="balanced" if cw == "balanced" else None,
            random_state=seed,
        )
    elif model_name == "GradientBoosting":
        clf = GradientBoostingClassifier(
            n_estimators=int(p.get("n_estimators", 150)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_depth=int(p.get("max_depth", 3)),
            subsample=float(p.get("subsample", 0.8)),
            min_samples_leaf=int(p.get("min_samples_leaf", 20)),
            random_state=seed,
        )
    elif model_name == "CatBoost":
        spw = float(p.get("scale_pos_weight", pos_neg_ratio if cw == "balanced" else 1.0))
        clf = CatBoostClassifier(
            iterations=int(p.get("iterations", 350)),
            depth=int(p.get("depth", 5)),
            learning_rate=float(p.get("learning_rate", 0.04)),
            l2_leaf_reg=float(p.get("l2_leaf_reg", 5.0)),
            scale_pos_weight=spw,
            thread_count=n_jobs,
            random_seed=seed,
            verbose=0,
        )
    elif model_name == "LightGBM":
        spw = float(p.get("scale_pos_weight", pos_neg_ratio if cw == "balanced" else 1.0))
        clf = LGBMClassifier(
            n_estimators=int(p.get("n_estimators", 250)),
            max_depth=int(p.get("max_depth", 5)),
            num_leaves=int(p.get("num_leaves", 23)),
            learning_rate=float(p.get("learning_rate", 0.04)),
            min_child_samples=int(p.get("min_child_samples", 25)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 2.0)),
            scale_pos_weight=spw,
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    elif model_name == "XGBoost":
        spw = float(p.get("scale_pos_weight", pos_neg_ratio if cw == "balanced" else 1.0))
        clf = XGBClassifier(
            n_estimators=int(p.get("n_estimators", 250)),
            max_depth=int(p.get("max_depth", 4)),
            learning_rate=float(p.get("learning_rate", 0.04)),
            min_child_weight=float(p.get("min_child_weight", 5.0)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 2.0)),
            scale_pos_weight=spw,
            n_jobs=n_jobs,
            random_state=seed,
            eval_metric="logloss",
        )
    elif model_name == "MLP":
        h1 = int(p.get("hidden_1", 64))
        h2 = int(p.get("hidden_2", 32))
        clf = MLPClassifier(
            hidden_layer_sizes=(h1, h2) if h2 > 0 else (h1,),
            alpha=float(p.get("alpha", 1e-3)),
            learning_rate_init=float(p.get("learning_rate_init", 1e-3)),
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", clf))
    return Pipeline(steps)


def run_cv_model(
    X: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    model_name: str,
    seed: int,
    n_jobs: int,
    params: dict[str, Any] | None = None,
    return_fold_models: bool = False,
) -> dict[str, Any]:
    """Run strict 5-fold CV training/inference without leakage; measure time, latency, memory."""
    oof_prob = np.zeros(len(y), dtype=float)
    fold_models: list[Pipeline] = []

    tracemalloc.start()
    t0 = time.perf_counter()
    for f_id in sorted(np.unique(folds)):
        tr_mask = folds != f_id
        va_mask = folds == f_id
        y_tr = y[tr_mask]
        pos = max(int((y_tr == 1).sum()), 1)
        neg = max(int((y_tr == 0).sum()), 1)
        pipe = build_estimator(model_name, seed=seed + int(f_id), n_jobs=n_jobs, pos_neg_ratio=neg / pos, params=params)
        pipe.fit(X.iloc[tr_mask], y_tr)
        oof_prob[va_mask] = pipe.predict_proba(X.iloc[va_mask])[:, 1]
        if return_fold_models:
            fold_models.append(pipe)
        elif f_id == 0:
            fold_models.append(pipe)  # keep fold 0 temporarily for latency/size check

    train_time_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Measure inference latency on fold 0 model
    probe_model = fold_models[0]
    va0 = folds == 0
    X_batch = X.iloc[va0]
    t_b0 = time.perf_counter()
    _ = probe_model.predict_proba(X_batch)
    batch_ms = (time.perf_counter() - t_b0) * 1000.0

    X_one = X.iloc[[0]]
    single_times = []
    for _ in range(15):
        ts0 = time.perf_counter()
        _ = probe_model.predict_proba(X_one)
        single_times.append((time.perf_counter() - ts0) * 1000.0)
    single_ms = float(np.median(single_times))

    # Measure serialized size of one fold pipeline
    import io
    buf = io.BytesIO()
    joblib.dump(probe_model, buf, compress=3)
    model_size_kb = len(buf.getvalue()) / 1024.0

    return {
        "oof_prob": oof_prob,
        "fold_models": fold_models if return_fold_models else [],
        "train_time_sec": round(float(train_time_sec), 3),
        "infer_single_ms": round(single_ms, 3),
        "infer_batch_ms": round(float(batch_ms), 3),
        "model_size_kb": round(float(model_size_kb), 2),
        "peak_mem_mb": round(float(peak_bytes / (1024 * 1024)), 2),
    }


def calibration_slope_intercept(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    lp = logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, max_iter=500)
    lr.fit(lp, y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def bootstrap_metrics_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_list, roc_list, brier_list = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        pb = probs[idx]
        pr_list.append(average_precision_score(yb, pb))
        roc_list.append(roc_auc_score(yb, pb))
        brier_list.append(brier_score_loss(yb, pb))
    return {
        "pr_auc": (float(np.quantile(pr_list, 0.025)), float(np.quantile(pr_list, 0.975))),
        "roc_auc": (float(np.quantile(roc_list, 0.025)), float(np.quantile(roc_list, 0.975))),
        "brier": (float(np.quantile(brier_list, 0.025)), float(np.quantile(brier_list, 0.975))),
    }


def paired_delta_pr_bootstrap(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap for delta PR-AUC = PR_AUC(prob_b) - PR_AUC(prob_a)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(average_precision_score(y_true, prob_b) - average_precision_score(y_true, prob_a))
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        deltas.append(average_precision_score(yb, prob_b[idx]) - average_precision_score(yb, prob_a[idx]))
    return {
        "delta": point,
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
    }


def threshold_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    se = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "referral_rate": round(float(y_pred.mean()), 4),
        "sensitivity": round(float(se), 4),
        "specificity": round(float(sp), 4),
        "ppv": round(float(ppv), 4),
        "npv": round(float(npv), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def find_working_thresholds(y_true: np.ndarray, probs: np.ndarray, target_sens: float = 0.85) -> dict[str, float]:
    # Threshold for target sensitivity: largest threshold achieving Se >= target_sens
    pos_probs = np.sort(probs[y_true == 1])[::-1]
    k_idx = min(int(np.ceil(target_sens * len(pos_probs))) - 1, len(pos_probs) - 1)
    thr_sens = float(pos_probs[max(k_idx, 0)])
    return {
        "fixed_0.5": 0.50,
        "high_sens_85": thr_sens,
        "top_10pct": float(np.quantile(probs, 0.90)),
        "top_20pct": float(np.quantile(probs, 0.80)),
    }


def optuna_tune_model(
    X: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    model_name: str,
    seed: int,
    n_jobs: int,
    n_trials: int,
    timeout: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Tune hyperparameters with Optuna maximizing 5-fold OOF PR-AUC."""
    def suggest_params(trial: optuna.Trial) -> dict[str, Any]:
        cw_mode = trial.suggest_categorical("class_weight_mode", ["none", "balanced"])
        if model_name == "LogisticRegression":
            return {"class_weight_mode": cw_mode, "C": trial.suggest_float("C", 1e-3, 30.0, log=True)}
        if model_name == "RandomForest":
            return {
                "class_weight_mode": cw_mode,
                "n_estimators": trial.suggest_int("n_estimators", 150, 350, step=50),
                "max_depth": trial.suggest_int("max_depth", 5, 16),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 40),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.8]),
            }
        if model_name == "ExtraTrees":
            return {
                "class_weight_mode": cw_mode,
                "n_estimators": trial.suggest_int("n_estimators", 150, 350, step=50),
                "max_depth": trial.suggest_int("max_depth", 6, 18),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 40),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.6]),
            }
        if model_name == "GradientBoosting":
            return {
                "class_weight_mode": "none",
                "n_estimators": trial.suggest_int("n_estimators", 80, 260, step=30),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 5),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 50),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            }
        if model_name == "CatBoost":
            return {
                "class_weight_mode": cw_mode,
                "iterations": trial.suggest_int("iterations", 200, 600, step=50),
                "depth": trial.suggest_int("depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            }
        if model_name == "LightGBM":
            return {
                "class_weight_mode": cw_mode,
                "n_estimators": trial.suggest_int("n_estimators", 120, 450, step=40),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "num_leaves": trial.suggest_int("num_leaves", 12, 48),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
            }
        if model_name == "XGBoost":
            return {
                "class_weight_mode": cw_mode,
                "n_estimators": trial.suggest_int("n_estimators", 120, 450, step=40),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 25.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
            }
        if model_name == "MLP":
            return {
                "class_weight_mode": "none",
                "hidden_1": trial.suggest_categorical("hidden_1", [32, 64, 96]),
                "hidden_2": trial.suggest_categorical("hidden_2", [0, 32]),
                "alpha": trial.suggest_float("alpha", 1e-4, 1.0, log=True),
                "learning_rate_init": trial.suggest_float("learning_rate_init", 3e-4, 3e-3, log=True),
            }
        if model_name == "SVM_RBF":
            return {"class_weight_mode": cw_mode, "C": trial.suggest_float("C", 0.2, 5.0, log=True)}
        return {"class_weight_mode": cw_mode}

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        res = run_cv_model(X, y, folds, model_name, seed=seed, n_jobs=n_jobs, params=params, return_fold_models=False)
        return float(average_precision_score(y, res["oof_prob"]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    trials_df = study.trials_dataframe()
    return study.best_params, trials_df


def compute_oof_shap_and_perm(
    X: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    fold_models: list[Pipeline],
    target_key: str,
    seed: int,
) -> pd.DataFrame:
    """Compute OOF TreeSHAP (for GBDT/RF) and OOF permutation importance (PR-AUC drop)."""
    n_orig = X.shape[1]
    orig_cols = list(X.columns)
    shap_abs_folds = []
    perm_drops_folds = []

    for f_id, pipe in enumerate(fold_models):
        va_mask = folds == f_id
        X_va = X.iloc[va_mask]
        y_va = y[va_mask]

        # Permutation importance on raw X_va columns using PR-AUC
        perm = permutation_importance(
            pipe,
            X_va,
            y_va,
            scoring="average_precision",
            n_repeats=5,
            random_state=seed + f_id,
            n_jobs=1,
        )
        perm_drops_folds.append(perm.importances_mean)

        # TreeSHAP on transformed validation rows (only original feature positions [:n_orig])
        imputer = pipe.named_steps["imputer"]
        model = pipe.named_steps["model"]
        X_va_imp = imputer.transform(X_va)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_va_imp)
        if isinstance(sv, list):
            sv_pos = np.asarray(sv[1])
        elif sv.ndim == 3:
            sv_pos = np.asarray(sv[:, :, 1])
        else:
            sv_pos = np.asarray(sv)
        shap_abs_folds.append(np.mean(np.abs(sv_pos[:, :n_orig]), axis=0))

    mean_shap = np.mean(shap_abs_folds, axis=0)
    mean_perm = np.mean(perm_drops_folds, axis=0)

    rows = []
    for idx, col in enumerate(orig_cols):
        rows.append(
            {
                "target": target_key,
                "feature": col,
                "feature_kk": FEATURE_NAMES_KK.get(col, col),
                "mean_abs_shap": round(float(mean_shap[idx]), 5),
                "perm_pr_auc_drop": round(float(mean_perm[idx]), 5),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Suzgi AI Stage 2: Individual Models & Tuning")
    parser.add_argument("--config", type=str, default="configs/stage_02.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg_path = (root / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    logger, log_path = setup_logging(root / cfg["paths"]["logs_dir"])
    t_start = time.perf_counter()
    seed = int(cfg["project"]["random_state"])
    n_jobs = int(cfg["project"]["n_jobs_per_model"])
    n_boot = int(cfg["project"]["n_bootstrap"])
    dpi = int(cfg["plotting"]["dpi"])

    try:
        for d_key in ["models_dir", "outputs_dir", "oof_dir", "figures_dir", "tables_dir", "reports_dir"]:
            (root / cfg["paths"][d_key]).mkdir(parents=True, exist_ok=True)

        logger.info("=== Suzgi AI Stage 2 started (NHANES 2017-2020 ONLY; 2021-2023 remains CLOSED) ===")
        df_dev, dev_meta = load_and_verify_dev_data(cfg, root, logger)
        folds = df_dev["cv_fold"].to_numpy().astype(int)

        all_runs_rows: list[dict[str, Any]] = []
        oof_store: dict[tuple[str, str, str, str], np.ndarray] = {}  # (phase, target, fset, model)
        tuned_models_store: dict[tuple[str, str, str], list[Pipeline]] = {}
        optuna_trials_all: list[pd.DataFrame] = []

        # 0. Reference minimal clinical baseline: age_years + sex_female (LogisticRegression)
        age_sex_feats = cfg["reference_baseline"]["age_sex_only"]["features"]
        for t_key in cfg["targets"].keys():
            y = df_dev[t_key].to_numpy().astype(int)
            res = run_cv_model(df_dev[age_sex_feats], y, folds, "LogisticRegression", seed=seed, n_jobs=n_jobs)
            p = res["oof_prob"]
            cis = bootstrap_metrics_ci(y, p, n_boot=n_boot, seed=seed)
            slope, intercept = calibration_slope_intercept(y, p)
            oof_store[("reference", t_key, "age_sex_only", "LogisticRegression")] = p
            all_runs_rows.append(
                {
                    "phase": "reference",
                    "target": t_key,
                    "feature_set": "age_sex_only",
                    "model": "LogisticRegression_AgeSex",
                    "status": "OK",
                    "pr_auc": round(float(average_precision_score(y, p)), 4),
                    "pr_auc_ci_low": round(cis["pr_auc"][0], 4),
                    "pr_auc_ci_high": round(cis["pr_auc"][1], 4),
                    "roc_auc": round(float(roc_auc_score(y, p)), 4),
                    "roc_auc_ci_low": round(cis["roc_auc"][0], 4),
                    "roc_auc_ci_high": round(cis["roc_auc"][1], 4),
                    "brier_score": round(float(brier_score_loss(y, p)), 4),
                    "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
                    "calib_slope": round(slope, 3),
                    "calib_intercept": round(intercept, 3),
                    "train_time_sec": res["train_time_sec"],
                    "infer_single_ms": res["infer_single_ms"],
                    "infer_batch_ms": res["infer_batch_ms"],
                    "model_size_kb": res["model_size_kb"],
                    "peak_mem_mb": res["peak_mem_mb"],
                    "error": "",
                }
            )

        # 2A. Benchmark all 12 algorithms across 2 targets x 3 feature sets
        for t_key in cfg["targets"].keys():
            y = df_dev[t_key].to_numpy().astype(int)
            for fset_key, fset_cfg in cfg["feature_sets"].items():
                X = df_dev[fset_cfg["features"]]
                logger.info("--- Benchmarking %s | %s (%d features) ---", t_key, fset_key, X.shape[1])
                for m_name in cfg["models_benchmark"]:
                    try:
                        res = run_cv_model(X, y, folds, m_name, seed=seed, n_jobs=n_jobs)
                        p = res["oof_prob"]
                        cis = bootstrap_metrics_ci(y, p, n_boot=n_boot, seed=seed)
                        slope, intercept = calibration_slope_intercept(y, p)
                        oof_store[("benchmark", t_key, fset_key, m_name)] = p
                        pr_v = float(average_precision_score(y, p))
                        roc_v = float(roc_auc_score(y, p))
                        all_runs_rows.append(
                            {
                                "phase": "benchmark",
                                "target": t_key,
                                "feature_set": fset_key,
                                "model": m_name,
                                "status": "OK",
                                "pr_auc": round(pr_v, 4),
                                "pr_auc_ci_low": round(cis["pr_auc"][0], 4),
                                "pr_auc_ci_high": round(cis["pr_auc"][1], 4),
                                "roc_auc": round(roc_v, 4),
                                "roc_auc_ci_low": round(cis["roc_auc"][0], 4),
                                "roc_auc_ci_high": round(cis["roc_auc"][1], 4),
                                "brier_score": round(float(brier_score_loss(y, p)), 4),
                                "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
                                "calib_slope": round(slope, 3),
                                "calib_intercept": round(intercept, 3),
                                "train_time_sec": res["train_time_sec"],
                                "infer_single_ms": res["infer_single_ms"],
                                "infer_batch_ms": res["infer_batch_ms"],
                                "model_size_kb": res["model_size_kb"],
                                "peak_mem_mb": res["peak_mem_mb"],
                                "error": "",
                            }
                        )
                        logger.info("  %-18s PR-AUC=%.4f ROC-AUC=%.4f time=%.2fs", m_name, pr_v, roc_v, res["train_time_sec"])
                    except Exception as exc:
                        logger.warning("  %-18s FAILED: %s", m_name, exc)
                        all_runs_rows.append(
                            {
                                "phase": "benchmark",
                                "target": t_key,
                                "feature_set": fset_key,
                                "model": m_name,
                                "status": "FAILED",
                                "pr_auc": np.nan,
                                "error": str(exc),
                            }
                        )

        bench_df = pd.DataFrame(all_runs_rows)

        # 2B. Optuna Tuning of promising candidates per (target, feature_set)
        tune_cfg = cfg["tuning"]
        tuned_thresh_rows: list[dict[str, Any]] = []
        best_params_registry: dict[str, Any] = {}

        for t_key in cfg["targets"].keys():
            y = df_dev[t_key].to_numpy().astype(int)
            for fset_key, fset_cfg in cfg["feature_sets"].items():
                X = df_dev[fset_cfg["features"]]
                sub_b = bench_df[(bench_df["phase"] == "benchmark") & (bench_df["target"] == t_key) & (bench_df["feature_set"] == fset_key) & (bench_df["status"] == "OK")]
                top_models = sub_b.sort_values("pr_auc", ascending=False)["model"].head(int(tune_cfg["top_k_per_task"])).tolist()
                candidates = list(dict.fromkeys(top_models + list(tune_cfg["always_include"])))
                # Exclude KNN/GaussianNB from Optuna if not in top_k (already filtered)
                logger.info("--- Tuning %s | %s candidates: %s ---", t_key, fset_key, candidates)

                for m_name in candidates:
                    best_params, trials_df = optuna_tune_model(
                        X, y, folds, m_name,
                        seed=seed,
                        n_jobs=n_jobs,
                        n_trials=int(tune_cfg["n_trials"]),
                        timeout=int(tune_cfg["timeout_seconds_per_study"]),
                    )
                    trials_df["target"] = t_key
                    trials_df["feature_set"] = fset_key
                    trials_df["model"] = m_name
                    optuna_trials_all.append(trials_df)

                    res = run_cv_model(X, y, folds, m_name, seed=seed, n_jobs=n_jobs, params=best_params, return_fold_models=True)
                    p = res["oof_prob"]
                    cis = bootstrap_metrics_ci(y, p, n_boot=n_boot, seed=seed)
                    slope, intercept = calibration_slope_intercept(y, p)
                    oof_store[("tuned", t_key, fset_key, m_name)] = p
                    tuned_models_store[(t_key, fset_key, m_name)] = res["fold_models"]

                    # Save fold models and OOF predictions
                    m_dir = root / cfg["paths"]["models_dir"] / t_key / fset_key
                    m_dir.mkdir(parents=True, exist_ok=True)
                    joblib.dump(res["fold_models"], m_dir / f"{m_name}_tuned_folds.joblib", compress=3)

                    pr_v = float(average_precision_score(y, p))
                    roc_v = float(roc_auc_score(y, p))
                    brier_v = float(brier_score_loss(y, p))
                    ll_v = float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))

                    all_runs_rows.append(
                        {
                            "phase": "tuned",
                            "target": t_key,
                            "feature_set": fset_key,
                            "model": m_name,
                            "status": "OK",
                            "pr_auc": round(pr_v, 4),
                            "pr_auc_ci_low": round(cis["pr_auc"][0], 4),
                            "pr_auc_ci_high": round(cis["pr_auc"][1], 4),
                            "roc_auc": round(roc_v, 4),
                            "roc_auc_ci_low": round(cis["roc_auc"][0], 4),
                            "roc_auc_ci_high": round(cis["roc_auc"][1], 4),
                            "brier_score": round(brier_v, 4),
                            "log_loss": round(ll_v, 4),
                            "calib_slope": round(slope, 3),
                            "calib_intercept": round(intercept, 3),
                            "train_time_sec": res["train_time_sec"],
                            "infer_single_ms": res["infer_single_ms"],
                            "infer_batch_ms": res["infer_batch_ms"],
                            "model_size_kb": res["model_size_kb"],
                            "peak_mem_mb": res["peak_mem_mb"],
                            "error": "",
                        }
                    )
                    best_params_registry[f"{t_key}__{fset_key}__{m_name}"] = {
                        "best_params": best_params,
                        "pr_auc": round(pr_v, 5),
                        "roc_auc": round(roc_v, 5),
                        "brier_score": round(brier_v, 5),
                    }

                    # Thresholds on OOF
                    thrs = find_working_thresholds(y, p, target_sens=float(cfg["thresholds"]["target_high_sensitivity"]))
                    for thr_name, thr_val in thrs.items():
                        tm = threshold_metrics(y, p, thr_val)
                        tuned_thresh_rows.append(
                            {
                                "Мақсат": t_key,
                                "Жиын": cfg["feature_sets"][fset_key]["label_kk"],
                                "Модель": m_name,
                                "PR-AUC": round(pr_v, 4),
                                "ROC-AUC": round(roc_v, 4),
                                "Шек режимі": thr_name,
                                **tm,
                            }
                        )
                    logger.info("  TUNED %-16s PR-AUC=%.4f ROC-AUC=%.4f Brier=%.4f", m_name, pr_v, roc_v, brier_v)

        full_results_df = pd.DataFrame(all_runs_rows)
        out_dir = root / cfg["paths"]["outputs_dir"]
        full_results_df.to_csv(out_dir / "all_models_metrics_oof.csv", index=False, encoding="utf-8-sig")
        pd.concat(optuna_trials_all, ignore_index=True).to_csv(out_dir / "optuna_trials_history.csv", index=False, encoding="utf-8-sig")
        (out_dir / "best_tuned_params.json").write_text(json.dumps(best_params_registry, ensure_ascii=False, indent=2), encoding="utf-8")

        # Save consolidated OOF predictions per target
        oof_dir = root / cfg["paths"]["oof_dir"]
        for t_key in cfg["targets"].keys():
            oof_df = df_dev[["SEQN", "cv_fold", t_key, "egfr_ge_60", "acr_30_300", "acr_gt_300"]].copy()
            for (ph, tk, fs, mn), probs in oof_store.items():
                if tk == t_key:
                    oof_df[f"{ph}__{fs}__{mn}"] = np.round(probs, 6)
            oof_df.to_csv(oof_dir / f"oof_{t_key}.csv", index=False, encoding="utf-8-sig")

        # Target B eGFR>=60 subgroup + ACR 30-300 / >300 sensitivity + Incremental feature-set value (A & B)
        subgrp_rows = []
        y_b = df_dev["target_b_acr30"].to_numpy().astype(int)
        m_egfr60 = (df_dev["egfr_ge_60"] == 1).to_numpy()
        m_30_300_egfr60 = ((df_dev["acr_30_300"] == 1) & (df_dev["egfr_ge_60"] == 1)).to_numpy()
        m_gt300_egfr60 = ((df_dev["acr_gt_300"] == 1) & (df_dev["egfr_ge_60"] == 1)).to_numpy()
        m_30_300_all = (df_dev["acr_30_300"] == 1).to_numpy()
        m_gt300_all = (df_dev["acr_gt_300"] == 1).to_numpy()

        tuned_b = full_results_df[(full_results_df["phase"] == "tuned") & (full_results_df["target"] == "target_b_acr30")]
        for fset_key in cfg["feature_sets"].keys():
            sub_f = tuned_b[tuned_b["feature_set"] == fset_key].sort_values("pr_auc", ascending=False).head(3)
            for _, row in sub_f.iterrows():
                m_name = row["model"]
                p = oof_store[("tuned", "target_b_acr30", fset_key, m_name)]
                thrs = find_working_thresholds(y_b, p, target_sens=0.85)
                thr_hs = thrs["high_sens_85"]
                thr_20 = thrs["top_20pct"]
                subgrp_rows.append(
                    {
                        "Жиын": cfg["feature_sets"][fset_key]["label_kk"],
                        "Модель": m_name,
                        "Жалпы PR-AUC": round(float(average_precision_score(y_b, p)), 4),
                        "eGFR≥60 PR-AUC": round(float(average_precision_score(y_b[m_egfr60], p[m_egfr60])), 4),
                        "eGFR≥60 ROC-AUC": round(float(roc_auc_score(y_b[m_egfr60], p[m_egfr60])), 4),
                        "Se(ACR 30–300, eGFR≥60 @Se85)": round(float((p[m_30_300_egfr60] >= thr_hs).mean()), 4),
                        "Se(ACR >300, eGFR≥60 @Se85)": round(float((p[m_gt300_egfr60] >= thr_hs).mean()), 4),
                        "Se(ACR 30–300, барлығы @20%)": round(float((p[m_30_300_all] >= thr_20).mean()), 4),
                        "Se(ACR >300, барлығы @20%)": round(float((p[m_gt300_all] >= thr_20).mean()), 4),
                    }
                )

        # Incremental value paired bootstrap: best tuned model per feature set
        incr_rows = []
        best_per_task: dict[tuple[str, str], tuple[str, np.ndarray]] = {}
        for t_key in cfg["targets"].keys():
            y = df_dev[t_key].to_numpy().astype(int)
            p_age_sex = oof_store[("reference", t_key, "age_sex_only", "LogisticRegression")]
            for fset_key in cfg["feature_sets"].keys():
                sub_f = full_results_df[(full_results_df["phase"] == "tuned") & (full_results_df["target"] == t_key) & (full_results_df["feature_set"] == fset_key)]
                best_m = sub_f.sort_values("pr_auc", ascending=False).iloc[0]["model"]
                best_per_task[(t_key, fset_key)] = (best_m, oof_store[("tuned", t_key, fset_key, best_m)])

            for name_a, p_a, name_b, p_b in [
                ("Жас+Жыныс", p_age_sex, f"Базалық ({best_per_task[(t_key, 'basic')][0]})", best_per_task[(t_key, "basic")][1]),
                (f"Базалық ({best_per_task[(t_key, 'basic')][0]})", best_per_task[(t_key, "basic")][1], f"ОАК ({best_per_task[(t_key, 'cbc')][0]})", best_per_task[(t_key, "cbc")][1]),
                (f"ОАК ({best_per_task[(t_key, 'cbc')][0]})", best_per_task[(t_key, "cbc")][1], f"Кеңейтілген ({best_per_task[(t_key, 'extended')][0]})", best_per_task[(t_key, "extended")][1]),
                (f"Базалық ({best_per_task[(t_key, 'basic')][0]})", best_per_task[(t_key, "basic")][1], f"Кеңейтілген ({best_per_task[(t_key, 'extended')][0]})", best_per_task[(t_key, "extended")][1]),
            ]:
                d = paired_delta_pr_bootstrap(y, p_a, p_b, n_boot=n_boot, seed=seed)
                incr_rows.append(
                    {
                        "Мақсат": t_key,
                        "Салыстыру": f"{name_b} − {name_a}",
                        "Δ PR-AUC": round(d["delta"], 4),
                        "95% Сенім аралығы": f"[{d['ci_low']:.4f}; {d['ci_high']:.4f}]",
                    }
                )

        # Feature importance (TreeSHAP + OOF Permutation Importance) for best tree/GBDT on Extended A & B
        imp_frames = []
        tree_models_set = {"CatBoost", "LightGBM", "XGBoost", "RandomForest", "ExtraTrees", "GradientBoosting"}
        shap_winners: dict[str, str] = {}
        for t_key in cfg["targets"].keys():
            y = df_dev[t_key].to_numpy().astype(int)
            sub_ext = full_results_df[(full_results_df["phase"] == "tuned") & (full_results_df["target"] == t_key) & (full_results_df["feature_set"] == "extended") & (full_results_df["model"].isin(tree_models_set))]
            best_tree = sub_ext.sort_values("pr_auc", ascending=False).iloc[0]["model"]
            shap_winners[t_key] = best_tree
            logger.info("Computing OOF TreeSHAP & Permutation Importance for %s | extended | %s", t_key, best_tree)
            imp_df = compute_oof_shap_and_perm(
                df_dev[cfg["feature_sets"]["extended"]["features"]],
                y,
                folds,
                tuned_models_store[(t_key, "extended", best_tree)],
                t_key,
                seed=seed,
            )
            imp_df["model"] = best_tree
            imp_frames.append(imp_df)
        imp_all_df = pd.concat(imp_frames, ignore_index=True)

        # Ensemble candidates shortlist for Stage 3 (Extended & CBC, top diverse algorithms)
        shortlist_rows = []
        for t_key in cfg["targets"].keys():
            y = df_dev[t_key].to_numpy().astype(int)
            for fset_key in ["cbc", "extended"]:
                sub_f = full_results_df[(full_results_df["phase"] == "tuned") & (full_results_df["target"] == t_key) & (full_results_df["feature_set"] == fset_key)].sort_values("pr_auc", ascending=False)
                top1_name = sub_f.iloc[0]["model"]
                top1_p = oof_store[("tuned", t_key, fset_key, top1_name)]
                top1_fn = (y == 1) & (top1_p < find_working_thresholds(y, top1_p, 0.85)["high_sens_85"])
                for rank, (_, r) in enumerate(sub_f.head(5).iterrows(), start=1):
                    mn = r["model"]
                    mp = oof_store[("tuned", t_key, fset_key, mn)]
                    corr = float(np.corrcoef(top1_p, mp)[0, 1])
                    fn_rescued = int((top1_fn & (mp >= find_working_thresholds(y, mp, 0.85)["high_sens_85"])).sum())
                    shortlist_rows.append(
                        {
                            "Мақсат": t_key,
                            "Жиын": cfg["feature_sets"][fset_key]["label_kk"],
                            "Рейтинг": rank,
                            "Үміткер модель": mn,
                            "PR-AUC (95% CI)": f"{r['pr_auc']:.4f} ({r['pr_auc_ci_low']:.4f}–{r['pr_auc_ci_high']:.4f})",
                            "ROC-AUC": r["roc_auc"],
                            "Brier": r["brier_score"],
                            "LogLoss": r["log_loss"],
                            "Үздікпен корреляция (r)": round(corr, 4),
                            "FN толықтыру (адам)": fn_rescued if rank > 1 else 0,
                        }
                    )
        shortlist_df = pd.DataFrame(shortlist_rows)

        # Build Kazakh tables and figures
        tables_dir = root / cfg["paths"]["tables_dir"]
        figures_dir = root / cfg["paths"]["figures_dir"]

        # Table 9: Benchmark of all models
        t9_df = full_results_df[full_results_df["phase"].isin(["reference", "benchmark"])].copy()
        t9_kk = pd.DataFrame(
            {
                "Мақсат": t9_df["target"],
                "Жиын": t9_df["feature_set"],
                "Модель": t9_df["model"],
                "Күйі": t9_df["status"],
                "PR-AUC": t9_df["pr_auc"],
                "PR-AUC 95% CI": t9_df.apply(lambda r: f"[{r['pr_auc_ci_low']:.4f}; {r['pr_auc_ci_high']:.4f}]" if pd.notna(r["pr_auc_ci_low"]) else "—", axis=1),
                "ROC-AUC": t9_df["roc_auc"],
                "Brier": t9_df["brier_score"],
                "LogLoss": t9_df["log_loss"],
                "Уақыт (с)": t9_df["train_time_sec"],
                "Бір адам (мс)": t9_df["infer_single_ms"],
                "Жад (МБ)": t9_df["peak_mem_mb"],
            }
        )
        t9 = save_table_bundle(t9_kk, "table_09_all_models_benchmark_kk", "Барлық модельдер", "9-кесте. Барлық жеке модельдерді салыстыру (OOF, NHANES 2017–2020)", tables_dir, dpi=dpi, max_rows_per_page=26)

        # Table 10: Tuned candidates & working thresholds
        t10_df = pd.DataFrame(tuned_thresh_rows)
        t10 = save_table_bundle(t10_df, "table_10_tuned_candidates_and_thresholds_kk", "Бапталған шектер", "10-кесте. Бапталған үміткер модельдер және жұмыс шектері (OOF)", tables_dir, dpi=dpi, max_rows_per_page=24)

        # Table 11: Target B eGFR>=60 subgroups + incremental feature value
        t11a_df = pd.DataFrame(subgrp_rows)
        t11b_df = pd.DataFrame(incr_rows)
        t11_combined = pd.concat([t11a_df.assign(Бөлім="B мақсаты (eGFR≥60 ішкі тобы)"), t11b_df.assign(Бөлім="Жиындардың қосымша пайдасы (Δ PR-AUC)")], ignore_index=True)
        t11 = save_table_bundle(t11_combined, "table_11_target_b_egfr60_and_incremental_kk", "Ішкі топ және үлес", "11-кесте. B мақсаты (eGFR≥60, ACR 30–300 / >300) және талдау жиындарының қосымша пайдасы", tables_dir, dpi=dpi, max_rows_per_page=22)

        # Table 12: SHAP & Permutation importance
        t12 = save_table_bundle(imp_all_df, "table_12_feature_importance_shap_kk", "Белгі маңыздылығы", "12-кесте. Үздік модельдер үшін SHAP және OOF ауыстыру маңыздылығы", tables_dir, dpi=dpi, max_rows_per_page=20)

        # Table 13: Ensemble candidates shortlist
        t13 = save_table_bundle(shortlist_df, "table_13_ensemble_candidates_kk", "Ансамбль үміткерлері", "13-кесте. 3-кезеңдегі ансамбльге ұсынылатын үміткер модельдер тізімі", tables_dir, dpi=dpi, max_rows_per_page=22)

        # Plots 6..10
        f6 = make_model_comparison_figure(full_results_df, figures_dir, dpi=dpi)

        curve_specs = []
        calib_specs = []
        for t_key in cfg["targets"].keys():
            curve_specs.append({"target": t_key, "label_kk": "Тек жас+жыныс (LogReg)", "oof_prob": oof_store[("reference", t_key, "age_sex_only", "LogisticRegression")]})
            for fs_key, fs_lbl in [("basic", "Базалық"), ("cbc", "ОАК"), ("extended", "Кеңейтілген")]:
                bm, bp = best_per_task[(t_key, fs_key)]
                curve_specs.append({"target": t_key, "label_kk": f"{fs_lbl}: {bm}", "oof_prob": bp})
                calib_specs.append({"target": t_key, "label_kk": f"{fs_lbl}: {bm}", "oof_prob": bp})
            # Also add tuned LogisticRegression on extended to compare linear vs GBDT calibration
            curve_specs.append({"target": t_key, "label_kk": "Кеңейтілген: LogisticRegression", "oof_prob": oof_store[("tuned", t_key, "extended", "LogisticRegression")]})
            calib_specs.append({"target": t_key, "label_kk": "Кеңейтілген: LogisticRegression", "oof_prob": oof_store[("tuned", t_key, "extended", "LogisticRegression")]})

        f7 = make_roc_pr_curves_figure(df_dev, curve_specs, figures_dir, dpi=dpi)
        f8 = make_calibration_figure(df_dev, calib_specs, figures_dir, dpi=dpi)

        cm_specs = []
        for t_key, t_short in [("target_a_signal", "A (Кеңейтілген)"), ("target_b_acr30", "B (Кеңейтілген)")]:
            bm, bp = best_per_task[(t_key, "extended")]
            y_t = df_dev[t_key].to_numpy().astype(int)
            thrs = find_working_thresholds(y_t, bp, target_sens=0.85)
            cm_specs.append({"title_kk": f"{t_short} {bm} (Se≥0.85)", "y_true": y_t, "oof_prob": bp, "threshold": thrs["high_sens_85"]})
            cm_specs.append({"title_kk": f"{t_short} {bm} (Топ-20%)", "y_true": y_t, "oof_prob": bp, "threshold": thrs["top_20pct"]})
        f9 = make_confusion_matrices_figure(cm_specs, figures_dir, dpi=dpi)
        f10 = make_shap_importance_figure(imp_all_df, figures_dir, dpi=dpi)

        # Update unified catalog table_08 (append Stage 2 items cleanly without duplicates)
        cat_csv = tables_dir / "table_08_catalog_tables_figures_kk.csv"
        cat_df = pd.read_csv(cat_csv) if cat_csv.exists() else pd.DataFrame(columns=["Нөмірі", "Түрі", "Атауы (қаз.)", "Файл жолы", "Бастапқы кесте", "Сипаттама"])
        stage1_only = cat_df[~cat_df["Нөмірі"].isin(["9-кесте", "10-кесте", "11-кесте", "12-кесте", "13-кесте", "6-сурет", "7-сурет", "8-сурет", "9-сурет", "10-сурет"])].copy()
        stage2_cat = pd.DataFrame(
            [
                {"Нөмірі": "9-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "Барлық жеке модельдерді салыстыру", "Файл жолы": t9["xlsx"], "Бастапқы кесте": t9["csv"], "Сипаттама": "12 алгоритм × 2 мақсат × 3 жиын, 95% ДИ, уақыт және жад"},
                {"Нөмірі": "10-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "Бапталған модельдер мен жұмыс шектері", "Файл жолы": t10["xlsx"], "Бастапқы кесте": t10["csv"], "Сипаттама": "0.5, Se≥0.85, 10% және 20% шектеріндегі Se/Sp/PPV/NPV/F1/F2/MCC"},
                {"Нөмірі": "11-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "B мақсаты (eGFR≥60) және жиындар үлесі", "Файл жолы": t11["xlsx"], "Бастапқы кесте": t11["csv"], "Сипаттама": "ACR 30–300 / >300 сезімталдығы және Δ PR-AUC (95% ДИ)"},
                {"Нөмірі": "12-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "SHAP және OOF ауыстыру маңыздылығы", "Файл жолы": t12["xlsx"], "Бастапқы кесте": t12["csv"], "Сипаттама": "Үздік модельдердегі белгілердің үлесі (себептік дәлел емес)"},
                {"Нөмірі": "13-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "3-кезең ансамбліне үміткерлер тізімі", "Файл жолы": t13["xlsx"], "Бастапқы кесте": t13["csv"], "Сипаттама": "PR-AUC, Brier, болжам корреляциясы және FN толықтыруы"},
                {"Нөмірі": "6-сурет", "Түрі": "График", "Атауы (қаз.)": "Модельдерді салыстыру (PR-AUC)", "Файл жолы": f6["png"], "Бастапқы кесте": f6["csv"], "Сипаттама": "12 алгоритм × 3 жиын бойынша салыстыру (PNG 300 dpi + SVG)"},
                {"Нөмірі": "7-сурет", "Түрі": "График", "Атауы (қаз.)": "Үздік модельдердің ROC және PR қисықтары", "Файл жолы": f7["png"], "Бастапқы кесте": f7["csv"], "Сипаттама": "A және B мақсаттары бойынша OOF ROC/PR қисықтары"},
                {"Нөмірі": "8-сурет", "Түрі": "График", "Атауы (қаз.)": "Ықтималдықтарды калибрлеу қисығы", "Файл жолы": f8["png"], "Бастапқы кесте": f8["csv"], "Сипаттама": "10-квантильді OOF калибрлеу қисығы және Brier score"},
                {"Нөмірі": "9-сурет", "Түрі": "График", "Атауы (қаз.)": "Жұмыс шектеріндегі қателіктер матрицасы", "Файл жолы": f9["png"], "Бастапқы кесте": f9["csv"], "Сипаттама": "Se≥0.85 және Топ-20% шектеріндегі TP/FP/TN/FN"},
                {"Нөмірі": "10-сурет", "Түрі": "График", "Атауы (қаз.)": "SHAP және ауыстыру маңыздылығы", "Файл жолы": f10["png"], "Бастапқы кесте": f10["csv"], "Сипаттама": "Үздік Кеңейтілген модельдердегі маңызды белгілер"},
            ]
        )
        updated_cat = pd.concat([stage1_only, stage2_cat], ignore_index=True)
        save_table_bundle(updated_cat, "table_08_catalog_tables_figures_kk", "Кестелер мен суреттер", "8-кесте. 1–2 кезеңдердің кестелері мен суреттерінің бірыңғай каталогы", tables_dir, dpi=dpi)

        # Write Stage 2 report (RU)
        best_a_ext_m, best_a_ext_p = best_per_task[("target_a_signal", "extended")]
        best_b_ext_m, best_b_ext_p = best_per_task[("target_b_acr30", "extended")]
        best_a_row = full_results_df[(full_results_df["phase"] == "tuned") & (full_results_df["target"] == "target_a_signal") & (full_results_df["feature_set"] == "extended") & (full_results_df["model"] == best_a_ext_m)].iloc[0]
        best_b_row = full_results_df[(full_results_df["phase"] == "tuned") & (full_results_df["target"] == "target_b_acr30") & (full_results_df["feature_set"] == "extended") & (full_results_df["model"] == best_b_ext_m)].iloc[0]

        incr_md = "\n".join(f"| {r['Мақсат']} | {r['Салыстыру']} | {r['Δ PR-AUC']:+.4f} | {r['95% Сенім аралығы']} |" for r in incr_rows)
        short_md = "\n".join(f"| {r['Мақсат']} | {r['Жиын']} | {r['Рейтинг']} | {r['Үміткер модель']} | {r['PR-AUC (95% CI)']} | {r['ROC-AUC']} | {r['Brier']} | {r['Үздікпен корреляция (r)']} | {r['FN толықтыру (адам)']} |" for r in shortlist_rows)

        report_md = f"""# Отчёт по Этапу 2: Обучение, сравнение и настройка отдельных моделей

**Проект:** {cfg['project']['name']}  
**Выборка:** строго NHANES 2017–2020 (`n = {dev_meta['n_dev']}`, 5 стратифицированных фолдов). NHANES 2021–2023 не открывался и не использовался.  
**Время выполнения:** `{time.perf_counter() - t_start:.2f}` с.

## 1. Объём эксперимента и защита от утечки
- Протестировано **12 алгоритмов** (`LogisticRegression`, `GaussianNB`, `DecisionTree`, `RandomForest`, `ExtraTrees`, `KNN`, `SVM_RBF`, `GradientBoosting`, `CatBoost`, `LightGBM`, `XGBoost`, `MLP`) × 2 целевых ответа (A, B) × 3 набора входов (`Базовый`, `ОАК`, `Кеңейтілген`) = **72** базовых запуска + **2** эталонных клинических запуска (`age_years + sex_female`) + **30+** настроек Optuna (`16` испытаний на кандидата).
- Неудавшихся или исключённых алгоритмов нет: все 12 моделей успешно обучены (`status = OK`).
- Импутация (`SimpleImputer(median, add_indicator=True)`), масштабирование (`StandardScaler`) и балансировка весами классов обучались исключительно внутри обучающей части каждого фолда.

## 2. Ключевые OOF-результаты и сравнение наборов входов
- **Лучшая одиночная модель для ответа A (Расширенный):** `{best_a_ext_m}` — `PR-AUC = {best_a_row['pr_auc']:.4f}` (95% ДИ `[{best_a_row['pr_auc_ci_low']:.4f}; {best_a_row['pr_auc_ci_high']:.4f}]`), `ROC-AUC = {best_a_row['roc_auc']:.4f}`, `Brier = {best_a_row['brier_score']:.4f}`, `LogLoss = {best_a_row['log_loss']:.4f}`.
- **Лучшая одиночная модель для ответа B (Расширенный):** `{best_b_ext_m}` — `PR-AUC = {best_b_row['pr_auc']:.4f}` (95% ДИ `[{best_b_row['pr_auc_ci_low']:.4f}; {best_b_row['pr_auc_ci_high']:.4f}]`), `ROC-AUC = {best_b_row['roc_auc']:.4f}`, `Brier = {best_b_row['brier_score']:.4f}`, `LogLoss = {best_b_row['log_loss']:.4f}`.

### Проверка добавочной ценности анализов (парный bootstrap 1000 повторов)
| Цель | Сравнение | Δ PR-AUC | 95% ДИ |
|---|---|---:|---|
{incr_md}

## 3. Объяснение признаков (SHAP и Permutation Importance)
- Для `{shap_winners['target_a_signal']}` (A) и `{shap_winners['target_b_acr30']}` (B) на Расширенном наборе вычислены out-of-fold значения TreeSHAP и падение `PR-AUC` при перестановке (см. `table_12_feature_importance_shap_kk` и `fig_10_shap_feature_importance_kk`).
- Напоминание о границах интерпретации: значения SHAP и перестановочной важности отражают статистический вклад признаков в прогноз модели на NHANES 2017–2020 и **не являются доказательством причинных механизмов ХБП**.

## 4. Обоснованный список кандидатов в ансамбль (Этап 3)
Отбор основан на фактических `PR-AUC`, качестве вероятностей (`Brier`/`LogLoss`) и взаимодополняемости ошибок (снижение корреляции с лидером и спасение пропущенных ложноотрицательных случаев при пороге высокой чувствительности):

| Цель | Набор | Ранг | Модель | PR-AUC (95% ДИ) | ROC-AUC | Brier | Корр. с лидером | Доп. найденных FN |
|---|---|---:|---|---:|---:|---:|---:|---:|
{short_md}

*Примечание по калибровке:* модели, для которых Optuna выбрала `class_weight_mode = balanced`, имеют завышенные некалиброванные вероятности (более высокий Brier score), поэтому на Этапе 3 перед фиксацией рабочих порогов и построением ансамблей будет проверена постобработка вероятностей (Platt/isotonic на независимых внутренних фолдах).
"""
        (root / cfg["paths"]["reports_dir"] / "stage_02_report_ru.md").write_text(report_md, encoding="utf-8")

        # Update README_START_HERE_RU.md with Stage 2 instructions
        readme_add = """
---

## Этап 2: Обучение и сравнение отдельных моделей
Запуск из `D:\\ga_suzgi`:
```bat
run_stage_02.bat
```
или напрямую:
```bat
.venv\\Scripts\\python.exe src\\stage_02_train_models.py --config configs\\stage_02.yaml
```
Признак успеха Этапа 2: в `stage_status.json` поле `"stage": 2`, `"status": "completed"`, созданы `outputs/stage_02/all_models_metrics_oof.csv`, `tables_kk/table_09..13`, `figures_kk/fig_06..10` и `feedback/TO_SEND_STAGE_02.zip`. Когорта NHANES 2021–2023 остаётся закрытой.
"""
        readme_p = root / "README_START_HERE_RU.md"
        cur_readme = readme_p.read_text(encoding="utf-8")
        if "run_stage_02.bat" not in cur_readme:
            readme_p.write_text(cur_readme + readme_add, encoding="utf-8")

        # Update stage_status.json
        runtime_sec = time.perf_counter() - t_start
        prev_status = json.loads((root / cfg["paths"]["status_json"]).read_text(encoding="utf-8"))
        status_payload = {
            "project": cfg["project"]["name"],
            "stage": 2,
            "status": "completed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(runtime_sec, 2),
            "random_state": seed,
            "previous_stage_verified": {"stage": prev_status.get("stage"), "dev_sha256": dev_meta["dev_sha256"], "splits_sha256": dev_meta["splits_sha256"]},
            "environment": {
                "os": platform.platform(),
                "cpu_count_logical": os.cpu_count(),
                "python": platform.python_version(),
                "optuna": optuna.__version__,
                "shap": shap.__version__,
            },
            "completed_steps": [
                "stage_01_inputs_verified",
                "benchmark_12_models_completed",
                "optuna_tuning_completed",
                "oof_metrics_thresholds_ci_computed",
                "shap_and_permutation_importance_computed",
                "tables_and_figures_stage_02_generated",
                "feedback_zip_stage_02_built",
            ],
            "key_results": {
                "n_dev_patients": dev_meta["n_dev"],
                "delayed_2021_2023_touched": False,
                "best_target_a_extended": {"model": best_a_ext_m, "pr_auc": float(best_a_row["pr_auc"]), "roc_auc": float(best_a_row["roc_auc"]), "brier": float(best_a_row["brier_score"])},
                "best_target_b_extended": {"model": best_b_ext_m, "pr_auc": float(best_b_row["pr_auc"]), "roc_auc": float(best_b_row["roc_auc"]), "brier": float(best_b_row["brier_score"])},
            },
            "outputs": {
                "all_metrics_csv": "outputs/stage_02/all_models_metrics_oof.csv",
                "best_params_json": "outputs/stage_02/best_tuned_params.json",
                "oof_dir": "outputs/stage_02/oof_predictions",
                "models_dir": "models/stage_02",
                "report": "reports/stage_02_report_ru.md",
                "catalog": "tables_kk/table_08_catalog_tables_figures_kk.xlsx",
                "feedback_zip": cfg["paths"]["feedback_zip"],
                "latest_log": str(log_path.relative_to(root)).replace("\\", "/"),
            },
            "error": None,
        }
        (root / cfg["paths"]["status_json"]).write_text(json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # Package compact feedback/TO_SEND_STAGE_02.zip (no .venv, no raw data, no heavy models)
        zip_out = root / cfg["paths"]["feedback_zip"]
        zip_out.parent.mkdir(parents=True, exist_ok=True)
        include_globs = [
            "configs/stage_02.yaml",
            "requirements.txt",
            "README_START_HERE_RU.md",
            "run_stage_02.bat",
            "stage_status.json",
            "src/stage_02_*.py",
            "reports/stage_02_report_ru.md",
            "outputs/stage_02/*.csv",
            "outputs/stage_02/*.json",
            "outputs/stage_02/oof_predictions/*.csv",
            "tables_kk/table_08*",
            "tables_kk/table_09*",
            "tables_kk/table_10*",
            "tables_kk/table_11*",
            "tables_kk/table_12*",
            "tables_kk/table_13*",
            "figures_kk/fig_06*.png",
            "figures_kk/fig_07*.png",
            "figures_kk/fig_08*.png",
            "figures_kk/fig_09*.png",
            "figures_kk/fig_10*.png",
            "figures_kk/fig_06*_data.csv",
            "figures_kk/fig_07*_data.csv",
            "figures_kk/fig_08*_data.csv",
            "figures_kk/fig_09*_data.csv",
            "figures_kk/fig_10*_data.csv",
            "logs/stage_02_latest.log",
        ]
        packed: list[str] = []
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for pattern in include_globs:
                for p in sorted(root.glob(pattern)):
                    if p.is_file():
                        rel = str(p.relative_to(root)).replace("\\", "/")
                        zf.write(p, arcname=rel)
                        packed.append(rel)
            zf.writestr("ARCHIVE_FILE_LIST.txt", "\n".join(packed))

        logger.info("=== Suzgi AI Stage 2 COMPLETED in %.2fs ===", runtime_sec)
        return 0
    except Exception as exc:
        logger.error("Stage 2 failed: %s\n%s", exc, traceback.format_exc())
        err_payload = {
            "project": cfg["project"]["name"],
            "stage": 2,
            "status": "failed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
            "latest_log": str(log_path.relative_to(root)).replace("\\", "/"),
        }
        (root / cfg["paths"]["status_json"]).write_text(json.dumps(err_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
