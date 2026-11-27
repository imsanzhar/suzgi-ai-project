"""Suzgi AI, Stage 3. Development data only; no network or external-test access.

Python 3.11. Place in D:/ga_suzgi/src or D:/ga_suzgi.
All reported OOF predictions use the locked five outer folds. Stage-2 global
hyperparameter selection is inherited, so these are conditional development
estimates, not an unbiased nested assessment of the entire research process.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import textwrap
import time
import traceback
import zipfile
from datetime import datetime, timezone

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Stable import name makes joblib files loadable outside the launching process.
sys.modules.setdefault("stage_03_ensembles_fe", sys.modules[__name__])
VERSION = "3.0.0"
SEED = 42
EPS = 1e-6
TARGETS = ("target_a_signal", "target_b_acr30")
SETS = ("basic", "cbc", "extended")
ALGORITHMS = ("CatBoost", "XGBoost", "LightGBM", "GradientBoosting",
              "ExtraTrees", "LogisticRegression")
SET_KK = {"basic": "Негізгі", "cbc": "ЖҚА", "extended": "Кеңейтілген"}
TARGET_KK = {TARGETS[0]: "A: жалпы зертханалық белгі", TARGETS[1]: "B: альбуминурия"}
METRIC_KK = {"ap": "PR-AUC (орташа дәлдік)", "auc": "ROC-AUC", "brier": "Брайер бағасы",
             "logloss": "Логарифмдік шығын", "ece": "Калибрлеудің орташа қатесі"}
FEATURE_KK = dict(zip(
    ["age_years", "sex_female", "bmi_kg_m2", "sbp_mean_mmhg", "dbp_mean_mmhg",
     "hgb_g_l", "rbc_10e12_l", "wbc_10e9_l", "plt_10e9_l", "hct_pct", "mcv_fl",
     "mch_pg", "rdw_pct", "hba1c_pct", "glucose_mmol_l", "total_chol_mmol_l",
     "triglycerides_mmol_l", "serum_albumin_g_l", "pulse_pressure", "NLR", "PLR", "SII", "TyG", "AIP"],
    ["Жасы", "Жынысы (әйел = 1)", "Дене салмағының индексі", "Систолалық қысым",
     "Диастолалық қысым", "Гемоглобин", "Эритроциттер", "Лейкоциттер", "Тромбоциттер",
     "Гематокрит", "Эритроциттің орташа көлемі", "Эритроциттегі гемоглобин", "Эритроцит көлемінің ауытқуы",
     "Гликирленген гемоглобин", "Глюкоза", "Жалпы холестерин", "Триглицеридтер", "Қан альбумині",
     "Пульс қысымы (PP)", "Нейтрофил/лимфоцит (NLR)", "Тромбоцит/лимфоцит (PLR)",
     "Жүйелік қабыну индексі (SII)", "TyG индексі", "Атерогендік индекс (AIP)"]))
MODE_KK = {"se85": "Жоғары сезімталдық", "youden": "Юден өлшемі", "f1": "F1 оңтайлы шегі",
           "top20": "Ағынның 20%-ы", "top10": "Ағынның 10%-ы", "fixed05": "Тұрақты 0,5 шегі"}
VARIANT_KK = {"stage2": "2-кезеңдегі үздік жеке модель", "Baseline matched": "Индекстерсіз салыстырмалы модель",
              "final": "Таңдалған және калибрленген модель", "ensemble_final": "Калибрленген үздік ансамбль",
              "winner_raw": "Жеңімпаз: калибрлеуге дейін", "ensemble_raw": "Ансамбль: калибрлеуге дейін",
              "Weighted Blending": "Салмақталған араластыру"}
CHECKS = {}
READS = []
CATALOG = []
LOG = logging.getLogger("stage_03")


def checked(name, condition, detail):
    CHECKS[name] = {"status": "PASS" if condition else "FAIL", "detail": str(detail)}
    if not condition:
        raise RuntimeError(f"{name}: {detail}")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")


def read_input(path, kind="csv", **kwargs):
    # Exact allowlist of development-only input names. No recursive data search.
    allowed = {"nhanes_2017_2020_prepared.csv", "nhanes_2017_2020_folds.csv",
               "protocol_locked.json", "best_tuned_params.json", "all_models_metrics_oof.csv",
               "oof_target_a_signal.csv", "oof_target_b_acr30.csv", "P_CBC.xpt", "P_HDL.xpt",
               "raw_files_manifest.json"}
    checked("development_input_allowlist", path.name in allowed and not any(
        x in str(path).lower() for x in ("2021_2023", "2021-2023", "biopro_l", "cbc_l")), path)
    if not path.is_file():
        raise FileNotFoundError(f"Нет входного файла: {path}")
    READS.append({"path": str(path), "sha256": digest(path)})
    if kind == "json":
        return json.loads(path.read_text(encoding="utf-8-sig"))
    if kind == "xpt":
        return pd.read_sas(path, format="xport", encoding="latin1")
    return pd.read_csv(path, **kwargs)


def restore_small_artifacts(root):
    """Restore only exact metadata/OOF members; never extract either cohort."""
    wanted = {"TO_SEND_STAGE_01.zip": ["outputs/stage_01/protocol_locked.json", "splits/nhanes_2017_2020_folds.csv"],
              "TO_SEND_STAGE_02.zip": ["outputs/stage_02/best_tuned_params.json", "outputs/stage_02/all_models_metrics_oof.csv"] +
              [f"outputs/stage_02/oof_predictions/oof_{t}.csv" for t in TARGETS]}
    for archive, members in wanted.items():
        for p in (root / "feedback" / archive, root / archive):
            if not p.is_file():
                continue
            with zipfile.ZipFile(p) as z:
                for name in members:
                    dest = root / name
                    if not dest.exists() and name in z.namelist():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(z.read(name))
            break


def add_auxiliary(df, root):
    """Join only permitted local measurements, preserving development row order."""
    notes = []
    raw = root / "data/raw/nhanes_2017_2020"
    cbc = raw / "P_CBC.xpt"
    # Stage 1 does not retain differential counts; their original local file does.
    if not {"LBDNENO", "LBDLYMNO"}.issubset(df.columns) and cbc.is_file():
        d = read_input(cbc, "xpt")
        checked("cbc_unique_id", d.SEQN.notna().all() and not d.SEQN.duplicated().any(), "P_CBC.SEQN")
        cols = [c for c in ("LBDNENO", "LBDLYMNO") if c in d and c not in df]
        df = df.merge(d[["SEQN"] + cols], on="SEQN", how="left", sort=False, validate="one_to_one")
        notes.append("Лейкоформула загружена из локального P_CBC.xpt: " + ", ".join(cols))
    hdl = raw / "P_HDL.xpt"
    if "LBDHDD" not in df and hdl.is_file():
        d = read_input(hdl, "xpt")
        checked("hdl_unique_id", d.SEQN.notna().all() and not d.SEQN.duplicated().any(), "P_HDL.SEQN")
        checked("hdl_column", "LBDHDD" in d, "HDL нельзя заменять общим холестерином")
        df = df.merge(d[["SEQN", "LBDHDD"]], on="SEQN", how="left", sort=False, validate="one_to_one")
        notes.append("HDL загружен из уже имеющегося локального P_HDL.xpt; это дополнительное измерение.")
    if not {"LBDNENO", "LBDLYMNO"}.issubset(df.columns):
        notes.append("NLR/PLR/SII недоступны: нет абсолютных нейтрофилов/лимфоцитов. Ничего не синтезируется.")
    if "LBDHDD" not in df:
        notes.append("AIP недоступен: HDL отсутствует. P_BIOPRO не содержит HDL. Загрузок сети нет.")
    notes += ["TyG — математический признак из биохимии; статус натощак не подтверждён. Клинические пороги TyG не применяются.",
              "Если добавлена лейкоформула/HDL, сравнение с Этапом 2 включает новые измерения, а не только новые формулы.",
              "AIP реализован по заданной формуле в мг/дл. Опубликованный молярный AIP отличается постоянным сдвигом; его клинические пороги здесь не применяются."]
    return df, notes


def fe_plan(df, features, fset):
    indices = ["pulse_pressure"]
    if fset != "basic" and {"LBDNENO", "LBDLYMNO"}.issubset(df.columns):
        indices += ["NLR", "PLR", "SII"]
    if fset == "extended":
        indices += ["TyG"]
        if "LBDHDD" in df:
            indices += ["AIP"]
    inputs = list(features)
    if "NLR" in indices:
        inputs += ["LBDNENO", "LBDLYMNO"]
    if "AIP" in indices:
        inputs += ["LBDHDD"]
    return {"original": list(features), "indices": indices, "inputs": inputs}


def engineer(frame, plan, enabled=True):
    """Row-wise only, always invoked after splitting, before fold-local imputation."""
    z = frame[plan["original"]].astype(float).copy()
    if not enabled:
        return z
    for name in plan["indices"]:
        if name == "pulse_pressure":
            z[name] = frame.sbp_mean_mmhg - frame.dbp_mean_mmhg
        elif name in ("NLR", "PLR", "SII"):
            ne = frame.LBDNENO.where(frame.LBDNENO >= 0)
            ly = frame.LBDLYMNO.where(frame.LBDLYMNO >= 0)
            pl = frame.plt_10e9_l.where(frame.plt_10e9_l >= 0)
            z[name] = {"NLR": ne, "PLR": pl, "SII": pl * ne}[name] / (ly + EPS)
        else:
            tg = frame.triglycerides_mmol_l / 0.01129  # inverse of Stage 1 EXACTLY
            if name == "TyG":
                gl = frame.glucose_mmol_l / 0.05551
                v = tg * gl / 2.0
                z[name] = np.log(v.where((tg > 0) & (gl > 0)))
            else:
                hd = frame.LBDHDD
                v = tg / (hd + EPS)
                z[name] = np.log10(v.where((tg > 0) & (hd > 0)))
    return z.replace([np.inf, -np.inf], np.nan)


def build_model(name, params, y, seed, jobs):
    """Same construction/defaults as Stage 2, without benchmark/tuning loops."""
    p = dict(params)
    mode = p.pop("class_weight_mode", "balanced")
    cw = "balanced" if mode == "balanced" else None
    ratio = float((y == 0).sum() / max(1, (y == 1).sum()))
    if name == "LogisticRegression":
        m = LogisticRegression(C=float(p.get("C", 1)), class_weight=cw, max_iter=1000, random_state=seed)
    elif name == "ExtraTrees":
        m = ExtraTreesClassifier(n_estimators=int(p.get("n_estimators", 220)), max_depth=int(p.get("max_depth", 12)),
            min_samples_leaf=int(p.get("min_samples_leaf", 10)), max_features=p.get("max_features", "sqrt"),
            class_weight=cw, n_jobs=jobs, random_state=seed)
    elif name == "GradientBoosting":
        m = GradientBoostingClassifier(n_estimators=int(p.get("n_estimators", 150)),
            learning_rate=float(p.get("learning_rate", .05)), max_depth=int(p.get("max_depth", 3)),
            subsample=float(p.get("subsample", .8)), min_samples_leaf=int(p.get("min_samples_leaf", 20)), random_state=seed)
    else:
        spw = float(p.get("scale_pos_weight", ratio if cw else 1))
        if name == "CatBoost":
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(iterations=int(p.get("iterations", 350)), depth=int(p.get("depth", 5)),
                learning_rate=float(p.get("learning_rate", .04)), l2_leaf_reg=float(p.get("l2_leaf_reg", 5)),
                scale_pos_weight=spw, random_seed=seed, thread_count=jobs, verbose=False, allow_writing_files=False)
        elif name == "LightGBM":
            from lightgbm import LGBMClassifier
            m = LGBMClassifier(n_estimators=int(p.get("n_estimators", 250)), max_depth=int(p.get("max_depth", 5)),
                num_leaves=int(p.get("num_leaves", 23)), learning_rate=float(p.get("learning_rate", .04)),
                min_child_samples=int(p.get("min_child_samples", 25)), subsample=float(p.get("subsample", .8)),
                colsample_bytree=float(p.get("colsample_bytree", .8)), reg_lambda=float(p.get("reg_lambda", 2)),
                scale_pos_weight=spw, n_jobs=jobs, random_state=seed, verbosity=-1)
        elif name == "XGBoost":
            from xgboost import XGBClassifier
            m = XGBClassifier(n_estimators=int(p.get("n_estimators", 250)), max_depth=int(p.get("max_depth", 4)),
                learning_rate=float(p.get("learning_rate", .04)), min_child_weight=float(p.get("min_child_weight", 5)),
                subsample=float(p.get("subsample", .8)), colsample_bytree=float(p.get("colsample_bytree", .8)),
                reg_lambda=float(p.get("reg_lambda", 2)), scale_pos_weight=spw, n_jobs=jobs,
                random_state=seed, eval_metric="logloss", tree_method="hist")
        else:
            raise ValueError(f"Не разрешён тяжёлый/неизвестный алгоритм: {name}")
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if name == "LogisticRegression":
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps + [("model", m)])


def metric_values(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, float), 1e-8, 1-1e-8)
    bins = np.minimum((p * 10).astype(int), 9)
    cnt = np.bincount(bins, minlength=10)
    obs = np.bincount(bins, weights=y, minlength=10)
    pred = np.bincount(bins, weights=p, minlength=10)
    both = len(np.unique(y)) == 2
    return {"ap": float(average_precision_score(y, p)) if both else np.nan,
            "auc": float(roc_auc_score(y, p)) if both else np.nan,
            "brier": float(np.mean((p-y)**2)), "logloss": float(log_loss(y, p, labels=[0, 1])),
            "ece": float(np.abs(obs-pred).sum()/max(1, cnt.sum()))}


class MetricCache:
    """Exact bootstrap metrics via multiplicities; preserves probability ties."""
    def __init__(self, y, p):
        self.y = np.asarray(y, int)
        self.p = np.clip(np.asarray(p, float), 1e-8, 1-1e-8)
        self.order = np.argsort(-self.p, kind="stable")
        s = self.p[self.order]
        self.starts = np.r_[0, 1 + np.flatnonzero(s[1:] != s[:-1])]
        self.bins = np.minimum((self.p*10).astype(int), 9)
        self.loss = -self.y*np.log(self.p) - (1-self.y)*np.log1p(-self.p)

    def evaluate(self, w):
        y, p = self.y, self.p
        pos = np.add.reduceat((w*y)[self.order], self.starts)
        neg = np.add.reduceat((w*(1-y))[self.order], self.starts)
        tp, fp = pos.cumsum(), neg.cumsum()
        n1, n0 = tp[-1], fp[-1]
        if not n1 or not n0:
            return None
        ap = np.sum(pos * tp / np.maximum(tp+fp, 1)) / n1
        auc = np.sum(neg * (tp - .5*pos)) / (n1*n0)
        ece = np.abs(np.bincount(self.bins, weights=w*(y-p), minlength=10)).sum()/w.sum()
        return dict(zip(METRIC_KK, [float(ap), float(auc), float(np.dot(w, (p-y)**2)/w.sum()),
                                  float(np.dot(w, self.loss)/w.sum()), float(ece)]))


def bootstrap(y, p, reference=None, iterations=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    cache = MetricCache(y, p)
    other = MetricCache(y, reference) if reference is not None else None
    samples, deltas = [], []
    for _ in range(iterations):
        w = np.bincount(rng.integers(0, len(y), size=len(y)), minlength=len(y))
        m = cache.evaluate(w)
        if m is None:
            continue
        samples.append(list(m.values()))
        if other is not None:
            b = other.evaluate(w)
            deltas.append([m[k]-b[k] for k in METRIC_KK])
    if not samples:
        return {}, {}
    def intervals(a):
        q = np.quantile(a, [.025, .975], axis=0)
        return {k: (float(q[0, i]), float(q[1, i])) for i, k in enumerate(METRIC_KK)}
    return intervals(samples), intervals(deltas) if deltas else {}


def choose(candidates, y, criterion="ranking"):
    rows = {k: metric_values(y, p) for k, p in candidates.items()}
    if criterion == "calibration":
        # Predeclared primary Brier, ECE as tie-break (1e-4 tolerance).
        best = min(m["brier"] for m in rows.values())
        keys = [k for k in rows if rows[k]["brier"] <= best+1e-4]
        key = min(keys, key=lambda k: (rows[k]["ece"], rows[k]["brier"], k))
    else:
        best = max(m["ap"] for m in rows.values())
        keys = [k for k in rows if rows[k]["ap"] >= best-.005]
        auc = max(rows[k]["auc"] for k in keys)
        keys = [k for k in keys if rows[k]["auc"] >= auc-.005]
        key = min(keys, key=lambda k: (rows[k]["brier"], -rows[k]["ap"], k))
    return key, rows


def thresholds(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    valid = np.isfinite(thr)
    thr_y = float(thr[np.flatnonzero(valid)[np.argmax((tpr-fpr)[valid])]])
    pr, re, th = precision_recall_curve(y, p)
    f1 = 2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1], EPS)
    positives = np.sort(p[y == 1])[::-1]
    return {"se85": float(positives[int(math.ceil(.85*len(positives)))-1]), "youden": thr_y,
            "f1": float(th[np.argmax(f1)]), "top20": float(np.quantile(p, .8)),
            "top10": float(np.quantile(p, .9)), "fixed05": .5}


def binary_metrics(y, selected):
    pos, selected = np.asarray(y) == 1, np.asarray(selected, bool)
    tp, fp = int((pos & selected).sum()), int((~pos & selected).sum())
    fn, tn = int((pos & ~selected).sum()), int((~pos & ~selected).sum())
    def div(a, b):
        return a/b if b else np.nan
    return {"Сезімталдық": div(tp, tp+fn), "Ерекшелік": div(tn, tn+fp),
            "Оң болжам құндылығы (PPV)": div(tp, tp+fp), "Теріс болжам құндылығы (NPV)": div(tn, tn+fn),
            "F1": div(2*tp, 2*tp+fp+fn), "Жіберілген үлес": float(selected.mean()),
            "Белгісі жоқтардағы үнем, %": 100*div(tn, tn+fp),
            "Барлық ағындағы қысқару, %": 100*div(tn+fn, len(pos)), "TP": tp, "FP": fp, "TN": tn, "FN": fn}


class ProbabilityOnly(ClassifierMixin, BaseEstimator):
    """A fixed prediction adapter, NOT a classifier trained on calibration labels.

    Its input is the untouched base ensemble probability from a disjoint build
    pool. CalibratedClassifierCV then cross-fits just the 1-D calibrators.
    """
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = 1
        return self

    def predict_proba(self, X):
        p = np.clip(np.asarray(X).reshape(-1), 1e-8, 1-1e-8)
        return np.column_stack([1-p, p])


def calibrate(p, y, external, seed):
    """Choose sigmoid/isotonic on cross-fitted calibration predictions only."""
    cv = list(StratifiedKFold(2, shuffle=True, random_state=seed).split(p, y))
    options, fitted = {}, {}
    for method in ("sigmoid", "isotonic"):
        q = np.empty(len(y))
        for j, (a, b) in enumerate(cv):
            c = CalibratedClassifierCV(ProbabilityOnly(), method=method,
                cv=StratifiedKFold(2, shuffle=True, random_state=seed+j+1), ensemble=True, n_jobs=1)
            c.fit(p[a, None], y[a])
            q[b] = c.predict_proba(p[b, None])[:, 1]
        options[method] = q
        c = CalibratedClassifierCV(ProbabilityOnly(), method=method,
            cv=StratifiedKFold(2, shuffle=True, random_state=seed+3), ensemble=True, n_jobs=1)
        c.fit(p[:, None], y)
        fitted[method] = c
    key, scores = choose(options, y, "calibration")
    final = fitted[key]
    return final, final.predict_proba(external[:, None])[:, 1], options[key], key, scores


class FoldModel:
    def __init__(self, plan, pools, recipes, winner, ensemble, calibrators):
        self.plan, self.pools, self.recipes = plan, pools, recipes
        self.winner, self.ensemble, self.calibrators = winner, ensemble, calibrators
        self.classes_ = np.array([0, 1])

    def base_matrix(self, X, derived=False):
        z = X if derived else engineer(X, self.plan)
        return np.column_stack([np.mean([m.predict_proba(z)[:, 1] for m in self.pools[n]], axis=0) for n in ALGORITHMS])

    def probability(self, X, key=None, derived=False, calibrated=True):
        key = key or self.winner
        if key == "Baseline matched":
            z = X[self.plan["original"]] if derived else engineer(X, self.plan, False)
            p = np.mean([m.predict_proba(z)[:, 1] for m in self.pools["baseline"]], axis=0)
        else:
            b = self.base_matrix(X, derived)
            p = apply_recipe(key, b, self.recipes)
        if calibrated and key in self.calibrators:
            p = self.calibrators[key].predict_proba(p[:, None])[:, 1]
        return np.clip(p, 1e-8, 1-1e-8)

    def predict_proba(self, X):
        p = self.probability(X)
        return np.column_stack([1-p, p])


class FrozenModel:
    """Portable deployment ensemble of the five calibrated outer-fold recipes.

    Development metrics belong to the saved OOF columns, never predict_proba(dev).
    """
    def __init__(self, folds, target, fset, fixed_thresholds):
        self.folds, self.target, self.feature_set = folds, target, fset
        self.thresholds = fixed_thresholds
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.folds], axis=0)
        return np.column_stack([1-p, p])


for _cls in (ProbabilityOnly, FoldModel, FrozenModel):
    _cls.__module__ = "stage_03_ensembles_fe"


def apply_recipe(name, matrix, recipes):
    if name in ALGORITHMS:
        return matrix[:, ALGORITHMS.index(name)]
    if name == "Weighted Blending":
        return matrix @ recipes["weights"]
    return recipes[name].predict_proba(matrix)[:, 1]


def train_fold(X, y, outer_train, outer_val, plan, model_params, baseline_name, jobs, workers, seed):
    # Disjoint build / selector / calibration pools, all INSIDE outer training.
    build, rest = train_test_split(outer_train, test_size=.25, stratify=y[outer_train], random_state=seed)
    select, cal = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=seed+1)
    groups = [set(a.tolist()) for a in (build, select, cal, outer_val)]
    checked(f"nested_disjoint_{seed}", all(not groups[i] & groups[j] for i in range(4) for j in range(i)), "build/select/cal/outer_val")
    inner = list(StratifiedKFold(2, shuffle=True, random_state=seed+2).split(build, y[build]))

    def fit_one(name):
        baseline = name == "baseline"
        real = baseline_name if baseline else name
        z = engineer(X.iloc[build], plan, not baseline)
        zs = [engineer(X.iloc[g], plan, not baseline) for g in (select, cal, outer_val)]
        oof = np.empty(len(build))
        fitted, predictions = [], []
        for j, (a, b) in enumerate(inner):
            m = build_model(real, model_params[real], y[build[a]], seed+j+3, jobs)
            m.fit(z.iloc[a], y[build[a]])
            oof[b] = m.predict_proba(z.iloc[b])[:, 1]
            fitted.append(m)
            predictions.append([m.predict_proba(v)[:, 1] for v in zs])
        averaged = [np.mean([v[j] for v in predictions], axis=0) for j in range(3)]
        return name, oof, averaged, fitted

    # Two concurrent algorithms, bounded threads; no twelve-model search.
    results = joblib.Parallel(n_jobs=workers, prefer="threads")(
        joblib.delayed(fit_one)(n) for n in (*ALGORITHMS, "baseline"))
    pools = {n: fitted for n, _, _, fitted in results}
    arrays = {n: (oof, pred) for n, oof, pred, _ in results}
    inner_oof = np.column_stack([arrays[n][0] for n in ALGORITHMS])
    matrices = [np.column_stack([arrays[n][1][j] for n in ALGORITHMS]) for j in range(3)]
    yi = y[build]
    def objective(w):
        return log_loss(yi, np.clip(inner_oof @ w, 1e-8, 1-1e-8), labels=[0, 1]) + 1e-4*np.dot(w, w)
    opt = minimize(objective, np.ones(6)/6, method="SLSQP", bounds=[(0, 1)]*6,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}], options={"maxiter": 100, "ftol": 1e-8})
    if not opt.success:
        raise RuntimeError("Оптимизация весов не завершилась: " + str(opt.message))
    weights = np.maximum(opt.x, 0)
    weights /= weights.sum()
    recipes = {"weights": weights}
    for c in (.1, 1.):
        name = f"OOF Stacking C={c:g}"
        recipes[name] = LogisticRegression(C=c, max_iter=500, random_state=seed).fit(inner_oof, yi)
    names = [*ALGORITHMS, "Weighted Blending", "OOF Stacking C=0.1", "OOF Stacking C=1"]
    pred = [{n: apply_recipe(n, b, recipes) for n in names} for b in matrices]
    for j in range(3):
        pred[j]["Baseline matched"] = arrays["baseline"][1][j]
    winner, scores = choose(pred[0], y[select])
    ens, _ = choose({n: pred[0][n] for n in names if n not in ALGORITHMS}, y[select])
    calibrators, calibration_info, working = {}, {}, {}
    for key in dict.fromkeys([winner, ens]):
        c, finalp, trainp, method, cscores = calibrate(pred[1][key], y[cal], pred[2][key], seed+13)
        calibrators[key] = c
        working[key] = thresholds(y[cal], trainp)
        calibration_info[key] = {"method": method, "scores": cscores, "thresholds": working[key]}
        pred[2]["final" if key == winner else "ensemble_final"] = finalp
    if ens == winner:
        pred[2]["ensemble_final"] = pred[2]["final"]
    pred[2]["winner_raw"] = pred[2][winner]
    pred[2]["ensemble_raw"] = pred[2][ens]
    model = FoldModel(plan, pools, recipes, winner, ens, calibrators)
    info = {"winner": winner, "ensemble": ens, "selector_scores": scores,
            "weights": weights.tolist(), "calibration": calibration_info,
            "n_build": len(build), "n_selector": len(select), "n_calibration": len(cal),
            "n_validation": len(outer_val), "seed": seed}
    decisions = {mode: pred[2]["final"] >= val for mode, val in working[winner].items()}
    roles = pd.DataFrame({"row": np.r_[build, select, cal, outer_val],
        "role": ["build"]*len(build)+["selector"]*len(select)+["calibration"]*len(cal)+["validation"]*len(outer_val)})
    return model, pred[2], decisions, info, roles


def save_table(root, name, title, df, previews=True):
    d = root / "tables_kk"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d/f"{name}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(d/f"{name}.xlsx", engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Нәтижелер", index=False)
        ws = writer.book["Нәтижелер"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cells in ws.columns:
            ws.column_dimensions[cells[0].column_letter].width = min(50, max(14, max(len(str(c.value or "")) for c in cells)+1))
    if previews and len(df):
        # Paginate both dimensions: never shrink a 20-column clinical table.
        for c0 in range(0, len(df.columns), 5):
            cols = list(range(c0, min(c0+5, len(df.columns))))
            if c0:
                cols = [0] + cols
            for r0 in range(0, len(df), 20):
                part = df.iloc[r0:r0+20, cols].copy()
                part = part.map(lambda x: f"{x:.4f}" if isinstance(x, (float, np.floating)) and np.isfinite(x) else str(x)) if hasattr(part, "map") else part.applymap(str)
                part = part.map(lambda x: textwrap.fill(x, 25)) if hasattr(part, "map") else part.applymap(lambda x: textwrap.fill(str(x), 25))
                headers = [textwrap.fill(str(c), 24) for c in part.columns]
                heights = [.22*max(c.count("\n")+1 for c in headers)+.18]
                heights += [.22*max(str(v).count("\n")+1 for v in row)+.18 for row in part.values]
                total = sum(heights)
                fig, ax = plt.subplots(figsize=(max(9, len(cols)*2.4), max(3, total+1.3)))
                ax.axis("off")
                ax.set_title(title, fontsize=12, pad=18)
                table = ax.table(cellText=part.values, colLabels=headers, loc="center", cellLoc="left")
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                for (r, c), cell in table.get_celld().items():
                    cell.set_height(heights[r]/(total+1.3))
                    if r == 0:
                        cell.set_facecolor("#dbeafe")
                fig.savefig(d/f"{name}_r{r0//20+1}_c{c0//5+1}.png", dpi=300, bbox_inches="tight")
                plt.close(fig)
    CATALOG.append({"Атауы": title, "Түрі": "Кесте", "Файл": f"tables_kk/{name}.xlsx", "Дерек": f"tables_kk/{name}.csv"})


def save_figure(root, name, title, fig, data):
    folder = root/"figures_kk"
    folder.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96))
    for ext in ("png", "svg"):
        fig.savefig(folder/f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(folder/f"{name}_data.csv", index=False, encoding="utf-8-sig")
    data.to_excel(folder/f"{name}_data.xlsx", sheet_name="Сурет деректері", index=False)
    CATALOG.append({"Атауы": title, "Түрі": "Сурет", "Файл": f"figures_kk/{name}.png", "Дерек": f"figures_kk/{name}_data.csv"})


def make_figures(root, df, store, comparisons, subgroup):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for i, t in enumerate(TARGETS):
        for j, metric in enumerate(("ap", "auc")):
            a = ax[i, j]
            for shift, key, label, color in [(-.18, "stage2", "Индекстерге дейін (2-кезең)", "#94a3b8"), (.18, "ensemble_final", "Индекстерден кейінгі ансамбль", "#0d9488")]:
                vals = [metric_values(df[t].values, store[t, s][key])[metric] for s in SETS]
                a.bar(np.arange(3)+shift, vals, .36, label=label, color=color)
            a.set_xticks(range(3), [SET_KK[s] for s in SETS])
            a.set_ylabel(METRIC_KK[metric])
            a.set_title(TARGET_KK[t])
            a.legend(fontsize=8)
    save_figure(root, "fig_03_ablation_fe_comparison_kk", "Клиникалық индекстер мен ансамбльдердің әсері", fig, comparisons)
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    curves = []
    for i, t in enumerate(TARGETS):
        y = df[t].to_numpy()
        for s in SETS:
            p = store[t, s]["ensemble_final"]
            precision, recall, _ = precision_recall_curve(y, p)
            fp, tp, _ = roc_curve(y, p)
            ax[i, 0].plot(recall, precision, label=SET_KK[s])
            ax[i, 1].plot(fp, tp, label=SET_KK[s])
            curves += [{"Мақсат": TARGET_KK[t], "Жиын": SET_KK[s], "Қисық": "PR", "x": float(x), "y": float(v)} for x, v in zip(recall, precision)]
            curves += [{"Мақсат": TARGET_KK[t], "Жиын": SET_KK[s], "Қисық": "ROC", "x": float(x), "y": float(v)} for x, v in zip(fp, tp)]
        ax[i, 0].axhline(y.mean(), ls="--", color="gray", label="Белгінің үлесі")
        ax[i, 1].plot([0, 1], [0, 1], "--", color="gray", label="Кездейсоқ таңдау")
        for j in range(2):
            ax[i, j].set_title(TARGET_KK[t]); ax[i, j].legend()
        ax[i, 0].set(xlabel="Сезімталдық", ylabel="Оң болжам құндылығы")
        ax[i, 1].set(xlabel="Жалған оң нәтижелер үлесі", ylabel="Сезімталдық")
    save_figure(root, "fig_03_pr_roc_ensembles_kk", "Ансамбльдердің ішкі тексеру қисықтары", fig, pd.DataFrame(curves))
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    rows = []
    for i, t in enumerate(TARGETS):
        for j, s in enumerate(SETS):
            a = ax[i, j]
            for key, lab in [("winner_raw", "Калибрлеуге дейін"), ("final", "Калибрлеуден кейін")]:
                observed, predicted = calibration_curve(df[t], store[t, s][key], n_bins=10, strategy="uniform")
                a.plot(predicted, observed, "o-", label=lab)
                rows += [{"Мақсат": TARGET_KK[t], "Жиын": SET_KK[s], "Нұсқа": lab, "Болжанған ықтималдық": float(x), "Нақты үлес": float(v)} for x, v in zip(predicted, observed)]
            a.plot([0, 1], [0, 1], "--", color="gray", label="Мінсіз калибрлеу")
            a.set(title=f"{TARGET_KK[t][0]}: {SET_KK[s]}", xlabel="Болжанған ықтималдық", ylabel="Зертханалық белгі үлесі")
            a.legend(fontsize=8)
    save_figure(root, "fig_03_calibration_reliability_kk", "Ықтималдықтарды калибрлеу", fig, pd.DataFrame(rows))
    fig, ax = plt.subplots(1, 2, figsize=(15, 9))
    for j, t in enumerate(TARGETS):
        part = subgroup[(subgroup["Мақсат"] == TARGET_KK[t]) & (subgroup["Өлшем"] == "PR-AUC (орташа дәлдік)")].dropna(subset=["Баға"])
        x = part["Баға"].to_numpy(float)
        lo, hi = part["95% ДИ төмен"].to_numpy(float), part["95% ДИ жоғары"].to_numpy(float)
        ax[j].errorbar(x, np.arange(len(part)), xerr=np.vstack([np.maximum(x-lo, 0), np.maximum(hi-x, 0)]), fmt="o", capsize=3, label="PR-AUC, 95% ДИ")
        roc = subgroup[(subgroup["Мақсат"] == TARGET_KK[t]) & (subgroup["Өлшем"] == "ROC-AUC")].dropna(subset=["Баға"])
        if len(roc) == len(part):
            ax[j].scatter(roc["Баға"], np.arange(len(part))+.14, marker="s", label="ROC-AUC")
        ax[j].set_yticks(np.arange(len(part)), part["Топ"].tolist())
        ax[j].set(title=TARGET_KK[t], xlabel="Метрика мәні")
        ax[j].invert_yaxis(); ax[j].legend()
    save_figure(root, "fig_03_subgroup_robustness_kk", "Клиникалық топтардағы тұрақтылық", fig, subgroup)


def shap_figure(root, df, plans, first_models):
    import shap
    fig, ax = plt.subplots(2, 2, figsize=(16, 17))
    rows, points = [], []
    rng = np.random.default_rng(SEED)
    for j, t in enumerate(TARGETS):
        m, val_idx = first_models[t]
        # Explain the ACTUAL selected FE ensemble, including its calibration.
        z = engineer(df.iloc[val_idx], plans["extended"])
        sample = z.iloc[rng.choice(len(z), min(24, len(z)), replace=False)].copy()
        background = z.iloc[rng.choice(len(z), min(8, len(z)), replace=False)].copy()
        def predict(a):
            return m.probability(pd.DataFrame(a, columns=z.columns), key=m.ensemble, derived=True)
        explainer = shap.Explainer(predict, shap.maskers.Independent(background), algorithm="permutation", seed=SEED)
        explanation = explainer(sample, max_evals=2*len(z.columns)+1)
        values = np.asarray(explanation.values)
        np.savez_compressed(root/f"outputs/stage_03/shap_{t}.npz", values=values, data=sample.values, columns=np.array(z.columns),
                            seqn=df.iloc[val_idx].loc[sample.index, "SEQN"].to_numpy())
        importance = np.abs(values).mean(axis=0)
        order = np.argsort(importance)
        for k, feature in enumerate(z.columns):
            rows.append({"Мақсат": TARGET_KK[t], "Белгі": FEATURE_KK.get(feature, feature), "Код": feature, "Орташа абсолют SHAP": float(importance[k])})
            for row_id in range(len(sample)):
                points.append({"Мақсат": TARGET_KK[t], "Белгі": FEATURE_KK.get(feature, feature),
                    "SEQN": int(df.loc[sample.index[row_id], "SEQN"]),
                    "Белгі мәні": float(sample.iloc[row_id, k]), "SHAP үлесі": float(values[row_id, k])})
        for rank, k in enumerate(order):
            v = sample.iloc[:, k].to_numpy(float)
            finite = np.isfinite(v)
            norm = np.zeros(len(v))+.5
            if finite.any() and np.ptp(v[finite]) > 0:
                norm[finite] = (v[finite]-v[finite].min())/np.ptp(v[finite])
            ax[j, 0].scatter(values[:, k], rank+rng.normal(0, .08, len(v)), c=norm, cmap="coolwarm", s=14, vmin=0, vmax=1)
        labels = [FEATURE_KK.get(z.columns[k], z.columns[k]) for k in order]
        ax[j, 0].set_yticks(range(len(labels)), labels)
        ax[j, 0].set(xlabel="Ансамбль ықтималдығына SHAP үлесі", title=f"{TARGET_KK[t][0]}: SHAP таралуы (24 адамға дейін)")
        ax[j, 0].axvline(0, color="gray", lw=.8)
        ax[j, 1].barh(labels, importance[order], color="#0d9488")
        ax[j, 1].set(xlabel="Орташа абсолют SHAP үлесі", title=f"{TARGET_KK[t][0]}: белгілер маңыздылығы")
    fig.text(.5, .985, "Белгі мәні: көк — төмен, қызыл — жоғары", ha="center", fontsize=10)
    save_figure(root, "fig_03_shap_summary_extended_fe_kk", "Кеңейтілген ансамбльді түсіндіру: шағын OOF үлгісі", fig, pd.DataFrame(points))
    return pd.DataFrame(rows)


def subgroup_audit(df, store):
    rows = []
    masks = {"Ерлер": df.sex_female == 0, "Әйелдер": df.sex_female == 1,
             "18–44 жас": df.age_years.between(18, 44), "45–64 жас": df.age_years.between(45, 64),
             "65+ жас": df.age_years >= 65, "80 жасқа толмаған": df.age_years < 80,
             "Белгілі диабет жоқ": df.known_diabetes_selfrep == 0, "Белгілі диабет бар": df.known_diabetes_selfrep == 1,
             "Белгілі гипертония жоқ": df.known_htn_selfrep == 0, "Белгілі гипертония бар": df.known_htn_selfrep == 1,
             "Екі диагноз да көрсетілмеген": (df.known_diabetes_selfrep == 0) & (df.known_htn_selfrep == 0),
             "eGFR ≥60": df.egfr_ge_60 == 1}
    for i, t in enumerate(TARGETS):
        for k, mask in masks.items():
            y = df.loc[mask, t].to_numpy(int)
            p = store[t, "extended"]["ensemble_final"][mask]
            eligible = len(y) >= 30 and min(int(y.sum()), int(len(y)-y.sum())) >= 10
            ci, _ = bootstrap(y, p, iterations=1000, seed=SEED+i) if eligible else ({}, {})
            point = metric_values(y, p) if len(y) else {m: np.nan for m in METRIC_KK}
            for metric in ("ap", "auc"):
                lo, hi = ci.get(metric, (np.nan, np.nan))
                rows.append({"Мақсат": TARGET_KK[t], "Топ": k, "Адам саны": len(y), "Оң белгі саны": int(y.sum()),
                    "Белгі жиілігі": float(y.mean()) if len(y) else np.nan, "Өлшем": METRIC_KK[metric], "Баға": point[metric],
                    "95% ДИ төмен": lo, "95% ДИ жоғары": hi, "Ескерту": "" if eligible else "Шағын топ: ДИ есептелмеді"})
    return pd.DataFrame(rows)


def create_package(root, output, status, source):
    """Compact feedback package, never includes raw data, caches or big models."""
    feedback = root/"feedback"
    feedback.mkdir(exist_ok=True)
    included = []
    for folder in (output, root/"tables_kk", root/"figures_kk", root/"reports", root/"logs", root/"configs"):
        if folder.exists():
            included.extend(p for p in folder.rglob("*") if p.is_file() and (folder == output or "03" in p.name))
    for p in (root/"stage_status.json", root/"README_STAGE_03_RU.md", root/"run_stage_03.bat", source):
        if p.is_file(): included.append(p)
    included = sorted(p for p in set(included) if p.name != "checksums.csv")
    def archive_name(p):
        return p.relative_to(root).as_posix() if p.is_relative_to(root) else f"src/{p.name}"
    manifest = [{"Файл": archive_name(p), "Байт": p.stat().st_size, "SHA-256": digest(p)} for p in included]
    mpath = output/"checksums.csv"
    pd.DataFrame(manifest).to_csv(mpath, index=False, encoding="utf-8-sig")
    dest = feedback/"TO_SEND_STAGE_03.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in included+[mpath]:
            z.write(p, archive_name(p))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None: raise RuntimeError("Повреждён итоговый ZIP")
    return dest


def main():
    parser = argparse.ArgumentParser(description="Suzgi AI: ensembles/FE; external test CLOSED")
    here = Path(__file__).resolve()
    parser.add_argument("--root", type=Path, default=here.parent.parent if here.parent.name == "src" else here.parent)
    parser.add_argument("--jobs", type=int, default=2, help="Threads per model")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent algorithms (1 or 2)")
    parser.add_argument("--force", action="store_true", help="Recompute valid cached folds")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = root/"outputs/stage_03"
    for p in (output, root/"logs", root/"models/stage_03", root/"configs", root/"reports"):
        p.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", handlers=[
        logging.FileHandler(root/"logs/stage_03_latest.log", mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)])
    started = time.perf_counter()
    status = {"stage": 3, "version": VERSION, "status": "RUNNING", "external_test": "CLOSED",
              "started_utc": datetime.now(timezone.utc).isoformat()}
    statuspath = root/"stage_status.json"
    if statuspath.exists():
        shutil.copy2(statuspath, output/"previous_stage_status.json")
    write_json(statuspath, status)
    try:
        checked("workers", args.workers in (1, 2) and args.jobs >= 1, "workers in {1,2}; jobs>=1")
        required = ("numpy", "pandas", "scipy", "sklearn", "catboost", "xgboost", "lightgbm", "shap", "openpyxl")
        checked("dependencies", all(importlib.util.find_spec(m) is not None for m in required),
                "Нужны catboost xgboost lightgbm scikit-learn shap openpyxl; автоматической установки нет")
        versions = {m: importlib.metadata.version("scikit-learn" if m == "sklearn" else m) for m in required}
        font = font_manager.findfont("DejaVu Sans", fallback_to_default=False)
        glyphs = FT2Font(font).get_charmap()
        checked("kazakh_font", all(ord(c) in glyphs for c in "ӘҒҚҢӨҰҮҺІәғқңөұүһі"), font)
        plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False, "font.size": 10})
        restore_small_artifacts(root)
        protocol = read_input(root/"outputs/stage_01/protocol_locked.json", "json")
        features = protocol["feature_sets"]
        df = read_input(root/"data/processed/nhanes_2017_2020_prepared.csv")
        splits = read_input(root/"splits/nhanes_2017_2020_folds.csv")
        checked("development_n", len(df) == 8019, f"n={len(df)}, ожидается 8019")
        checked("development_cycle", df.cycle.eq("nhanes_2017_2020").all(), "Only development cohort")
        checked("unique_ids", not df.SEQN.duplicated().any() and not splits.SEQN.duplicated().any(), "SEQN")
        checked("five_folds", set(df.cv_fold.unique()) == set(range(5)), "Exact folds 0..4")
        for col in ("SEQN", "cv_fold", *TARGETS, "egfr_ge_60"):
            checked(f"split_{col}", np.array_equal(df[col], splits[col]), col)
        for t in TARGETS:
            checked(f"binary_{t}", df[t].isin([0, 1]).all(), t)
        checked("adult_cohort", df.age_years.ge(18).all(), "age>=18")
        params = read_input(root/"outputs/stage_02/best_tuned_params.json", "json")
        metrics = read_input(root/"outputs/stage_02/all_models_metrics_oof.csv")
        stage2 = {}
        bests = {}
        for t in TARGETS:
            o = read_input(root/f"outputs/stage_02/oof_predictions/oof_{t}.csv")
            for c in ("SEQN", "cv_fold", t):
                checked(f"stage2_alignment_{t}_{c}", np.array_equal(o[c], df[c]), c)
            stage2[t] = o
            for s in SETS:
                good = metrics[(metrics.target == t) & (metrics.feature_set == s) & (metrics.status == "OK")]
                best = good.sort_values(["pr_auc", "roc_auc", "brier_score"], ascending=[False, False, True]).iloc[0]
                checked(f"baseline_fast_{t}_{s}", best["model"] in ALGORITHMS, "Stage-2 best must be one of six fast algorithms")
                bests[t, s] = {k: best[k] for k in ("phase", "model", "pr_auc", "roc_auc", "brier_score")}
        original_ids = df.SEQN.to_numpy().copy()
        df, notes = add_auxiliary(df, root)
        checked("cbc_fe_source_available", {"LBDNENO", "LBDLYMNO"}.issubset(df.columns),
                "Для NLR/PLR/SII нужен исходный data/raw/nhanes_2017_2020/P_CBC.xpt из Этапа 1")
        checked("auxiliary_join_integrity", np.array_equal(original_ids, df.SEQN), "No row additions/removals/reordering")
        forbidden = set(protocol["forbidden_screening_predictors"]) | {
            "LBXSCR", "LBDSCRSI", "LBXSBU", "LBDSBUSI", "LBXCYS", "LBDSCY", "URXUMA", "URXUCR", "URDACT",
            "wt_mec", "wt_int", "wt_phlebotomy", "sdmvpsu", "sdmvstra", "cycle", "cv_fold", *TARGETS}
        plans = {s: fe_plan(df, features[s], s) for s in SETS}
        for s in SETS:
            checked(f"predictors_{s}", not forbidden.intersection(plans[s]["inputs"]), str(plans[s]))
            safe_original = set(FEATURE_KK) - {"pulse_pressure", "NLR", "PLR", "SII", "TyG", "AIP"}
            checked(f"strict_feature_allowlist_{s}", set(features[s]).issubset(safe_original), features[s])
            LOG.info("%s До FE: %s", s, plans[s]["original"])
            LOG.info("%s После FE: %s", s, plans[s]["original"]+plans[s]["indices"])
        for note in notes: LOG.info(note)
        locked = {"version": VERSION, "seed": SEED, "external_test": "CLOSED", "n": len(df), "outer_folds": 5,
            "inner_folds": 2, "build_select_cal": [.75, .125, .125], "bootstrap": 1000,
            "selection": "AP within 0.005 of max, AUC within 0.005 of max among these, then minimum Brier",
            "calibration_selection": "minimum Brier (tolerance 1e-4), then ECE; sigmoid/isotonic only",
            "plans": plans, "stage2_best": {f"{t}__{s}": b for (t, s), b in bests.items()},
            "versions": versions, "input_files": READS, "notes": notes,
            "resources": {"platform": platform.platform(), "cpu_count": os.cpu_count(),
                          "workers": args.workers, "threads_per_model": args.jobs},
            "limitation": "Stage-2 parameters and baseline identities selected on same development folds; conditional exploratory OOF only."}
        write_json(root/"configs/stage_03_locked.json", locked)
        signature = hashlib.sha256((json.dumps(locked, sort_keys=True, default=str)+digest(here)).encode()).hexdigest()
        store, comparison_rows, cirows, threshold_rows, foldrows, rolerows, modelrows = {}, [], [], [], [], [], []
        decision_store, ablation_rows = {}, []
        first_models = {}
        for ti, t in enumerate(TARGETS):
            y = df[t].to_numpy(int)
            for si, s in enumerate(SETS):
                best = bests[t, s]
                model_params, origins = {}, {}
                for n in ALGORITHMS:
                    entry = params.get(f"{t}__{s}__{n}")
                    model_params[n] = entry["best_params"] if entry else {}
                    origins[n] = "tuned_stage2" if entry else "stage2_benchmark_defaults_no_tuning"
                # Baseline follows its actual Stage-2 phase, not an invented tuned variant.
                baseline_params = model_params[best["model"]]
                if best["phase"] != "tuned":
                    baseline_params = {}
                checked(f"baseline_params_{t}_{s}", baseline_params == model_params[best["model"]], "Expected supplied best to be tuned")
                write_json(output/f"params_{t}__{s}.json", {"params": model_params, "origin": origins})
                oof, models = {}, []
                decisions = {m: np.empty(len(df), bool) for m in MODE_KK}
                for fold in range(5):
                    val = np.flatnonzero(df.cv_fold.to_numpy() == fold)
                    train = np.flatnonzero(df.cv_fold.to_numpy() != fold)
                    cache = root/f"models/stage_03/{t}__{s}__fold{fold}.joblib"
                    result = None
                    if cache.exists() and not args.force:
                        loaded = joblib.load(cache)
                        if loaded.get("signature") == signature:
                            result = loaded["result"]
                    if result is None:
                        LOG.info("Обучение %s / %s / fold=%d; прошедшее время %.1f мин", t, s, fold, (time.perf_counter()-started)/60)
                        with threadpool_limits(limits=1):
                            result = train_fold(df[plans[s]["inputs"]], y, train, val, plans[s], model_params, best["model"],
                                                args.jobs, args.workers, SEED+ti*1000+si*100+fold*10)
                        tmp = cache.with_suffix(".tmp")
                        joblib.dump({"signature": signature, "result": result}, tmp, compress=1)
                        tmp.replace(cache)
                    m, pred, dec, info, roles = result
                    models.append(m)
                    roles = roles.copy()
                    roles["SEQN"] = df.iloc[roles["row"]].SEQN.values
                    roles["target"], roles["feature_set"], roles["outer_fold"] = t, s, fold
                    rolerows.append(roles.drop(columns="row"))
                    foldrows.append({"target": t, "feature_set": s, "fold": fold, **info})
                    for k, p in pred.items():
                        oof.setdefault(k, np.full(len(df), np.nan))[val] = p
                    for mode in decisions:
                        decisions[mode][val] = dec[mode]
                    if s == "extended" and fold == 0:
                        first_models[t] = (m, val)
                original_col = f"{best['phase']}__{s}__{best['model']}"
                oof["stage2"] = stage2[t][original_col].to_numpy(float)
                checked(f"oof_coverage_{t}_{s}", all(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() for p in oof.values()), "8019 predictions for every recipe")
                store[t, s] = oof
                decision_store[t, s] = decisions
                for key, p in oof.items():
                    for metric, value in metric_values(y, p).items():
                        comparison_rows.append({"Мақсат": TARGET_KK[t], "Жиын": SET_KK[s], "Нұсқа": VARIANT_KK.get(key, key), "Өлшем": METRIC_KK[metric], "Баға": value})
                ci, delta = bootstrap(y, oof["final"], oof["stage2"], seed=SEED+si+10*ti)
                fe_single = oof[best["model"]]
                _, fe_delta = bootstrap(y, fe_single, oof["Baseline matched"], seed=SEED+si+10*ti)
                fe_point, plain_point = metric_values(y, fe_single), metric_values(y, oof["Baseline matched"])
                for metric in METRIC_KK:
                    lo, hi = fe_delta[metric]
                    ablation_rows.append({"Мақсат": TARGET_KK[t], "Жиын": SET_KK[s], "Модель": best["model"],
                        "Өлшем": METRIC_KK[metric], "Индекстерге дейін": plain_point[metric], "Индекстерден кейін": fe_point[metric],
                        "Айырма": fe_point[metric]-plain_point[metric], "95% ДИ төмен": lo, "95% ДИ жоғары": hi})
                point, ref = metric_values(y, oof["final"]), metric_values(y, oof["stage2"])
                for metric in METRIC_KK:
                    lo, hi = ci[metric]
                    dl, dh = delta[metric]
                    cirows.append({"Мақсат": TARGET_KK[t], "Жиын": SET_KK[s], "Өлшем": METRIC_KK[metric], "Баға": point[metric],
                        "95% ДИ төмен": lo, "95% ДИ жоғары": hi, "2-кезеңнен айырма": point[metric]-ref[metric],
                        "Айырма ДИ төмен": dl, "Айырма ДИ жоғары": dh})
                # Honest evaluation of thresholds: fitted without each outer validation set.
                for mode, d in decisions.items():
                    threshold_rows.append({"Мақсат": TARGET_KK[t], "Жиын": SET_KK[s], "Режим": MODE_KK[mode],
                        "Бағалау": "Ішкі оқытуда таңдалған шек", **binary_metrics(y, d)})
                # Separate retrospective exact capacities; tie-break by SEQN, no labels.
                for rate in (.2, .1):
                    idx = np.lexsort((df.SEQN.to_numpy(), -oof["final"]))[:int(math.ceil(rate*len(df))) ]
                    d = np.zeros(len(df), bool); d[idx] = True
                    threshold_rows.append({"Мақсат": TARGET_KK[t], "Жиын": SET_KK[s], "Режим": MODE_KK["top20" if rate == .2 else "top10"],
                        "Бағалау": "Ретроспективті дәл сыйымдылық", **binary_metrics(y, d)})
                fixed = thresholds(y, oof["final"])
                frozen = FrozenModel(models, t, s, fixed)
                dest = root/f"models/stage_03/frozen_{t}__{s}.joblib"
                joblib.dump(frozen, dest, compress=1)
                probe = df[plans[s]["inputs"]].iloc[:2]
                expected = frozen.predict_proba(probe)
                restored = joblib.load(dest)
                checked(f"joblib_roundtrip_{t}_{s}", np.allclose(expected, restored.predict_proba(probe), rtol=0, atol=1e-12), dest)
                modelrows.append({"target": t, "feature_set": s, "path": str(dest.relative_to(root)), "sha256": digest(dest),
                                  "bytes": dest.stat().st_size, "thresholds": fixed,
                                  "winner_per_fold": [m.winner for m in models]})
                o = df[["SEQN", "cv_fold", t]].copy()
                for k, p in oof.items(): o[k] = p
                for mode, d in decisions.items(): o[f"decision_{mode}"] = d.astype(int)
                o.to_csv(output/f"oof_{t}__{s}.csv", index=False, encoding="utf-8-sig")
                del models, frozen, restored
        comparison = pd.DataFrame(comparison_rows)
        subgroups = subgroup_audit(df, store)
        save_table(root, "table_03_comparison_kk", "Жеке модельдер, индекстер және ансамбльдер", comparison)
        save_table(root, "table_03_bootstrap_ci_kk", "Ішкі бағалар мен 95% сенім аралықтары", pd.DataFrame(cirows))
        save_table(root, "table_03_matched_fe_ablation_kk", "Бірдей оқытудағы индекстердің қосымша әсері", pd.DataFrame(ablation_rows))
        save_table(root, "table_03_thresholds_kk", "Тексеруге жіберу режимдері", pd.DataFrame(threshold_rows))
        save_table(root, "table_03_subgroups_kk", "Клиникалық топтардағы тұрақтылық", subgroups)
        fe_rows = [{"Жиын": SET_KK[s], "Индекстерге дейін": ", ".join(plans[s]["original"]),
                    "Қосылған индекстер": ", ".join(plans[s]["indices"])} for s in SETS]
        save_table(root, "table_03_features_kk", "Контурлардың нақты белгілері", pd.DataFrame(fe_rows))
        chosen_rows = [{"Мақсат": TARGET_KK[r["target"]], "Жиын": SET_KK[r["feature_set"]],
            "Сыртқы фолд": r["fold"], "Таңдалған модель": VARIANT_KK.get(r["winner"], r["winner"]),
            "Үздік ансамбль": VARIANT_KK.get(r["ensemble"], r["ensemble"]),
            "Калибрлеу": r["calibration"][r["winner"]]["method"]} for r in foldrows]
        save_table(root, "table_03_frozen_choices_kk", "Ішкі деректе таңдалған модельдер мен калибрлеу", pd.DataFrame(chosen_rows))
        pd.concat(rolerows, ignore_index=True).to_csv(output/"inner_roles_audit.csv", index=False, encoding="utf-8-sig")
        write_json(output/"fold_decisions.json", foldrows)
        write_json(output/"model_manifest.json", modelrows)
        make_figures(root, df, store, comparison, subgroups)
        shap_data = shap_figure(root, df, plans, first_models)
        save_table(root, "table_03_shap_kk", "Ансамбльдегі белгілер үлесі", shap_data)
        # Target B eGFR/albuminuria bands: sensitivity only; these are audit labels.
        bands = []
        for s in SETS:
            p = store[TARGETS[1], s]["final"]
            for flag in ("acr_30_300", "acr_gt_300"):
                for preserved in (False, True):
                    mask = df[flag].eq(1).to_numpy() & (df.egfr_ge_60.eq(1).to_numpy() if preserved else True)
                    bands.append({"Жиын": SET_KK[s], "Альбуминурия": "ACR 30–300" if flag == "acr_30_300" else "ACR >300",
                        "Популяция": "eGFR ≥60" if preserved else "Барлығы", "Адам саны": int(mask.sum()),
                        "Сезімталдық": float(decision_store[TARGETS[1], s]["se85"][mask].mean()) if mask.any() else np.nan,
                        "Ескерту": "Шек тек тиісті сыртқы фолдтың оқыту бөлігінде таңдалды"})
        save_table(root, "table_03_acr_bands_kk", "Альбуминурия деңгейлеріндегі сезімталдық", pd.DataFrame(bands))
        save_table(root, "table_03_catalog_kk", "3-кезең кестелері мен суреттері", pd.DataFrame(CATALOG), previews=False)
        report = """# 3-кезең: ансамбльдер және клиникалық индекстер\n\n"""
        report += f"Тек NHANES 2017–2020: {len(df)} адам. 2021–2023 жабық.\n\n"
        report += "Бағалау — бастапқы бес фолдтағы OOF. Әр сыртқы оқыту бөлігі: 75% құрастыру, 12,5% таңдау, 12,5% калибрлеу. "
        report += "Құрастыруда екі ішкі фолд қолданылады; метамодель мен салмақтар тек ішкі OOF болжамдарында оқытылады. "
        report += "Таңдау мен калибрлеу топтары базалық модельдерге берілмейді. Ықтималдық адаптері арқылы CalibratedClassifierCV "
        report += "тек тәуелсіз калибрлеу тобында оқытылады; sigmoid/isotonic ішкі OOF Брайер бағасы мен ECE бойынша салыстырылады.\n\n"
        report += "## Шектеулер\n\n"
        report += "2-кезең гиперпараметрлері мен үздік модель атауы осы деректермен таңдалған. Сондықтан нәтижелер шартты зерттеу бағалары; "
        report += "бүкіл іріктеу үдерісінің бейтарап бағасы емес. Жеңімпаз әр сыртқы фолдтың ішкі таңдау тобында анықталады; "
        report += "бір конфигурацияның абсолютті басымдығы жарияланбайды. Жалпы OOF рейтинг — сипаттамалық нәтиже.\n\n"
        report += "95% аралықтар: 1000 пациенттік bootstrap, модельдер қайта оқытылмайды. Бұл NHANES күрделі іріктеу дизайнының "
        report += "толық есебі емес; ұлттық/Қазақстан популяциясына арналған бағалар берілмейді. PR-AUC топтағы белгі жиілігіне тәуелді. "
        report += "Шағын топтардың нәтижесі клиникалық теңдіктің дәлелі емес. Белгілі диагнозы көрсетілмеген адамды симптомсыз немесе "
        report += "сау деп атауға болмайды. 1-кезеңдегі сұрақнама индикаторлары жауапсыздықты 0-ге айналдырады; бұл қате жіктеуге әкелуі мүмкін.\n\n"
        report += "Жоғары сезімталдық шегі ішкі деректе ≥0,85 үшін таңдалады; сыртқы фолдта бұл кепілденбейді. Top-10/20 тұрақты шектері "
        report += "мен ретроспективті дәл сыйымдылық бөлек көрсетіледі. Белгісі жоқтардағы үнем = TN/(TN+FP), жалпы қысқару = (TN+FN)/N. "
        report += "Бұл реактивтердің дәлелденген ақшалай үнемі емес және клиникалық көрсетілген тексеруді тоқтатпайды.\n\n"
        report += "SHAP нақты таңдалған кеңейтілген ансамбльдің калибрленген ықтималдығын түсіндіреді: 0-фолдтағы 24 адамға дейін, "
        report += "8 фондық нүкте, бір permutation циклі. Тәуелді туынды белгілерді жеке өзгерту шартты комбинациялар жасайды; "
        report += "бұл себептілік немесе бүкіл когортаға тұрақты маңыздылық дәлелі емес.\n\n"
        report += "Тасымалданатын модель — бес калибрленген фолд рецептінің орташа ықтималдығы. Оның әзірлеу дерегіндегі predict_proba "
        report += "нәтижесі OOF емес. Метрикалар тек сақталған OOF бағандарынан есептеледі. OOF негізінде бекітілген жалпы шектерді "
        report += "тасымалдау сапасы кейінгі жабық кезеңде тексерілуі керек.\n\n"
        report += "\n".join("- "+n for n in notes)+"\n\n"
        report += "## Нақты нәтижелер\n\n| Мақсат | Жиын | PR-AUC | ROC-AUC | Брайер |\n|---|---|---:|---:|---:|\n"
        for t in TARGETS:
            for s in SETS:
                m = metric_values(df[t].to_numpy(), store[t, s]["final"])
                report += f"| {TARGET_KK[t]} | {SET_KK[s]} | {m['ap']:.4f} | {m['auc']:.4f} | {m['brier']:.4f} |\n"
        (root/"reports/stage_03_report_kk.md").write_text(report, encoding="utf-8")
        guide = """# Этап 3 — запуск\n\nПоложите stage_03_ensembles_fe.py в src, run_stage_03.bat в корень D:\\ga_suzgi.\nЗапуск PowerShell: .\\run_stage_03.bat\nНужны подготовленный CSV Этапа 1, исходные splits, protocol_locked.json и результаты Этапа 2.\nПроверьте openpyxl: .\\.venv\\Scripts\\python.exe -m pip install openpyxl\nВнешний тест не читается. Скрипт ничего не скачивает.\nУспех: stage_status.json содержит status=PASS, external_test=CLOSED.\nАрхив: feedback/TO_SEND_STAGE_03.zip; ошибка: logs/stage_03_latest.log.\nКеш фолдов проверяется по исходникам, конфигурации, версиям и SHA-256 всех входов.\nДля полного пересчёта: .\\.venv\\Scripts\\python.exe src\\stage_03_ensembles_fe.py --root D:\\ga_suzgi --force\nМодели: models/stage_03/frozen_*.joblib. Для загрузки добавьте src в sys.path, затем import stage_03_ensembles_fe, joblib.load.\nВсе исходные входы, перечисленные в configs/stage_03_locked.json/plans/inputs, обязательны как столбцы; допустимые NaN импутируются.\nНе оценивайте модель на обучающих людях через predict_proba: используйте outputs/stage_03/oof_*.csv.\n5–10 минут — цель, а не гарантия. Вложенное обучение, экспорт и SHAP могут занять больше; время сохраняется честно.\nАвтоматический переход к следующему этапу отсутствует.\n"""
        (root/"README_STAGE_03_RU.md").write_text(guide, encoding="utf-8")
        start_here = root/"README_START_HERE_RU.md"
        marker = "\n\n## Этап 3: ансамбли\n"
        old = start_here.read_text(encoding="utf-8-sig") if start_here.exists() else "# Suzgi AI\n"
        start_here.write_text(old.split(marker)[0]+marker+"См. README_STAGE_03_RU.md. Запуск: run_stage_03.bat.\n", encoding="utf-8")
        checked("external_test_closed", all("2021" not in r["path"] for r in READS), "No reads, predictions, calibration or tuning on external cohort")
        nested_checks = [v for k, v in CHECKS.items() if k.startswith("nested_disjoint_")]
        # Cached runs contain the complete saved participant-role ledger too.
        ledger = pd.concat(rolerows, ignore_index=True)
        ledger_ok = all(len(g) == len(df) and not g.SEQN.duplicated().any()
                        and set(g.role) == {"build", "selector", "calibration", "validation"}
                        for _, g in ledger.groupby(["target", "feature_set", "outer_fold"]))
        checked("no_current_stage_label_leakage", ledger_ok and all(v["status"] == "PASS" for v in nested_checks),
                "Disjoint role ledgers verified; Stage-2 global hyperparameter selection bias remains disclosed")
        required_figs = ["ablation_fe_comparison", "pr_roc_ensembles", "calibration_reliability", "shap_summary_extended_fe", "subgroup_robustness"]
        checked("required_figures", all((root/f"figures_kk/fig_03_{n}_kk.png").is_file() for n in required_figs), required_figs)
        checked("six_frozen_models", len(modelrows) == 6 and all((root/r["path"]).is_file() for r in modelrows), "Six serialized and roundtrip-tested models")
        checked("input_files_unchanged", all(digest(Path(r["path"])) == r["sha256"] for r in READS), "Input SHA-256 before/after identical")
        checked("mandatory_artifacts", all((output/f"oof_{t}__{s}.csv").is_file() for t in TARGETS for s in SETS)
                and (root/"tables_kk/table_03_thresholds_kk.xlsx").is_file(), "All six OOF tables and clinical thresholds exist")
        status.update(status="PASS", checks=CHECKS, versions=versions, input_files=READS,
            elapsed_seconds=round(time.perf_counter()-started, 2), models=modelrows,
            limitations=[locked["limitation"], "Patient bootstrap is not NHANES design inference", "Windows execution not certified by this script"],
            completed_blocks=["FE", "ensembles", "calibration", "bootstrap", "thresholds", "subgroups", "SHAP", "exports"])
        status["feedback_zip"] = "feedback/TO_SEND_STAGE_03.zip"
        write_json(statuspath, status)
        write_json(output/"stage_status.json", status)
        archive = create_package(root, output, status, here)
        LOG.info("PASS | external_test=CLOSED | %.1f минут | %s", status["elapsed_seconds"]/60, archive)
        return 0
    except Exception as exc:
        LOG.error("Этап 3 завершён ошибкой: %s\n%s", exc, traceback.format_exc())
        status.update(status="FAIL", checks=CHECKS, error=str(exc), traceback=traceback.format_exc(), elapsed_seconds=round(time.perf_counter()-started, 2))
        write_json(statuspath, status)
        write_json(output/"stage_status.json", status)
        try: create_package(root, output, status, here)
        except Exception: LOG.exception("Не удалось собрать диагностический архив")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
