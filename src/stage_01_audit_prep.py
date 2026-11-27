"""Stage 1: Environment check, raw file verification/download, audit, harmonization,
target/feature preparation, leak-free stratified splits, Kazakh tables/plots, and packaging.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import platform
import shutil
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import openpyxl
import pandas as pd
import pyreadstat
import requests
import scipy
import seaborn
import sklearn
import tqdm
import yaml
from fontTools.ttLib import TTFont
from matplotlib import font_manager as fm
from sklearn.model_selection import StratifiedKFold

from stage_01_plots_tables import (
    configure_matplotlib,
    make_ckd_route_figure,
    make_distributions_figure,
    make_missingness_figure,
    make_selection_flow_figure,
    make_targets_method_figure,
    save_table_bundle,
)


def setup_logging(logs_dir: Path) -> tuple[logging.Logger, Path]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"stage_01_{ts}.log"
    latest_path = logs_dir / "stage_01_latest.log"

    logger = logging.getLogger("suzgi_stage_01")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in [
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.FileHandler(latest_path, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]:
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger, log_path


def compute_hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def is_valid_xpt(path: Path) -> tuple[bool, str]:
    if not path.exists() or path.stat().st_size < 1000:
        return False, "missing_or_too_small"
    with open(path, "rb") as f:
        head = f.read(256)
    if b"<html" in head.lower() or b"<!doctype" in head.lower():
        return False, "html_instead_of_xpt"
    try:
        df, _ = pyreadstat.read_xport(str(path), encoding="latin1", row_limit=5)
        if "SEQN" not in df.columns or len(df) == 0:
            return False, "missing_seqn_or_empty"
        return True, "ok"
    except Exception as exc:
        return False, f"read_error:{exc}"


def is_valid_htm(path: Path) -> tuple[bool, str]:
    if not path.exists() or path.stat().st_size < 500:
        return False, "missing_or_too_small"
    txt = path.read_text(encoding="utf-8", errors="ignore")[:2000].lower()
    if "<html" in txt or "<!doctype html" in txt:
        return True, "ok"
    return False, "not_html"


def is_valid_ckd_route_xlsx(path: Path, expected_size: int | None, expected_md5: str | None) -> tuple[bool, str]:
    if not path.exists() or path.stat().st_size < 10000:
        return False, "missing_or_too_small"
    size = path.stat().st_size
    md5, _ = compute_hashes(path)
    if expected_size and size != expected_size:
        return False, f"size_mismatch:{size}!={expected_size}"
    if expected_md5 and md5 != expected_md5:
        return False, f"md5_mismatch:{md5}!={expected_md5}"
    try:
        xl = pd.ExcelFile(path, engine="openpyxl")
        df = xl.parse(xl.sheet_names[0])
        if len(df) < 1000 or "ID" not in df.columns or "CKD progression" not in df.columns:
            return False, "unexpected_schema"
        return True, "ok"
    except Exception as exc:
        return False, f"xlsx_read_error:{exc}"


def download_with_retries(url: str, dest: Path, timeout: int, max_retries: int, backoff: int, logger: logging.Logger) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Downloading %s (attempt %d/%d)...", url, attempt, max_retries)
            resp = requests.get(url, timeout=timeout, stream=True, headers={"User-Agent": "SuzgiAI-Research/1.0"})
            resp.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
            tmp.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            logger.warning("Download failed (%s): %s", url, exc)
            if attempt < max_retries:
                time.sleep(backoff * attempt)
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_err}")


def verify_and_prepare_raw_files(cfg: dict[str, Any], root: Path, logger: logging.Logger) -> pd.DataFrame:
    raw_dir = root / cfg["paths"]["raw_dir"]
    dl_cfg = cfg["download"]
    force = bool(dl_cfg.get("force_redownload", False))
    rows: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for cycle_key in ["nhanes_2017_2020", "nhanes_2021_2023"]:
        c_cfg = cfg["sources"][cycle_key]
        c_dir = raw_dir / c_cfg["subdir"]
        base_url = c_cfg["base_url"].rstrip("/")
        for stem in c_cfg["files"]:
            for ext, validator in [("xpt", is_valid_xpt), ("htm", is_valid_htm)]:
                fpath = c_dir / f"{stem}.{ext}"
                url = f"{base_url}/{stem}.{ext}"
                valid, reason = (False, "force") if force else validator(fpath)
                status = "reused_valid"
                if not valid:
                    logger.info("File %s invalid/missing (%s). Fetching from %s", fpath, reason, url)
                    download_with_retries(url, fpath, dl_cfg["timeout_seconds"], dl_cfg["max_retries"], dl_cfg["retry_backoff_seconds"], logger)
                    valid2, reason2 = validator(fpath)
                    if not valid2:
                        raise RuntimeError(f"Downloaded file {fpath} failed validation: {reason2}")
                    status = "downloaded"
                md5, sha256 = compute_hashes(fpath)
                rows.append(
                    {
                        "dataset_group": cycle_key,
                        "file_name": fpath.name,
                        "relative_path": str(fpath.relative_to(root)).replace("\\", "/"),
                        "source_url": url,
                        "size_bytes": fpath.stat().st_size,
                        "md5": md5,
                        "sha256": sha256,
                        "status": status,
                        "verified_utc": now_iso,
                        "license_terms": "Public domain (CDC/NCHS NHANES)",
                    }
                )

    # CKD-ROUTE
    r_cfg = cfg["sources"]["ckd_route"]
    r_dir = raw_dir / r_cfg["subdir"]
    r_path = r_dir / r_cfg["filename"]
    valid_r, reason_r = (False, "force") if force else is_valid_ckd_route_xlsx(r_path, r_cfg["expected_size_bytes"], r_cfg["expected_md5"])
    r_status = "reused_valid"
    if not valid_r:
        zip_path = r_dir / "dryad_ckd_route_4930.zip"
        logger.info("CKD-ROUTE file %s invalid/missing (%s). Downloading Dryad archive...", r_path, reason_r)
        download_with_retries(r_cfg["download_url"], zip_path, dl_cfg["timeout_seconds"], dl_cfg["max_retries"], dl_cfg["retry_backoff_seconds"], logger)
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt Dryad zip member: {bad}")
            members = [m for m in zf.namelist() if m.endswith(r_cfg["filename"])]
            if not members:
                raise RuntimeError(f"{r_cfg['filename']} not found in Dryad archive: {zf.namelist()}")
            with zf.open(members[0]) as src, open(r_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        valid_r2, reason_r2 = is_valid_ckd_route_xlsx(r_path, r_cfg["expected_size_bytes"], r_cfg["expected_md5"])
        if not valid_r2:
            raise RuntimeError(f"Extracted CKD-ROUTE failed validation: {reason_r2}")
        r_status = "downloaded"

    r_md5, r_sha256 = compute_hashes(r_path)
    rows.append(
        {
            "dataset_group": "ckd_route",
            "file_name": r_path.name,
            "relative_path": str(r_path.relative_to(root)).replace("\\", "/"),
            "source_url": r_cfg["download_url"],
            "size_bytes": r_path.stat().st_size,
            "md5": r_md5,
            "sha256": r_sha256,
            "status": r_status,
            "verified_utc": now_iso,
            "license_terms": "CC0 1.0 / Dryad doi:10.5061/dryad.kq23s",
        }
    )

    manifest_df = pd.DataFrame(rows)
    logger.info(
        "Raw file verification complete: %d files checked (%d reused_valid, %d downloaded).",
        len(manifest_df),
        int((manifest_df["status"] == "reused_valid").sum()),
        int((manifest_df["status"] == "downloaded").sum()),
    )
    return manifest_df


def ckd_epi_2021_egfr(scr_mg_dl: np.ndarray, age_years: np.ndarray, sex_female: np.ndarray) -> np.ndarray:
    """Calculate CKD-EPI 2021 race-free creatinine-based eGFR (mL/min/1.73 m^2).
    Inker LA et al., N Engl J Med 2021;385:1737-1749.
    """
    scr = np.asarray(scr_mg_dl, dtype=float)
    age = np.asarray(age_years, dtype=float)
    fem = np.asarray(sex_female, dtype=bool)
    kappa = np.where(fem, 0.7, 0.9)
    alpha = np.where(fem, -0.241, -0.302)
    sex_mult = np.where(fem, 1.012, 1.0)
    ratio = scr / kappa
    return 142.0 * (np.minimum(ratio, 1.0) ** alpha) * (np.maximum(ratio, 1.0) ** -1.200) * (0.9938 ** age) * sex_mult


def survey_weighted_proportion(values: np.ndarray, weights: np.ndarray, strata: np.ndarray, psu: np.ndarray) -> dict[str, float]:
    """Compute survey-weighted proportion and Taylor-linearized 95% CI using NHANES strata and PSU."""
    mask = (~np.isnan(values)) & (~np.isnan(weights)) & (weights > 0)
    y = values[mask].astype(float)
    w = weights[mask].astype(float)
    st = strata[mask]
    ps = psu[mask]
    if len(y) == 0 or w.sum() <= 0:
        return {"pct": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_weighted_positive": 0.0}

    w_sum = w.sum()
    p_hat = float(np.sum(w * y) / w_sum)

    # Linearized residual z_i = w_i * (y_i - p_hat) / w_sum
    z = w * (y - p_hat) / w_sum
    var_total = 0.0
    for s_val in np.unique(st):
        s_mask = st == s_val
        ps_s = ps[s_mask]
        z_s = z[s_mask]
        psu_vals = np.unique(ps_s)
        n_h = len(psu_vals)
        if n_h < 2:
            continue
        psu_totals = np.array([np.sum(z_s[ps_s == p_val]) for p_val in psu_vals], dtype=float)
        psu_mean = np.mean(psu_totals)
        var_h = (n_h / (n_h - 1.0)) * np.sum((psu_totals - psu_mean) ** 2)
        var_total += float(var_h)

    se = float(np.sqrt(max(var_total, 0.0)))
    ci_low = max(0.0, p_hat - 1.96 * se)
    ci_high = min(1.0, p_hat + 1.96 * se)
    return {
        "pct": round(p_hat * 100.0, 2),
        "ci_low": round(ci_low * 100.0, 2),
        "ci_high": round(ci_high * 100.0, 2),
        "se_pct": round(se * 100.0, 3),
    }


def load_and_harmonize_nhanes(cycle_key: str, cfg: dict[str, Any], root: Path, logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load all NHANES tables for one cycle, verify 1:1 joins, harmonize units/targets, apply exclusions."""
    c_cfg = cfg["sources"][cycle_key]
    c_dir = root / cfg["paths"]["raw_dir"] / c_cfg["subdir"]
    prot = cfg["protocol"]
    harm = prot["urine_albumin_harmonization"]

    tables: dict[str, pd.DataFrame] = {}
    for stem in c_cfg["files"]:
        df_t, _ = pyreadstat.read_xport(str(c_dir / f"{stem}.xpt"), encoding="latin1")
        if df_t["SEQN"].duplicated().any():
            raise ValueError(f"Duplicate SEQN found in {stem}.xpt")
        tables[stem] = df_t

    demo_stem = c_cfg["files"][0]
    merged = tables[demo_stem].copy()
    n_start = len(merged)

    for stem in c_cfg["files"][1:]:
        other = tables[stem].copy()
        overlap = [c for c in other.columns if c in merged.columns and c != "SEQN"]
        if overlap:
            other = other.rename(columns={c: f"{c}__{stem}" for c in overlap})
        merged = merged.merge(other, on="SEQN", how="left", validate="one_to_one")
        if len(merged) != n_start:
            raise RuntimeError(f"Row count changed after merging {stem}: {n_start} -> {len(merged)}")

    # Audit URDACT consistency before exclusions
    has_alb = merged["URXUMA"].notna() & merged["URXUCR"].notna() & merged["URDACT"].notna()
    recalc_acr = np.round((merged.loc[has_alb, "URXUMA"] / merged.loc[has_alb, "URXUCR"]) * 100.0, 2)
    acr_diff = np.abs(recalc_acr - merged.loc[has_alb, "URDACT"])
    max_acr_diff = float(acr_diff.max())
    if max_acr_diff > 0.02:
        raise ValueError(f"Unexpected URDACT discrepancy in {cycle_key}: max_diff={max_acr_diff}")

    # Harmonize core demographic/clinical fields
    out = pd.DataFrame(index=merged.index)
    out["SEQN"] = merged["SEQN"].astype(int)
    out["cycle"] = cycle_key
    out["age_years"] = merged["RIDAGEYR"].astype(float)
    out["age_topcoded_80"] = (merged["RIDAGEYR"] >= prot["top_coded_age_years"]).astype(int)
    # NHANES RIAGENDR: 1=Male, 2=Female
    out["sex_code"] = merged["RIAGENDR"].astype(int)
    out["sex_female"] = (merged["RIAGENDR"] == 2).astype(int)
    out["bmi_kg_m2"] = merged["BMXBMI"].astype(float)

    sbp_cols = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
    dbp_cols = ["BPXODI1", "BPXODI2", "BPXODI3"]
    out["sbp_n_readings"] = merged[sbp_cols].notna().sum(axis=1).astype(int)
    out["dbp_n_readings"] = merged[dbp_cols].notna().sum(axis=1).astype(int)
    out["sbp_mean_mmhg"] = merged[sbp_cols].mean(axis=1).astype(float)
    out["dbp_mean_mmhg"] = merged[dbp_cols].mean(axis=1).astype(float)

    # CBC-8 harmonized units
    out["hgb_g_l"] = merged["LBXHGB"].astype(float) * 10.0  # g/dL -> g/L
    out["rbc_10e12_l"] = merged["LBXRBCSI"].astype(float)  # million/uL == 10^12/L
    out["wbc_10e9_l"] = merged["LBXWBCSI"].astype(float)   # 1000/uL == 10^9/L
    out["plt_10e9_l"] = merged["LBXPLTSI"].astype(float)   # 1000/uL == 10^9/L
    out["hct_pct"] = merged["LBXHCT"].astype(float)
    out["mcv_fl"] = merged["LBXMCVSI"].astype(float)
    out["mch_pg"] = merged["LBXMCHSI"].astype(float)
    out["rdw_pct"] = merged["LBXRDW"].astype(float)
    # Raw HGB preserved for verification
    out["raw_LBXHGB_g_dl"] = merged["LBXHGB"].astype(float)

    # Extended biochemistry harmonized from high-precision conventional units
    out["hba1c_pct"] = merged["LBXGH"].astype(float)
    out["glucose_mmol_l"] = merged["LBXSGL"].astype(float) * 0.05551
    out["total_chol_mmol_l"] = merged["LBXSCH"].astype(float) * 0.02586
    out["triglycerides_mmol_l"] = merged["LBXSTR"].astype(float) * 0.01129
    out["serum_albumin_g_l"] = merged["LBXSAL"].astype(float) * 10.0
    out["raw_LBXSAL_g_dl"] = merged["LBXSAL"].astype(float)
    out["raw_LBXSGL_mg_dl"] = merged["LBXSGL"].astype(float)

    # Renal target source variables (NEVER predictors in screening)
    out["scr_mg_dl"] = merged["LBXSCR"].astype(float)
    out["scr_umol_l"] = merged["LBXSCR"].astype(float) * 88.4
    out["urine_albumin_ug_ml"] = merged["URXUMA"].astype(float)
    out["urine_albumin_llod_flag"] = merged["URDUMALC"].astype(float)
    out["urine_creatinine_mg_dl"] = merged["URXUCR"].astype(float)
    out["urine_creatinine_llod_flag"] = merged["URDUCRLC"].astype(float)
    out["acr_published_mg_g"] = merged["URDACT"].astype(float)

    # Urine albumin method harmonization (2021-2023 LC-MS/MS -> 2017-2020 FIA scale)
    if cycle_key == "nhanes_2021_2023":
        raw_uma = out["urine_albumin_ug_ml"].to_numpy()
        llod_flag = out["urine_albumin_llod_flag"].to_numpy()
        back_val = harm["backward_intercept"] + harm["backward_slope"] * raw_uma
        # Valid domain handling: below 2021 LLOD (URDUMALC==1) or below zero-crossing mapped to 2017 FIA LLOD/sqrt(2)
        uma_harm = np.where(
            np.isnan(raw_uma),
            np.nan,
            np.where((llod_flag == 1) | (back_val <= harm["fia_llod_fill_ug_ml"]), harm["fia_llod_fill_ug_ml"], back_val),
        )
        out["urine_albumin_harmonized_ug_ml"] = uma_harm
        out["acr_harmonized_mg_g"] = np.round((uma_harm / out["urine_creatinine_mg_dl"].to_numpy()) * 100.0, 2)
    else:
        out["urine_albumin_harmonized_ug_ml"] = out["urine_albumin_ug_ml"]
        out["acr_harmonized_mg_g"] = out["acr_published_mg_g"]

    out["egfr_ckdepi_2021"] = ckd_epi_2021_egfr(
        out["scr_mg_dl"].to_numpy(),
        out["age_years"].to_numpy(),
        out["sex_female"].to_numpy().astype(bool),
    )

    # Clinical questionnaire flags (for baseline description / exclusions / subgroup analysis, NOT screening predictors)
    out["pregnant_flag"] = (merged["RIDEXPRG"] == 1).astype(int)
    out["dialysis_12m_flag"] = (merged["KIQ025"] == 1).astype(int)
    out["self_reported_weak_kidneys"] = (merged["KIQ022"] == 1).astype(int)
    # Diabetes: self-reported doctor diagnosis (DIQ010==1) or HbA1c >= 6.5%
    out["known_diabetes_selfrep"] = (merged["DIQ010"] == 1).astype(int)
    out["diabetes_any_selfrep_or_hba1c65"] = ((merged["DIQ010"] == 1) | (out["hba1c_pct"] >= 6.5)).astype(int)
    # Hypertension: self-reported BPQ020==1 or measured SBP>=140 or DBP>=90
    out["known_htn_selfrep"] = (merged["BPQ020"] == 1).astype(int)
    out["htn_selfrep_or_bp140_90"] = (
        (merged["BPQ020"] == 1) | (out["sbp_mean_mmhg"] >= 140.0) | (out["dbp_mean_mmhg"] >= 90.0)
    ).astype(int)

    # Survey design variables (NEVER predictors)
    out["wt_mec"] = merged[c_cfg["weight_mec"]].astype(float)
    out["wt_int"] = merged[c_cfg["weight_int"]].astype(float)
    if c_cfg["weight_phlebotomy"]:
        ph_col = f"{c_cfg['weight_phlebotomy']}__CBC_L" if f"{c_cfg['weight_phlebotomy']}__CBC_L" in merged.columns else c_cfg["weight_phlebotomy"]
        out["wt_phlebotomy"] = merged[ph_col].astype(float)
    else:
        out["wt_phlebotomy"] = np.nan
    out["sdmvpsu"] = merged[c_cfg["psu_col"]].astype(int)
    out["sdmvstra"] = merged[c_cfg["strata_col"]].astype(int)

    # Selection cascade counts
    m_all = np.ones(len(out), dtype=bool)
    m_adult = out["age_years"] >= prot["min_age_years"]
    m_labs = m_adult & out["scr_mg_dl"].notna() & out["acr_published_mg_g"].notna() & out["acr_harmonized_mg_g"].notna()
    m_not_preg = m_labs & (out["pregnant_flag"] == 0)
    m_eligible = m_not_preg & (out["dialysis_12m_flag"] == 0)

    eligible = out.loc[m_eligible].copy()

    # Targets
    eligible["target_a_signal"] = (
        (eligible["egfr_ckdepi_2021"] < prot["egfr_threshold"])
        | (eligible["acr_harmonized_mg_g"] >= prot["acr_threshold"])
    ).astype(int)
    eligible["target_b_acr30"] = (eligible["acr_harmonized_mg_g"] >= prot["acr_threshold"]).astype(int)
    eligible["egfr_ge_60"] = (eligible["egfr_ckdepi_2021"] >= prot["egfr_threshold"]).astype(int)
    eligible["acr_30_300"] = (
        (eligible["acr_harmonized_mg_g"] >= 30.0) & (eligible["acr_harmonized_mg_g"] <= 300.0)
    ).astype(int)
    eligible["acr_gt_300"] = (eligible["acr_harmonized_mg_g"] > 300.0).astype(int)

    # Unadjusted published URDACT targets (for sensitivity comparison)
    eligible["target_a_orig_urdact"] = (
        (eligible["egfr_ckdepi_2021"] < prot["egfr_threshold"])
        | (eligible["acr_published_mg_g"] >= prot["acr_threshold"])
    ).astype(int)
    eligible["target_b_orig_urdact"] = (eligible["acr_published_mg_g"] >= prot["acr_threshold"]).astype(int)

    # Completeness flags per feature set (no imputation done here)
    for fset_name, cols in cfg["feature_sets"].items():
        eligible[f"n_missing_{fset_name}"] = eligible[cols].isna().sum(axis=1).astype(int)
        eligible[f"complete_{fset_name}"] = (eligible[f"n_missing_{fset_name}"] == 0).astype(int)

    # Pre-exclusion check counts (for transparent reconciliation with TZ 2.1 benchmarks)
    pre_df = out.loc[m_labs]
    pre_cbc8 = pre_df[cfg["feature_sets"]["cbc"][5:]].notna().all(axis=1).sum()
    audit_info = {
        "cycle": cycle_key,
        "n_total": int(m_all.sum()),
        "n_adults_ge18": int(m_adult.sum()),
        "n_adults_with_scr_acr": int(m_labs.sum()),
        "n_adults_with_scr_acr_and_cbc8_pre_excl": int(pre_cbc8),
        "n_excluded_pregnant": int((m_labs & (out["pregnant_flag"] == 1)).sum()),
        "n_excluded_dialysis_after_preg": int((m_not_preg & (out["dialysis_12m_flag"] == 1)).sum()),
        "n_excluded_dialysis_total_in_labs": int((m_labs & (out["dialysis_12m_flag"] == 1)).sum()),
        "n_eligible_final": int(len(eligible)),
        "n_age_topcoded_80_eligible": int(eligible["age_topcoded_80"].sum()),
        "n_selfrep_weak_kidneys_eligible": int(eligible["self_reported_weak_kidneys"].sum()),
        "max_urdact_recalc_diff": max_acr_diff,
        "n_complete_basic": int(eligible["complete_basic"].sum()),
        "n_complete_cbc": int(eligible["complete_cbc"].sum()),
        "n_complete_extended": int(eligible["complete_extended"].sum()),
        "pre_excl_target_a": int(((pre_df["egfr_ckdepi_2021"] < 60.0) | (pre_df["acr_published_mg_g"] >= 30.0)).sum()),
        "pre_excl_acr30_egfr60": int(((pre_df["acr_published_mg_g"] >= 30.0) & (pre_df["egfr_ckdepi_2021"] >= 60.0)).sum()),
        "pre_excl_acr30_300_egfr60": int(((pre_df["acr_published_mg_g"] >= 30.0) & (pre_df["acr_published_mg_g"] <= 300.0) & (pre_df["egfr_ckdepi_2021"] >= 60.0)).sum()),
    }
    logger.info(
        "%s harmonized: total=%d -> adults=%d -> scr+acr=%d -> eligible=%d (Target A=%d, Target B=%d)",
        cycle_key,
        audit_info["n_total"],
        audit_info["n_adults_ge18"],
        audit_info["n_adults_with_scr_acr"],
        audit_info["n_eligible_final"],
        int(eligible["target_a_signal"].sum()),
        int(eligible["target_b_acr30"].sum()),
    )
    return eligible.reset_index(drop=True), audit_info


def create_dev_splits(df17: pd.DataFrame, n_folds: int, random_state: int, logger: logging.Logger) -> pd.DataFrame:
    """Create fixed stratified 5-fold CV splits strictly inside NHANES 2017-2020."""
    # Stratification key captures both Target A, Target B, and eGFR>=60 subgroup jointly
    strat_key = (
        df17["target_a_signal"].astype(str)
        + "_"
        + df17["target_b_acr30"].astype(str)
        + "_"
        + df17["egfr_ge_60"].astype(str)
    )
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    folds = np.full(len(df17), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(skf.split(df17, strat_key)):
        folds[val_idx] = fold_idx
    if (folds < 0).any():
        raise RuntimeError("Unassigned rows in StratifiedKFold")

    splits_df = pd.DataFrame(
        {
            "SEQN": df17["SEQN"].astype(int),
            "cv_fold": folds,
            "is_dev_holdout": (folds == 0).astype(int),
            "strat_label": strat_key,
            "target_a_signal": df17["target_a_signal"].astype(int),
            "target_b_acr30": df17["target_b_acr30"].astype(int),
            "egfr_ge_60": df17["egfr_ge_60"].astype(int),
        }
    )
    logger.info("Created stratified %d-fold CV splits on NHANES 2017-2020 (n=%d).", n_folds, len(splits_df))
    return splits_df


def audit_ckd_route(cfg: dict[str, Any], root: Path, logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit CKD-ROUTE dataset without merging with NHANES."""
    r_cfg = cfg["sources"]["ckd_route"]
    r_path = root / cfg["paths"]["raw_dir"] / r_cfg["subdir"] / r_cfg["filename"]
    df = pd.read_excel(r_path, engine="openpyxl")

    if len(df) != 1138 or df["ID"].nunique() != 1138:
        raise RuntimeError(f"Unexpected CKD-ROUTE row/ID counts: rows={len(df)}, unique_ID={df['ID'].nunique()}")

    comp_check = ((df["50%eGFR_reached"] == 1) | (df["RRT"] == 1)).astype(int)
    mismatch_comp = int((df["CKD progression"] != comp_check).sum())

    # First-event competing risks decomposition: progression vs death before progression vs censored
    prog = df["CKD progression"] == 1
    death = df["death"] == 1
    first_event_status = np.where(
        prog & (~death | (df["CKD progression_duration"] <= df["death_duration"])),
        1,  # CKD progression first
        np.where(death, 2, 0),  # 2 = death before progression, 0 = censored
    )
    first_event_time = np.where(
        first_event_status == 1,
        df["CKD progression_duration"],
        np.where(first_event_status == 2, df["death_duration"], df["observational duration"]),
    )

    out = df.copy()
    out["first_event_status"] = first_event_status
    out["first_event_time_months"] = first_event_time
    out["hgb_g_l"] = out["Hb"].astype(float) * 10.0
    out["serum_albumin_g_l"] = out["Alb"].astype(float) * 10.0

    # Column role audit
    followup_cols = [c for c in df.columns if any(k in c for k in ["(6M)", "(12M)", "(18M)", "(24M)", "(30M)", "(36M)", "last visit"])]
    outcome_cols = [
        "observational duration", "50%eGFR_reached", "50%eGFR_duration", "RRT", "RRT_duration",
        "HD or PD", "CKD progression", "CKD progression_duration", "death", "death_duration",
        "development of CVD", "development of CVD_duration", "≥6M followed",
    ]
    baseline_cols = [c for c in df.columns if c not in ["ID"] + followup_cols + outcome_cols]

    info = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_unique_id": int(df["ID"].nunique()),
        "n_baseline_cols": len(baseline_cols),
        "n_followup_cols": len(followup_cols),
        "n_outcome_cols": len(outcome_cols),
        "baseline_cols": baseline_cols,
        "followup_cols": followup_cols,
        "outcome_cols": outcome_cols,
        "n_ckd_progression_all": int((df["CKD progression"] == 1).sum()),
        "n_50pct_egfr_all": int((df["50%eGFR_reached"] == 1).sum()),
        "n_rrt_all": int((df["RRT"] == 1).sum()),
        "n_death_all": int((df["death"] == 1).sum()),
        "n_first_event_progression": int((first_event_status == 1).sum()),
        "n_first_event_death_before_prog": int((first_event_status == 2).sum()),
        "n_censored": int((first_event_status == 0).sum()),
        "n_ge_6m_followed": int((df["≥6M followed"] == 1).sum()),
        "n_lt_6m_followed": int((df["≥6M followed"] == 0).sum()),
        "n_ckd_prog_among_ge_6m": int(df.loc[df["≥6M followed"] == 1, "CKD progression"].sum()),
        "n_ckd_prog_among_lt_6m": int(df.loc[df["≥6M followed"] == 0, "CKD progression"].sum()),
        "composite_mismatch_count": mismatch_comp,
        "n_prog_duration_gt_obs_duration": int((df["CKD progression_duration"] > df["observational duration"]).sum()),
        "n_prog_within_24m": int(((first_event_status == 1) & (first_event_time <= 24)).sum()),
        "obs_duration_min": float(df["observational duration"].min()),
        "obs_duration_median": float(df["observational duration"].median()),
        "obs_duration_max": float(df["observational duration"].max()),
        "dipstick_minus1_proteinuria_0_count": int(((df["dip-stick proteinuria"] == -1) & (df["proteinuria"] == 0)).sum()),
        "dipstick_0_proteinuria_0_count": int(((df["dip-stick proteinuria"] == 0) & (df["proteinuria"] == 0)).sum()),
    }
    logger.info(
        "CKD-ROUTE audited: n=%d, cols=%d, prog=%d (<=24m first=%d), >=6M=%d (prog=%d), death_before_prog=%d",
        info["n_rows"],
        info["n_cols"],
        info["n_ckd_progression_all"],
        info["n_prog_within_24m"],
        info["n_ge_6m_followed"],
        info["n_ckd_prog_among_ge_6m"],
        info["n_first_event_death_before_prog"],
    )
    return out, info


def run_automated_checks(
    cfg: dict[str, Any],
    df17: pd.DataFrame,
    df21: pd.DataFrame,
    splits_df: pd.DataFrame,
    route_df: pd.DataFrame,
    logger: logging.Logger,
) -> list[dict[str, str]]:
    """Run substantive automated sanity checks on formulas, units, exclusions, and leakage."""
    checks: list[dict[str, str]] = []

    # 1. CKD-EPI 2021 formula checks against exact reference calculation
    ref_f = 142.0 * (1.0) * (1.0) * (0.9938 ** 60) * 1.012
    calc_f = float(ckd_epi_2021_egfr(np.array([0.7]), np.array([60.0]), np.array([True]))[0])
    assert abs(calc_f - ref_f) < 1e-6, f"Female CKD-EPI 2021 check failed: {calc_f} vs {ref_f}"
    ref_m = 142.0 * ((1.5 / 0.9) ** -1.200) * (0.9938 ** 60) * 1.0
    calc_m = float(ckd_epi_2021_egfr(np.array([1.5]), np.array([60.0]), np.array([False]))[0])
    assert abs(calc_m - ref_m) < 1e-6, f"Male CKD-EPI 2021 check failed: {calc_m} vs {ref_m}"
    checks.append({"check": "ckd_epi_2021_formula", "status": "PASS", "detail": f"Ref F(0.7,60)={calc_f:.2f}, M(1.5,60)={calc_m:.2f}"})

    # 2. Unit conversion checks (HGB * 10, Serum Albumin * 10, Glucose * 0.05551)
    hgb_diff = np.nanmax(np.abs(df17["hgb_g_l"] - df17["raw_LBXHGB_g_dl"] * 10.0))
    sal_diff = np.nanmax(np.abs(df17["serum_albumin_g_l"] - df17["raw_LBXSAL_g_dl"] * 10.0))
    assert hgb_diff < 1e-9 and sal_diff < 1e-9
    checks.append({"check": "unit_harmonization", "status": "PASS", "detail": "HGB g/dL*10=g/L, Albumin g/dL*10=g/L, Glucose mg/dL*0.05551=mmol/L"})

    # 3. Exclusions and age floor
    assert (df17["age_years"] >= 18).all() and (df21["age_years"] >= 18).all()
    assert (df17["pregnant_flag"] == 0).all() and (df21["pregnant_flag"] == 0).all()
    assert (df17["dialysis_12m_flag"] == 0).all() and (df21["dialysis_12m_flag"] == 0).all()
    checks.append({"check": "exclusions_enforced", "status": "PASS", "detail": "age>=18, pregnant==0, dialysis_12m==0 verified in both cohorts"})

    # 4. Non-overlapping SEQN between NHANES cycles, unique IDs inside each, and strict module separation
    assert df17["SEQN"].is_unique and df21["SEQN"].is_unique and route_df["ID"].is_unique
    overlap_seqn = set(df17["SEQN"]).intersection(set(df21["SEQN"]))
    assert len(overlap_seqn) == 0, f"SEQN overlap between cycles: {len(overlap_seqn)}"
    assert "CKD progression" not in df17.columns and "SEQN" not in route_df.columns
    checks.append({"check": "cohort_separation", "status": "PASS", "detail": "0 overlapping SEQN across NHANES 2017-2020 & 2021-2023; CKD-ROUTE strictly separate"})

    # 5. Forbidden predictors absent from all screening feature sets
    forbidden = set(cfg["forbidden_screening_predictors"])
    for fset, cols in cfg["feature_sets"].items():
        bad = forbidden.intersection(cols)
        assert not bad, f"Leakage! Forbidden columns in {fset}: {bad}"
    checks.append({"check": "no_leaky_predictors", "status": "PASS", "detail": "No Scr, eGFR, ACR, urine labs, BUN, KIQ022, SEQN, or weights in feature_sets"})

    # 6. Stratified CV folds strictly inside 2017-2020
    assert set(splits_df["SEQN"]) == set(df17["SEQN"])
    assert splits_df["cv_fold"].nunique() == cfg["project"]["n_folds"]
    assert set(splits_df["SEQN"]).isdisjoint(set(df21["SEQN"]))
    checks.append({"check": "cv_splits_integrity", "status": "PASS", "detail": "5 stratified folds cover 100% of 2017-2020 dev cohort; 2021-2023 strictly disjoint"})

    # 7. Font glyph check for Kazakh letters
    kz_chars = "ӘҒҚҢӨҰҮҺІәғқңөұүһі"
    fp = fm.findfont(fm.FontProperties(family=cfg["plotting"]["font_family"]), fallback_to_default=False)
    tt = TTFont(fp, fontNumber=0)
    cmap = tt.getBestCmap()
    missing_glyphs = [ch for ch in kz_chars if ord(ch) not in cmap]
    assert not missing_glyphs, f"Font missing Kazakh glyphs: {missing_glyphs}"
    checks.append({"check": "kazakh_font_glyphs", "status": "PASS", "detail": f"Font {cfg['plotting']['font_family']} supports all 18 Kazakh glyphs"})

    logger.info("All %d automated integrity checks PASSED.", len(checks))
    return checks


def build_tables_and_figures(
    cfg: dict[str, Any],
    root: Path,
    df17: pd.DataFrame,
    df21: pd.DataFrame,
    audit17: dict[str, Any],
    audit21: dict[str, Any],
    splits_df: pd.DataFrame,
    route_df: pd.DataFrame,
    route_info: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build all Stage 1 Kazakh tables (XLSX, CSV, PNG) and plots (PNG >=300 dpi, SVG, CSV/XLSX)."""
    tables_dir = root / cfg["paths"]["tables_dir"]
    figures_dir = root / cfg["paths"]["figures_dir"]
    dpi = int(cfg["plotting"]["dpi"])
    configure_matplotlib(cfg["plotting"]["font_family"], dpi=dpi)

    catalog_rows: list[dict[str, Any]] = []
    key_numbers: dict[str, Any] = {}

    # Table 1: Selection cascade
    flow_df = pd.DataFrame(
        [
            {"Кезең (қаз.)": "1. Бастапқы жиын (барлық жастағы қатысушылар)", "NHANES 2017–2020 (n)": audit17["n_total"], "NHANES 2021–2023 (n)": audit21["n_total"]},
            {"Кезең (қаз.)": "2. Ересектер (жасы ≥ 18 жыл)", "NHANES 2017–2020 (n)": audit17["n_adults_ge18"], "NHANES 2021–2023 (n)": audit21["n_adults_ge18"]},
            {"Кезең (қаз.)": "3. Қан креатинині мен ACR бар ересектер", "NHANES 2017–2020 (n)": audit17["n_adults_with_scr_acr"], "NHANES 2021–2023 (n)": audit21["n_adults_with_scr_acr"]},
            {"Кезең (қаз.)": "4. Жүктілерді алып тастағаннан кейін", "NHANES 2017–2020 (n)": audit17["n_adults_with_scr_acr"] - audit17["n_excluded_pregnant"], "NHANES 2021–2023 (n)": audit21["n_adults_with_scr_acr"] - audit21["n_excluded_pregnant"]},
            {"Кезең (қаз.)": "5. Диализді алып тастағаннан кейін (қорытынды)", "NHANES 2017–2020 (n)": audit17["n_eligible_final"], "NHANES 2021–2023 (n)": audit21["n_eligible_final"]},
            {"Кезең (қаз.)": "6. ОАК-8 толық жиыны барлар", "NHANES 2017–2020 (n)": audit17["n_complete_cbc"], "NHANES 2021–2023 (n)": audit21["n_complete_cbc"]},
            {"Кезең (қаз.)": "7. Кеңейтілген биохимиясы толық барлар", "NHANES 2017–2020 (n)": audit17["n_complete_extended"], "NHANES 2021–2023 (n)": audit21["n_complete_extended"]},
        ]
    )
    t1 = save_table_bundle(flow_df, "table_01_selection_cascade_kk", "Іріктеу кезеңдері", "1-кесте. NHANES 2017–2020 және 2021–2023 іріктеу кезеңдері", tables_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "1-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "NHANES 2017–2020 және 2021–2023 іріктеу кезеңдері", "Файл жолы": t1["xlsx"], "Бастапқы кесте": t1["csv"], "Сипаттама": "Ересектерді іріктеу, жүктілік пен диализ бойынша алып тастау сандары"})

    f1 = make_selection_flow_figure(flow_df.iloc[:5].copy(), figures_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "1-сурет", "Түрі": "График", "Атауы (қаз.)": "NHANES қатысушыларын іріктеу кезеңдері", "Файл жолы": f1["png"], "Бастапқы кесте": f1["csv"], "Сипаттама": "Іріктеу ағынының салыстырмалы диаграммасы (PNG 300 dpi + SVG)"})

    # Table 2: Targets and method shift (unweighted + survey-weighted)
    def _target_row(label_kk: str, mask17: pd.Series, mask21_harm: pd.Series, mask21_orig: pd.Series) -> dict[str, Any]:
        w17_mec = survey_weighted_proportion(mask17.to_numpy().astype(float), df17["wt_mec"].to_numpy(), df17["sdmvstra"].to_numpy(), df17["sdmvpsu"].to_numpy())
        w21_ph = survey_weighted_proportion(mask21_harm.to_numpy().astype(float), df21["wt_phlebotomy"].to_numpy(), df21["sdmvstra"].to_numpy(), df21["sdmvpsu"].to_numpy())
        w21_mec = survey_weighted_proportion(mask21_harm.to_numpy().astype(float), df21["wt_mec"].to_numpy(), df21["sdmvstra"].to_numpy(), df21["sdmvpsu"].to_numpy())
        n17, p17 = int(mask17.sum()), round(float(mask17.mean() * 100.0), 2)
        n21_h, p21_h = int(mask21_harm.sum()), round(float(mask21_harm.mean() * 100.0), 2)
        n21_o, p21_o = int(mask21_orig.sum()), round(float(mask21_orig.mean() * 100.0), 2)
        return {
            "Көрсеткіш тобы (қаз.)": label_kk,
            "2017–2020 (n)": n17,
            "2017–2020 бастапқы (%)": p17,
            "2017–2020 салм. % (WTMECPRP, 95% CI)": f"{w17_mec['pct']:.2f} ({w17_mec['ci_low']:.2f}–{w17_mec['ci_high']:.2f})",
            "2021–2023 үйлест. (n)": n21_h,
            "2021–2023 үйлестірілген (%)": p21_h,
            "2021–2023 салм. % (WTPH2YR, 95% CI)": f"{w21_ph['pct']:.2f} ({w21_ph['ci_low']:.2f}–{w21_ph['ci_high']:.2f})",
            "2021–2023 салм. % (WTMEC2YR)": f"{w21_mec['pct']:.2f}",
            "2021–2023 түзетусіз (n)": n21_o,
            "2021–2023 түзетусіз (%)": p21_o,
        }

    t2_rows = [
        _target_row("A: eGFR < 60 және/немесе ACR ≥ 30", df17["target_a_signal"] == 1, df21["target_a_signal"] == 1, df21["target_a_orig_urdact"] == 1),
        _target_row("B: Барлық ACR ≥ 30 мг/г", df17["target_b_acr30"] == 1, df21["target_b_acr30"] == 1, df21["target_b_orig_urdact"] == 1),
        _target_row("B-ішкі топ: ACR ≥ 30 (eGFR ≥ 60)", (df17["target_b_acr30"] == 1) & (df17["egfr_ge_60"] == 1), (df21["target_b_acr30"] == 1) & (df21["egfr_ge_60"] == 1), (df21["target_b_orig_urdact"] == 1) & (df21["egfr_ge_60"] == 1)),
        _target_row("B-ішкі топ: ACR 30–300 (eGFR ≥ 60)", (df17["acr_30_300"] == 1) & (df17["egfr_ge_60"] == 1), (df21["acr_30_300"] == 1) & (df21["egfr_ge_60"] == 1), (df21["acr_published_mg_g"] >= 30) & (df21["acr_published_mg_g"] <= 300) & (df21["egfr_ge_60"] == 1)),
        _target_row("B-ішкі топ: ACR > 300 (eGFR ≥ 60)", (df17["acr_gt_300"] == 1) & (df17["egfr_ge_60"] == 1), (df21["acr_gt_300"] == 1) & (df21["egfr_ge_60"] == 1), (df21["acr_published_mg_g"] > 300) & (df21["egfr_ge_60"] == 1)),
        _target_row("Тек eGFR < 60 мл/мин/1,73 м²", df17["egfr_ckdepi_2021"] < 60.0, df21["egfr_ckdepi_2021"] < 60.0, df21["egfr_ckdepi_2021"] < 60.0),
    ]
    target_df = pd.DataFrame(t2_rows)
    t2 = save_table_bundle(target_df, "table_02_targets_and_harmonization_kk", "Мақсатты белгілер", "2-кесте. Скринингтің мақсатты белгілері және әдіс үйлестіру әсері", tables_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "2-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "Мақсатты зертханалық белгілер және әдіс үйлестіру", "Файл жолы": t2["xlsx"], "Бастапқы кесте": t2["csv"], "Сипаттама": "A және B жауаптары, eGFR≥60 ішкі тобы, салмақталған және салмақталмаған бағалау"})

    f3 = make_targets_method_figure(target_df, figures_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "3-сурет", "Түрі": "График", "Атауы (қаз.)": "Мақсатты белгілер жиілігі және әдіс үйлестіру", "Файл жолы": f3["png"], "Бастапқы кесте": f3["csv"], "Сипаттама": "2017–2020 мен 2021–2023 (кері Deming және түзетусіз URDACT) салыстыруы"})

    reclassified_b = int((df21["target_b_acr30"] != df21["target_b_orig_urdact"]).sum())
    reclassified_a = int((df21["target_a_signal"] != df21["target_a_orig_urdact"]).sum())
    key_numbers["targets"] = t2_rows
    key_numbers["reclassified_2021_acr30"] = reclassified_b
    key_numbers["reclassified_2021_target_a"] = reclassified_a

    # Table 3: Missingness across screening feature sets
    feat_labels_kk = {
        "age_years": "Жасы (жыл)",
        "sex_female": "Жынысы (әйел = 1)",
        "bmi_kg_m2": "ДСИ / BMI (кг/м²)",
        "sbp_mean_mmhg": "Орташа САҚ / SBP (мм с.б.)",
        "dbp_mean_mmhg": "Орташа ДАҚ / DBP (мм с.б.)",
        "hgb_g_l": "Гемоглобин (HGB, г/л)",
        "rbc_10e12_l": "Эритроциттер (RBC, 10¹²/л)",
        "wbc_10e9_l": "Лейкоциттер (WBC, 10⁹/л)",
        "plt_10e9_l": "Тромбоциттер (PLT, 10⁹/л)",
        "hct_pct": "Гематокрит (HCT, %)",
        "mcv_fl": "MCV (фл)",
        "mch_pg": "MCH (пг)",
        "rdw_pct": "RDW (%)",
        "hba1c_pct": "HbA1c (%)",
        "glucose_mmol_l": "Сарысу глюкозасы (ммоль/л)",
        "total_chol_mmol_l": "Жалпы холестерин (ммоль/л)",
        "triglycerides_mmol_l": "Триглицеридтер (ммоль/л)",
        "serum_albumin_g_l": "Қан альбумині (г/л)",
    }
    miss_rows = []
    for fset_label, cols in [("Базалық", cfg["feature_sets"]["basic"]), ("ОАК", cfg["feature_sets"]["cbc"][5:]), ("Кеңейтілген", cfg["feature_sets"]["extended"][13:])]:
        for c in cols:
            m17 = int(df17[c].isna().sum())
            m21 = int(df21[c].isna().sum())
            miss_rows.append(
                {
                    "Жиын": fset_label,
                    "Код": c,
                    "Көрсеткіш (қаз.)": feat_labels_kk[c],
                    "2017–2020 бос (n)": m17,
                    "2017–2020 бос үлес (%)": round(m17 / len(df17) * 100.0, 2),
                    "2021–2023 бос (n)": m21,
                    "2021–2023 бос үлес (%)": round(m21 / len(df21) * 100.0, 2),
                }
            )
    miss_df = pd.DataFrame(miss_rows)
    t3 = save_table_bundle(miss_df, "table_03_missingness_nhanes_kk", "Бос мәндер", "3-кесте. Іріктелген NHANES когорталарындағы кіріс көрсеткіштерінің бос мәндері", tables_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "3-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "NHANES кіріс көрсеткіштеріндегі бос мәндер", "Файл жолы": t3["xlsx"], "Бастапқы кесте": t3["csv"], "Сипаттама": "Базалық, ОАК және Кеңейтілген жиындар бойынша бос мәндер аудиті"})

    f2 = make_missingness_figure(miss_df, figures_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "2-сурет", "Түрі": "График", "Атауы (қаз.)": "Деректердегі бос мәндер үлесі", "Файл жолы": f2["png"], "Бастапқы кесте": f2["csv"], "Сипаттама": "Кіріс белгілері бойынша бос мәндер салыстыруы"})

    # Table 4: Baseline characteristics & distributions
    char_cols = list(feat_labels_kk.keys()) + ["egfr_ckdepi_2021", "acr_harmonized_mg_g"]
    char_names = dict(feat_labels_kk)
    char_names["egfr_ckdepi_2021"] = "eGFR CKD-EPI 2021 (мл/мин/1,73 м²)"
    char_names["acr_harmonized_mg_g"] = "Үйлестірілген ACR (мг/г)"
    char_rows = []
    for c in char_cols:
        s17 = df17[c].dropna()
        s21 = df21[c].dropna()
        if c == "sex_female":
            char_rows.append(
                {
                    "Көрсеткіш (қаз.)": char_names[c],
                    "2017–2020 (n)": len(s17),
                    "2017–2020 (Орташа ± SD / %)": f"{s17.mean()*100:.1f}%",
                    "2017–2020 (Медиана [IQR])": "—",
                    "2021–2023 (n)": len(s21),
                    "2021–2023 (Орташа ± SD / %)": f"{s21.mean()*100:.1f}%",
                    "2021–2023 (Медиана [IQR])": "—",
                }
            )
        else:
            char_rows.append(
                {
                    "Көрсеткіш (қаз.)": char_names[c],
                    "2017–2020 (n)": len(s17),
                    "2017–2020 (Орташа ± SD / %)": f"{s17.mean():.2f} ± {s17.std(ddof=1):.2f}",
                    "2017–2020 (Медиана [IQR])": f"{s17.median():.2f} [{s17.quantile(0.25):.2f}–{s17.quantile(0.75):.2f}]",
                    "2021–2023 (n)": len(s21),
                    "2021–2023 (Орташа ± SD / %)": f"{s21.mean():.2f} ± {s21.std(ddof=1):.2f}",
                    "2021–2023 (Медиана [IQR])": f"{s21.median():.2f} [{s21.quantile(0.25):.2f}–{s21.quantile(0.75):.2f}]",
                }
            )
    char_df = pd.DataFrame(char_rows)
    t4 = save_table_bundle(char_df, "table_04_baseline_characteristics_kk", "Бастапқы сипаттама", "4-кесте. NHANES 2017–2020 және 2021–2023 қатысушыларының бастапқы сипаттамасы", tables_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "4-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "NHANES бастапқы клиникалық-зертханалық сипаттамасы", "Файл жолы": t4["xlsx"], "Бастапқы кесте": t4["csv"], "Сипаттама": "Орташа ± SD, медиана [IQR] екі кезең бойынша"})

    f4 = make_distributions_figure(df17, df21, figures_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "4-сурет", "Түрі": "График", "Атауы (қаз.)": "Негізгі талдаулардың таралуы", "Файл жолы": f4["png"], "Бастапқы кесте": f4["csv"], "Сипаттама": "eGFR, ACR (log10), HGB (г/л) және HbA1c (%) таралуы"})

    # Table 5: CV folds balance inside NHANES 2017-2020
    fold_rows = []
    for f_id, grp in splits_df.groupby("cv_fold"):
        fold_rows.append(
            {
                "Фолд": f"Фолд {f_id + 1}" + (" (ішкі бақылау)" if f_id == 0 else ""),
                "Барлығы (n)": len(grp),
                "A жауабы оң (n)": int(grp["target_a_signal"].sum()),
                "A жауабы (%)": round(float(grp["target_a_signal"].mean() * 100.0), 2),
                "B жауабы оң (n)": int(grp["target_b_acr30"].sum()),
                "B жауабы (%)": round(float(grp["target_b_acr30"].mean() * 100.0), 2),
                "ACR≥30 және eGFR≥60 (n)": int(((grp["target_b_acr30"] == 1) & (grp["egfr_ge_60"] == 1)).sum()),
            }
        )
    folds_table_df = pd.DataFrame(fold_rows)
    t5 = save_table_bundle(folds_table_df, "table_05_cv_folds_nhanes_kk", "5-фолдты бөлініс", "5-кесте. NHANES 2017–2020 стратификацияланған 5-фолдты бөлінісі", tables_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "5-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "Стратификацияланған 5-фолдты бөлініс (NHANES 2017–2020)", "Файл жолы": t5["xlsx"], "Бастапқы кесте": t5["csv"], "Сипаттама": "A және B мақсаттары мен eGFR≥60 тобының фолдтар бойынша теңгерімі"})

    # Table 6: CKD-ROUTE audit summary
    route_audit_rows = [
        {"Көрсеткіш (қаз.)": "Барлық пациент саны (бірегей ID)", "Мәні": str(route_info["n_rows"]), "Түсіндірме (қаз.)": "1138 жол, 51 баған; бос ID жоқ"},
        {"Көрсеткіш (қаз.)": "СБА үдеуі (CKD progression = 1)", "Мәні": f"{route_info['n_ckd_progression_all']} ({route_info['n_ckd_progression_all']/1138*100:.1f}%)", "Түсіндірме (қаз.)": "Құрама нәтиже: 50% eGFR төмендеуі немесе RRT (сәйкессіздік = 0)"},
        {"Көрсеткіш (қаз.)": "24 ай ішіндегі бастапқы үдеу", "Мәні": str(route_info["n_prog_within_24m"]), "Түсіндірме (қаз.)": "Бірінші оқиға ретінде 24 айға дейін СБА үдеуі"},
        {"Кезең": "Бәсекелес оқиға", "Көрсеткіш (қаз.)": "Үдеуге дейінгі өлім (death=1, prog=0)", "Мәні": str(route_info["n_first_event_death_before_prog"]), "Түсіндірме (қаз.)": "78 өлімнің 71-і үдеуге дейін, 7-і үдеуден кейін"},
        {"Көрсеткіш (қаз.)": "≥6 ай бақыланғандар (≥6M followed = 1)", "Мәні": f"{route_info['n_ge_6m_followed']} (үдеу={route_info['n_ckd_prog_among_ge_6m']})", "Түсіндірме (қаз.)": "<6 ай тобында (n=202) 54 үдеу оқиғасы бар — болашақ іріктеу ығысуы!"},
        {"Көрсеткіш (қаз.)": "Бақылау ұзақтығы (ай)", "Мәні": f"Медиана {route_info['obs_duration_median']:.0f} [{route_info['obs_duration_min']:.0f}–{route_info['obs_duration_max']:.0f}]", "Түсіндірме (қаз.)": "107 жағдайда прогрессия мерзімі eGFR бақылауынан ұзақ (RRT бақылауы)"},
        {"Көрсеткіш (қаз.)": "BMI / UPCR / dip-stick бос мәндері", "Мәні": f"BMI: {int(route_df['BMI'].isna().sum())}, UPCR: {int(route_df['UPCR'].isna().sum())}, dipstick: {int(route_df['dip-stick proteinuria'].isna().sum())}", "Түсіндірме (қаз.)": "dip-stick = -1 (n=258) — нақты «теріс» санаты, бос емес"},
    ]
    # Clean dict keys consistently
    route_audit_rows = [{k: v for k, v in r.items() if k != "Кезең"} for r in route_audit_rows]
    route_audit_df = pd.DataFrame(route_audit_rows)
    t6 = save_table_bundle(route_audit_df, "table_06_ckd_route_audit_kk", "CKD-ROUTE аудиті", "6-кесте. CKD-ROUTE клиникалық когортасының аудиті (NHANES-пен біріктірілмеген)", tables_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "6-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "CKD-ROUTE когортасының аудиті", "Файл жолы": t6["xlsx"], "Бастапқы кесте": t6["csv"], "Сипаттама": "Оқиғалар, ≥6 ай іріктеу ығысуы, бәсекелес өлім және -1 кодтауы"})

    # Fig 5 source data
    dip_map = {-1.0: "-1 (теріс)", 0.0: "0 (±/із)", 1.0: "1+", 2.0: "2+", 3.0: "3+", 4.0: "4+"}
    dip_counts = route_df["dip-stick proteinuria"].value_counts().sort_index()
    dip_df = pd.DataFrame(
        [{"Коды": int(k), "Санат (қаз.)": dip_map[float(k)], "Пациент саны": int(v)} for k, v in dip_counts.items()]
    )
    stage_rows = []
    for st, grp in route_df.groupby("CKD_stage"):
        stage_rows.append(
            {
                "СБА сатысы": f"G{int(st)}",
                "Барлық пациент": len(grp),
                "СБА үдеуі (CKD prog)": int((grp["first_event_status"] == 1).sum()),
                "Үдеуге дейінгі өлім": int((grp["first_event_status"] == 2).sum()),
            }
        )
    stage_df = pd.DataFrame(stage_rows)
    f5 = make_ckd_route_figure(dip_df, stage_df, figures_dir, dpi=dpi)
    catalog_rows.append({"Нөмірі": "5-сурет", "Түрі": "График", "Атауы (қаз.)": "CKD-ROUTE когортасының бастапқы сипаттамасы", "Файл жолы": f5["png"], "Бастапқы кесте": f5["csv"], "Сипаттама": "Тест-жолақ (-1..4+) кодтауы және СБА сатылары бойынша нәтижелер"})

    # Table 7: Variable dictionary (RU + KK)
    dict_rows = [
        {"Код источника": "RIDAGEYR -> age_years", "Русский смысл": "Возраст при скрининге (ограничен сверху 80)", "Простое казахское название": "Жасы (80 жаста шектелген)", "Единица источника": "годы", "Целевая единица": "годы", "Роль": "Вход: Базовый", "Преобразование": "Без перевода; флаг age_topcoded_80 (>=80)", "Правило пропуска": "Обязателен (>=18)"},
        {"Код источника": "RIAGENDR -> sex_female", "Русский смысл": "Пол (1=мужской, 2=женский)", "Простое казахское название": "Жынысы (әйел = 1)", "Единица источника": "код 1/2", "Целевая единица": "бинарный 0/1", "Роль": "Вход: Базовый", "Преобразование": "1 если RIAGENDR==2, иначе 0", "Правило пропуска": "Обязателен"},
        {"Код источника": "BMXBMI -> bmi_kg_m2", "Русский смысл": "Индекс массы тела", "Простое казахское название": "Дене салмағының индексі (ДСИ)", "Единица источника": "кг/м²", "Целевая единица": "кг/м²", "Роль": "Вход: Базовый", "Преобразование": "Без перевода", "Правило пропуска": "Медиана внутри обучающего фолда"},
        {"Код источника": "BPXOSY1..3 -> sbp_mean_mmhg", "Русский смысл": "Среднее систолическое АД (осциллометрия)", "Простое казахское название": "Орташа систолалық қан қысымы", "Единица источника": "мм рт. ст.", "Целевая единица": "мм рт. ст.", "Роль": "Вход: Базовый", "Преобразование": "Среднее доступных 1–3 измерений", "Правило пропуска": "Медиана внутри обучающего фолда"},
        {"Код источника": "BPXODI1..3 -> dbp_mean_mmhg", "Русский смысл": "Среднее диастолическое АД (осциллометрия)", "Простое казахское название": "Орташа диастолалық қан қысымы", "Единица источника": "мм рт. ст.", "Целевая единица": "мм рт. ст.", "Роль": "Вход: Базовый", "Преобразование": "Среднее доступных 1–3 измерений", "Правило пропуска": "Медиана внутри обучающего фолда"},
        {"Код источника": "LBXHGB -> hgb_g_l", "Русский смысл": "Гемоглобин крови", "Простое казахское название": "Гемоглобин", "Единица источника": "г/дл", "Целевая единица": "г/л", "Роль": "Вход: ОАК", "Преобразование": "LBXHGB * 10.0", "Правило пропуска": "Обязателен для ОАК-модели / медиана в CV"},
        {"Код источника": "LBXRBCSI -> rbc_10e12_l", "Русский смысл": "Эритроциты", "Простое казахское название": "Эритроциттер саны", "Единица источника": "млн/мкл", "Целевая единица": "10^12/л", "Роль": "Вход: ОАК", "Преобразование": "1:1 (млн/мкл = 10^12/л)", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXWBCSI -> wbc_10e9_l", "Русский смысл": "Лейкоциты", "Простое казахское название": "Лейкоциттер саны", "Единица источника": "тыс/мкл", "Целевая единица": "10^9/л", "Роль": "Вход: ОАК", "Преобразование": "1:1 (тыс/мкл = 10^9/л)", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXPLTSI -> plt_10e9_l", "Русский смысл": "Тромбоциты", "Простое казахское название": "Тромбоциттер саны", "Единица источника": "тыс/мкл", "Целевая единица": "10^9/л", "Роль": "Вход: ОАК", "Преобразование": "1:1 (тыс/мкл = 10^9/л)", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXHCT -> hct_pct", "Русский смысл": "Гематокрит", "Простое казахское название": "Гематокрит", "Единица источника": "%", "Целевая единица": "%", "Роль": "Вход: ОАК", "Преобразование": "Без перевода", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXMCVSI -> mcv_fl", "Русский смысл": "Средний объём эритроцита (MCV)", "Простое казахское название": "Эритроциттердің орташа көлемі (MCV)", "Единица источника": "фл", "Целевая единица": "фл", "Роль": "Вход: ОАК", "Преобразование": "Без перевода", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXMCHSI -> mch_pg", "Русский смысл": "Среднее содержание HGB в эритроците (MCH)", "Простое казахское название": "Эритроциттегі орташа гемоглобин (MCH)", "Единица источника": "пг", "Целевая единица": "пг", "Роль": "Вход: ОАК", "Преобразование": "Без перевода", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXRDW -> rdw_pct", "Русский смысл": "Ширина распределения эритроцитов (RDW)", "Простое казахское название": "Эритроциттердің таралу ені (RDW)", "Единица источника": "%", "Целевая единица": "%", "Роль": "Вход: ОАК", "Преобразование": "Без перевода", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXGH -> hba1c_pct", "Русский смысл": "Гликированный гемоглобин HbA1c", "Простое казахское название": "Гликирленген гемоглобин (HbA1c)", "Единица источника": "%", "Целевая единица": "%", "Роль": "Вход: Расширенный", "Преобразование": "Без перевода", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXSGL -> glucose_mmol_l", "Русский смысл": "Глюкоза сыворотки (расчёт из мг/дл из-за округления LBDSGLSI в 2021–2023)", "Простое казахское название": "Қан сарысуындағы глюкоза", "Единица источника": "мг/дл", "Целевая единица": "ммоль/л", "Роль": "Вход: Расширенный", "Преобразование": "LBXSGL * 0.05551", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXSCH -> total_chol_mmol_l", "Русский смысл": "Общий холестерин сыворотки", "Простое казахское название": "Жалпы холестерин", "Единица источника": "мг/дл", "Целевая единица": "ммоль/л", "Роль": "Вход: Расширенный", "Преобразование": "LBXSCH * 0.02586", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXSTR -> triglycerides_mmol_l", "Русский смысл": "Триглицериды сыворотки", "Простое казахское название": "Триглицеридтер", "Единица источника": "мг/дл", "Целевая единица": "ммоль/л", "Роль": "Вход: Расширенный", "Преобразование": "LBXSTR * 0.01129", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXSAL -> serum_albumin_g_l", "Русский смысл": "Альбумин сыворотки (НЕ альбумин мочи)", "Простое казахское название": "Қан сарысуының альбумині", "Единица источника": "г/дл", "Целевая единица": "г/л", "Роль": "Вход: Расширенный", "Преобразование": "LBXSAL * 10.0", "Правило пропуска": "Медиана внутри фолда"},
        {"Код источника": "LBXSCR -> egfr_ckdepi_2021", "Русский смысл": "Креатинин сыворотки и eGFR CKD-EPI 2021 без расового коэффициента", "Простое казахское название": "eGFR (CKD-EPI 2021)", "Единица источника": "мг/дл", "Целевая единица": "мл/мин/1,73 м²", "Роль": "Только для метки (ЗАПРЕЩЁН во входах)", "Преобразование": "Формула CKD-EPI 2021", "Правило пропуска": "Обязателен для выборки"},
        {"Код источника": "URXUMA, URXUCR, URDACT -> acr_harmonized_mg_g", "Русский смысл": "Альбумин-креатининовое соотношение мочи (ACR) с обратной гармонизацией CDC 2021->2017", "Простое казахское название": "Зәрдегі альбумин/креатинин (ACR)", "Единица источника": "мг/г", "Целевая единица": "мг/г", "Роль": "Только для метки (ЗАПРЕЩЁН во входах)", "Преобразование": "2021: (-1.643+1.189*URXUMA)/URXUCR*100 (с порогом LLOD 0.2121)", "Правило пропуска": "Обязателен для выборки"},
        {"Код источника": "RIDEXPRG, KIQ025", "Русский смысл": "Беременность при осмотре и диализ за 12 мес", "Простое казахское название": "Жүктілік және диализ (алып тастау)", "Единица источника": "коды 1/2/3", "Целевая единица": "бинарный 0/1", "Роль": "Критерий исключения", "Преобразование": "Исключать код 1", "Правило пропуска": "Пропуск не считается кодом 1"},
        {"Код источника": "KIQ022, DIQ010, BPQ020", "Русский смысл": "Самоотчёт о болезнях почек, диабете, гипертонии", "Простое казахское название": "Анамнез (салыстыру/ішкі топтар)", "Единица источника": "коды 1/2/9", "Целевая единица": "бинарный 0/1", "Роль": "Подгруппы/сравнение (KIQ022 запрещён во входах)", "Преобразование": "1 если код == 1", "Правило пропуска": "Учитывать как отсутствие ответа 1"},
        {"Код источника": "WTMECPRP, WTMEC2YR, WTPH2YR, SDMVSTRA, SDMVPSU", "Русский смысл": "Выборочные веса и дизайн NHANES", "Простое казахское название": "Таңдама салмақтары мен страталар", "Единица источника": "веса/ID", "Целевая единица": "веса/ID", "Роль": "Только для взвешенных оценок", "Преобразование": "Без изменений (НЕ предиктор)", "Правило пропуска": "WTPH2YR в 2021–2023 для крови"},
        {"Код источника": "CKD-ROUTE: dip-stick proteinuria (-1..4)", "Русский смысл": "Полуколичественный белок мочи в CKD-ROUTE (-1=отриц., 0=следы, 1..4=1+..4+)", "Простое казахское название": "Зәр ақуызы (тест-жолақ, CKD-ROUTE)", "Единица источника": "категория -1..4", "Целевая единица": "категория -1..4", "Роль": "Вход модуля прогрессирования", "Преобразование": "-1 сохраняется как категория", "Правило пропуска": "Отдельно для 16 пропусков"},
        {"Код источника": "CKD-ROUTE: CKD progression, death, duration", "Русский смысл": "Прогрессирование ХБП (>50% eGFR или диализ) и конкурирующая смерть", "Простое казахское название": "СБА үдеуі және бәсекелес өлім", "Единица источника": "0/1, мес.", "Целевая единица": "0/1/2, мес.", "Роль": "Только исход модуля прогрессирования", "Преобразование": "first_event_status (1=прогр., 2=смерть до прогр., 0=ценз.)", "Правило пропуска": "Пропусков нет (n=1138)"},
    ]
    dict_df = pd.DataFrame(dict_rows)
    t7 = save_table_bundle(dict_df, "table_07_variable_dictionary_ru_kk", "Айнымалылар сөздігі", "7-кесте. Зерттеу айнымалыларының сөздігі (RU + KK)", tables_dir, dpi=dpi, max_rows_per_page=14)
    catalog_rows.append({"Нөмірі": "7-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "Айнымалылар сөздігі (RU + KK)", "Файл жолы": t7["xlsx"], "Бастапқы кесте": t7["csv"], "Сипаттама": "Бастапқы код, орысша мағына, қазақша атау, өлшем бірліктері, рөлі және бос мән ережесі"})

    # Table 8: Unified catalog of tables and figures
    catalog_df = pd.DataFrame(catalog_rows)
    t8 = save_table_bundle(catalog_df, "table_08_catalog_tables_figures_kk", "Кестелер мен суреттер", "8-кесте. 1-кезеңнің кестелері мен суреттерінің бірыңғай каталогы", tables_dir, dpi=dpi)

    # Re-append catalog itself to the returned metadata list for JSON summary
    catalog_rows.append({"Нөмірі": "8-кесте", "Түрі": "Кесте", "Атауы (қаз.)": "Кестелер мен суреттердің бірыңғай каталогы", "Файл жолы": t8["xlsx"], "Бастапқы кесте": t8["csv"], "Сипаттама": "1-кезеңде жасалған барлық кестелер мен графиктер тізімі"})

    return catalog_rows, key_numbers


def write_docs_and_status(
    cfg: dict[str, Any],
    root: Path,
    manifest_df: pd.DataFrame,
    audit17: dict[str, Any],
    audit21: dict[str, Any],
    route_info: dict[str, Any],
    checks: list[dict[str, str]],
    catalog_rows: list[dict[str, Any]],
    key_numbers: dict[str, Any],
    log_path: Path,
    runtime_sec: float,
) -> None:
    """Write Stage 1 Russian report, README_START_HERE_RU.md, stage_status.json, and TO_SEND_STAGE_01.zip."""
    reports_dir = root / cfg["paths"]["reports_dir"]
    outputs_dir = root / cfg["paths"]["outputs_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Report in Russian
    t_rows_md = "\n".join(
        f"| {r['Көрсеткіш тобы (қаз.)']} | {r['2017–2020 (n)']} ({r['2017–2020 бастапқы (%)']}%) | {r['2017–2020 салм. % (WTMECPRP, 95% CI)']} | {r['2021–2023 үйлест. (n)']} ({r['2021–2023 үйлестірілген (%)']}%) | {r['2021–2023 салм. % (WTPH2YR, 95% CI)']} | {r['2021–2023 түзетусіз (n)']} ({r['2021–2023 түзетусіз (%)']}%) |"
        for r in key_numbers["targets"]
    )
    checks_md = "\n".join(f"- **{c['check']}**: `{c['status']}` — {c['detail']}" for c in checks)

    report_text = f"""# Отчёт по Этапу 1: Установка, аудит, гармонизация и подготовка данных

**Проект:** {cfg['project']['name']}  
**Дата запуска (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}  
**Случайное состояние (`random_state`):** {cfg['project']['random_state']}  

## 1. Проверка и учёт исходных файлов
Все 41 исходный файл проверены в `data/raw` (20 файлов NHANES 2017–2020, 20 файлов NHANES 2021–2023, 1 файл CKD-ROUTE). Существующие валидные файлы переиспользованы без повторного скачивания.
- CKD-ROUTE `ROUTE_proteinuria_dataset.xlsx`: размер `{manifest_df.loc[manifest_df['dataset_group']=='ckd_route', 'size_bytes'].iloc[0]}` байт, MD5 `{manifest_df.loc[manifest_df['dataset_group']=='ckd_route', 'md5'].iloc[0]}`, SHA-256 `{manifest_df.loc[manifest_df['dataset_group']=='ckd_route', 'sha256'].iloc[0]}`.

## 2. Методические находки при аудите кодбуков и данных
1. **Смена метода альбумина мочи в 2021–2023 (`ALB_CR_L.htm` vs `ALB_CR_L.xpt`):**
   - В 2017–2020 применялся флуоресцентный иммуноанализ (FIA, LLOD `0.30` мкг/мл, заполнение ниже LLOD `0.21` мкг/мл). В 2021–2023 применён метод LC-MS/MS.
   - При аудите выявлено расхождение в документации `ALB_CR_L.htm`: в таблице HTML указано `LLOD 0.02 mg/L`, однако фактически в `ALB_CR_L.xpt` все `488` строк с `URDUMALC == 1` имеют заполнение `0.21`, а минимальное обнаруженное значение при `URDUMALC == 0` равно `3.0` мкг/мл.
   - Зафиксированный основной протокол согласования: **обратная регрессия Деминга CDC** (`URXUMA_old = -1.643 + 1.189 * URXUMA_new`) для приведения 2021–2023 к шкале FIA 2017–2020; для `URDUMALC == 1` и значений ниже допустимой области формулы сохраняется заполнение `0.30 / sqrt(2) = 0.2121` мкг/мл (поскольку при `URXUMA >= 3.0` формула строго положительна `>= 1.924`). Нескорректированный опубликованный `URDACT` сохранён для обязательного парного анализа устойчивости (`{key_numbers['reclassified_2021_acr30']}` участников в 2021–2023 меняют статус `ACR >= 30`, `{key_numbers['reclassified_2021_target_a']}` — статус ответа A).
2. **Согласованность `URDACT` и единицы биохимии:**
   - Расхождение между опубликованным `URDACT` и `round(URXUMA / URXUCR * 100, 2)` не превышает `{audit17['max_urdact_recalc_diff']:.2f}` мг/г в 2017–2020 и `{audit21['max_urdact_recalc_diff']:.2f}` мг/г в 2021–2023 (округление до 2 знаков).
   - **Важная находка в `BIOPRO_L.xpt` (2021–2023):** столбец `LBDSGLSI` (глюкоза в ммоль/л) округлён CDC до целых чисел (`5.0, 6.0, 7.0...`), тогда как в 2017–2020 (`P_BIOPRO.xpt`) имеет 2 знака после запятой. Чтобы избежать потери точности и искусственного сдвига между периодами, для `glucose_mmol_l`, `total_chol_mmol_l`, `triglycerides_mmol_l` и `serum_albumin_g_l` выполняется прямой перевод из высокоточных исходных столбцов (`LBXSGL * 0.05551`, `LBXSCH * 0.02586`, `LBXSTR * 0.01129`, `LBXSAL * 10.0`, `LBXHGB * 10.0`) в обоих периодах.
3. **Выборочные веса NHANES:**
   - В 2017–2020 используется экзаменационный вес `WTMECPRP`. В 2021–2023 для лабораторных файлов крови (`CBC_L`, `BIOPRO_L`, `GHB_L`) CDC ввёл флеботомический вес `WTPH2YR`. В таблице 2 взвешенные оценки для 2021–2023 приведены по `WTPH2YR` (с 95% ДИ через `SDMVSTRA`/`SDMVPSU`) и отдельно показаны по `WTMEC2YR`.
4. **Верхнее кодирование возраста:** `RIDAGEYR` ограничен сверху значением `80` лет (`n={audit17['n_age_topcoded_80_eligible']}` в 2017–2020 и `n={audit21['n_age_topcoded_80_eligible']}` в 2021–2023). Флаг `age_topcoded_80` сохранён для проверки устойчивости в Этапах 2–3.

## 3. Схема отбора и целевые ответы (NHANES)
- До исключений (взрослые ≥18 с `LBXSCR` и `URDACT`): 2017–2020 `n={audit17['n_adults_with_scr_acr']}` (с ОАК-8: `{audit17['n_adults_with_scr_acr_and_cbc8_pre_excl']}`), 2021–2023 `n={audit21['n_adults_with_scr_acr']}` (с ОАК-8: `{audit21['n_adults_with_scr_acr_and_cbc8_pre_excl']}`) — полное совпадение с ориентирами ТЗ.
- После исключения беременности (`RIDEXPRG == 1`: `{audit17['n_excluded_pregnant']}` и `{audit21['n_excluded_pregnant']}`) и диализа за 12 мес (`KIQ025 == 1`: `{audit17['n_excluded_dialysis_after_preg']}` и `{audit21['n_excluded_dialysis_after_preg']}`): итоговые выборки **`n={audit17['n_eligible_final']}`** (2017–2020, разработка) и **`n={audit21['n_eligible_final']}`** (2021–2023, закрытая отложенная проверка).

| Группа | 2017–2020 n (%) | 2017–2020 взв. % (95% ДИ) | 2021–2023 гармониз. n (%) | 2021–2023 взв. % WTPH2YR (95% ДИ) | 2021–2023 без поправки n (%) |
|---|---:|---:|---:|---:|---:|
{t_rows_md}

## 4. Зафиксированные наборы входов, разбиения и защита от утечки
- **Базовый (5 признаков):** `age_years`, `sex_female`, `bmi_kg_m2`, `sbp_mean_mmhg`, `dbp_mean_mmhg`.
- **ОАК (13 признаков):** Базовый + `hgb_g_l`, `rbc_10e12_l`, `wbc_10e9_l`, `plt_10e9_l`, `hct_pct`, `mcv_fl`, `mch_pg`, `rdw_pct`.
- **Расширенный (18 признаков):** ОАК + `hba1c_pct`, `glucose_mmol_l`, `total_chol_mmol_l`, `triglycerides_mmol_l`, `serum_albumin_g_l`.
- Запрещены во входах: креатинин крови, eGFR, ACR, альбумин/креатинин мочи, мочевина/BUN, `KIQ022`, `SEQN`, веса, страты, PSU.
- Импутация пропусков на Этапе 1 **не выполнялась**, чтобы не допустить утечки до обучения моделей внутри 5 стратифицированных фолдов (`splits/nhanes_2017_2020_folds.csv`).
- **Основной критерий выбора моделей (зафиксирован до обучения):** `PR-AUC (Average Precision)`; рабочие сценарии направлений: `10%` и `20%` обследуемых и режим высокой чувствительности (`≥ 0.85`), фиксируемые строго на данных 2017–2020.

## 5. Аудит CKD-ROUTE (отдельный модуль прогрессирования)
- Файл содержит `{route_info['n_rows']}` уникальных пациентов и `{route_info['n_cols']}` столбцов. С NHANES не объединяется.
- Поле `dip-stick proteinuria = -1` (`n={route_info['dipstick_minus1_proteinuria_0_count']}`) и `0` (`n={route_info['dipstick_0_proteinuria_0_count']}`) оба соответствуют `proteinuria = 0` — это реальная категория («отрицательно»), а не пропуск (пропусков всего 16).
- Композитный исход `CKD progression` (`n={route_info['n_ckd_progression_all']}`) полностью согласован с `(50%eGFR_reached | RRT)` (0 расхождений). При учёте конкурирующей смерти первым событием являются `{route_info['n_first_event_progression']}` прогрессирований (`{route_info['n_prog_within_24m']}` в пределах 24 мес) и `{route_info['n_first_event_death_before_prog']}` смертей до прогрессирования.
- Важное методическое ограничение: фильтр `≥6M followed == 1` (`n={route_info['n_ge_6m_followed']}`) отсекает `202` пациента, среди которых зафиксировано `{route_info['n_ckd_prog_among_lt_6m']}` событий прогрессирования (ранний диализ/снижение eGFR) — поэтому этот фильтр нельзя использовать как автоматический критерий отбора с исходной точки наблюдения.

## 6. Автоматические проверки
{checks_md}
"""
    (reports_dir / "stage_01_report_ru.md").write_text(report_text, encoding="utf-8")

    # README_START_HERE_RU.md
    readme_text = """# Suzgi AI / NephroPredict — Инструкция запуска (Этап 1)

## 1. Структура проекта `D:\\ga_suzgi`
- `configs/stage_01.yaml` — конфигурация Этапа 1 (источники, пороги, наборы признаков, параметры графиков).
- `src/stage_01_audit_prep.py` — основной скрипт проверки/загрузки, аудита, гармонизации и подготовки данных.
- `src/stage_01_plots_tables.py` — генератор таблиц (XLSX, CSV, PNG) и графиков (PNG ≥300 dpi, SVG) на казахском языке.
- `run_stage_01.bat` — пакетный файл для воспроизводимого запуска Этапа 1 в `.venv`.
- `data/raw/` — исходные неизменяемые файлы NHANES 2017–2020, NHANES 2021–2023 и CKD-ROUTE (с кодбуками `.htm`).
- `data/processed/` — подготовленные таблицы без утечки и без предварительной импутации.
- `splits/` — зафиксированные 5-фолдовые стратифицированные разбиения внутри NHANES 2017–2020.
- `tables_kk/` — научные таблицы на казахском языке (XLSX, UTF-8 CSV, PNG) и единый каталог.
- `figures_kk/` — графики на казахском языке (PNG 300 dpi, SVG и исходные таблицы CSV/XLSX).
- `reports/` — методический отчёт этапа (`stage_01_report_ru.md`).
- `logs/` — диагностические журналы запусков.
- `feedback/` — компактный архив `TO_SEND_STAGE_01.zip` для проверки этапа.

## 2. Ручная инструкция на случай отсутствия исходных файлов
Если автоматическое скачивание недоступно:
1. **NHANES 2017–2020:** откройте `https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-2020` и скачайте `.xpt` + `.htm` для `P_DEMO`, `P_CBC`, `P_BIOPRO`, `P_ALB_CR`, `P_BPXO`, `P_BMX`, `P_GHB`, `P_DIQ`, `P_BPQ`, `P_KIQ_U` в папку `D:\\ga_suzgi\\data\\raw\\nhanes_2017_2020\\`.
2. **NHANES 2021–2023:** откройте `https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023` и скачайте `.xpt` + `.htm` для `DEMO_L`, `CBC_L`, `BIOPRO_L`, `ALB_CR_L`, `BPXO_L`, `BMX_L`, `GHB_L`, `DIQ_L`, `BPQ_L`, `KIQ_U_L` в папку `D:\\ga_suzgi\\data\\raw\\nhanes_2021_2023\\`.
3. **CKD-ROUTE:** откройте `https://datadryad.org/dataset/doi:10.5061/dryad.kq23s`, скачайте архив данных и распакуйте `ROUTE_proteinuria_dataset.xlsx` в папку `D:\\ga_suzgi\\data\\raw\\ckd_route\\`.

## 3. Как воспроизводимо запустить Этап 1
В папке `D:\\ga_suzgi` выполните:
```bat
run_stage_01.bat
```
или напрямую через `.venv`:
```bat
.venv\\Scripts\\python.exe src\\stage_01_audit_prep.py --config configs\\stage_01.yaml
```

## 4. Признаки успешного завершения
- Скрипт завершился с кодом `0` и вывел сообщение о сборке `feedback/TO_SEND_STAGE_01.zip`.
- В `stage_status.json` поле `"status"` равно `"completed"`.
- Все 7 автоматических проверок имеют статус `"PASS"`.
- Созданы `tables_kk/table_01..08`, `figures_kk/fig_01..05`, `reports/stage_01_report_ru.md` и `feedback/TO_SEND_STAGE_01.zip`.
"""
    (root / "README_START_HERE_RU.md").write_text(readme_text, encoding="utf-8")

    # stage_status.json
    libs = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyreadstat": pyreadstat.__version__,
        "openpyxl": openpyxl.__version__,
        "requests": requests.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
        "tqdm": tqdm.__version__,
        "joblib": joblib.__version__,
        "pyyaml": yaml.__version__,
    }
    status_payload = {
        "project": cfg["project"]["name"],
        "stage": 1,
        "status": "completed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(runtime_sec, 2),
        "random_state": cfg["project"]["random_state"],
        "environment": {
            "os": platform.platform(),
            "cpu_count_logical": os.cpu_count(),
            "libraries": libs,
        },
        "completed_steps": [
            "raw_files_verified",
            "nhanes_2017_2020_prepared",
            "nhanes_2021_2023_audited_closed",
            "ckd_route_audited_separate",
            "cv_splits_locked",
            "automated_checks_passed",
            "tables_and_figures_kk_generated",
            "feedback_zip_built",
        ],
        "automated_checks": checks,
        "key_counts": {
            "nhanes_2017_2020_eligible": audit17["n_eligible_final"],
            "nhanes_2021_2023_eligible": audit21["n_eligible_final"],
            "ckd_route_rows": route_info["n_rows"],
            "ckd_route_progression": route_info["n_ckd_progression_all"],
        },
        "outputs": {
            "processed_nhanes_dev": "data/processed/nhanes_2017_2020_prepared.csv",
            "processed_nhanes_delayed": "data/processed/nhanes_2021_2023_prepared.csv",
            "processed_ckd_route": "data/processed/ckd_route_audited.csv",
            "splits": "splits/nhanes_2017_2020_folds.csv",
            "manifest": "outputs/stage_01/raw_files_manifest.csv",
            "report": "reports/stage_01_report_ru.md",
            "catalog": "tables_kk/table_08_catalog_tables_figures_kk.xlsx",
            "feedback_zip": cfg["paths"]["feedback_zip"],
            "latest_log": str(log_path.relative_to(root)).replace("\\", "/"),
        },
        "error": None,
    }
    (root / cfg["paths"]["status_json"]).write_text(json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Package compact feedback/TO_SEND_STAGE_01.zip (NO .venv, NO data/raw)
    zip_out = root / cfg["paths"]["feedback_zip"]
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    include_globs = [
        "configs/stage_01.yaml",
        "requirements.txt",
        "README_START_HERE_RU.md",
        "run_stage_01.bat",
        "stage_status.json",
        "src/*.py",
        "reports/stage_01_report_ru.md",
        "outputs/stage_01/*",
        "splits/nhanes_2017_2020_folds.csv",
        "tables_kk/*",
        "figures_kk/*.png",
        "figures_kk/*_data.csv",
        "logs/stage_01_latest.log",
    ]
    packed_files: list[str] = []
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pattern in include_globs:
            for p in sorted(root.glob(pattern)):
                if p.is_file():
                    rel = str(p.relative_to(root)).replace("\\", "/")
                    zf.write(p, arcname=rel)
                    packed_files.append(rel)
        zf.writestr("ARCHIVE_FILE_LIST.txt", "\n".join(packed_files))


def main() -> int:
    parser = argparse.ArgumentParser(description="Suzgi AI Stage 1: Audit and Data Preparation")
    parser.add_argument("--config", type=str, default="configs/stage_01.yaml", help="Path to stage_01.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg_path = (root / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger, log_path = setup_logging(root / cfg["paths"]["logs_dir"])
    t0 = time.perf_counter()

    try:
        for d_key in ["processed_dir", "splits_dir", "models_dir", "outputs_dir", "figures_dir", "tables_dir", "reports_dir", "feedback_dir"]:
            (root / cfg["paths"][d_key]).mkdir(parents=True, exist_ok=True)

        logger.info("=== Suzgi AI Stage 1 started (root=%s) ===", root)
        manifest_df = verify_and_prepare_raw_files(cfg, root, logger)

        out_dir = root / cfg["paths"]["outputs_dir"]
        manifest_df.to_csv(out_dir / "raw_files_manifest.csv", index=False, encoding="utf-8-sig")
        manifest_df.to_json(out_dir / "raw_files_manifest.json", orient="records", force_ascii=False, indent=2)

        df17, audit17 = load_and_harmonize_nhanes("nhanes_2017_2020", cfg, root, logger)
        df21, audit21 = load_and_harmonize_nhanes("nhanes_2021_2023", cfg, root, logger)

        splits_df = create_dev_splits(df17, int(cfg["project"]["n_folds"]), int(cfg["project"]["random_state"]), logger)
        df17 = df17.merge(splits_df[["SEQN", "cv_fold", "is_dev_holdout", "strat_label"]], on="SEQN", how="left", validate="one_to_one")

        route_df, route_info = audit_ckd_route(cfg, root, logger)
        checks = run_automated_checks(cfg, df17, df21, splits_df, route_df, logger)

        proc_dir = root / cfg["paths"]["processed_dir"]
        df17.to_csv(proc_dir / "nhanes_2017_2020_prepared.csv", index=False, encoding="utf-8-sig")
        df21.to_csv(proc_dir / "nhanes_2021_2023_prepared.csv", index=False, encoding="utf-8-sig")
        route_df.to_csv(proc_dir / "ckd_route_audited.csv", index=False, encoding="utf-8-sig")
        splits_df.to_csv(root / cfg["paths"]["splits_dir"] / "nhanes_2017_2020_folds.csv", index=False, encoding="utf-8-sig")

        catalog_rows, key_numbers = build_tables_and_figures(cfg, root, df17, df21, audit17, audit21, splits_df, route_df, route_info)

        protocol_locked = {
            "protocol": cfg["protocol"],
            "feature_sets": cfg["feature_sets"],
            "forbidden_screening_predictors": cfg["forbidden_screening_predictors"],
            "audit_2017_2020": audit17,
            "audit_2021_2023": audit21,
            "audit_ckd_route": route_info,
            "automated_checks": checks,
        }
        (out_dir / "protocol_locked.json").write_text(json.dumps(protocol_locked, ensure_ascii=False, indent=2), encoding="utf-8")

        runtime_sec = time.perf_counter() - t0
        write_docs_and_status(cfg, root, manifest_df, audit17, audit21, route_info, checks, catalog_rows, key_numbers, log_path, runtime_sec)
        logger.info("=== Suzgi AI Stage 1 COMPLETED in %.2fs ===", runtime_sec)
        return 0
    except Exception as exc:
        logger.error("Stage 1 failed: %s\n%s", exc, traceback.format_exc())
        err_status = {
            "project": cfg["project"]["name"],
            "stage": 1,
            "status": "failed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
            "latest_log": str(log_path.relative_to(root)).replace("\\", "/"),
        }
        (root / cfg["paths"]["status_json"]).write_text(json.dumps(err_status, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
