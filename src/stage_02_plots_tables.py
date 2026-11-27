"""Kazakh-language publication figures and tables for Stage 2 model comparison, calibration, and SHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from stage_01_plots_tables import configure_matplotlib, save_plot_bundle, save_table_bundle


FEATURE_NAMES_KK = {
    "age_years": "Жасы (жыл)",
    "sex_female": "Жынысы (әйел)",
    "bmi_kg_m2": "ДСИ / BMI",
    "sbp_mean_mmhg": "САҚ / SBP",
    "dbp_mean_mmhg": "ДАҚ / DBP",
    "hgb_g_l": "Гемоглобин (HGB)",
    "rbc_10e12_l": "Эритроциттер (RBC)",
    "wbc_10e9_l": "Лейкоциттер (WBC)",
    "plt_10e9_l": "Тромбоциттер (PLT)",
    "hct_pct": "Гематокрит (HCT)",
    "mcv_fl": "MCV",
    "mch_pg": "MCH",
    "rdw_pct": "RDW",
    "hba1c_pct": "HbA1c (%)",
    "glucose_mmol_l": "Глюкоза (ммоль/л)",
    "total_chol_mmol_l": "Холестерин",
    "triglycerides_mmol_l": "Триглицеридтер",
    "serum_albumin_g_l": "Қан альбумині",
}


def make_model_comparison_figure(
    bench_df: pd.DataFrame,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 6: Compare PR-AUC across all 12 algorithms and 3 feature sets for Target A & B."""
    configure_matplotlib("DejaVu Sans", dpi=dpi)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4), sharey=True)

    fset_order = ["basic", "cbc", "extended"]
    fset_labels = {"basic": "Базалық", "cbc": "ОАК", "extended": "Кеңейтілген"}
    fset_colors = {"basic": "#94A3B8", "cbc": "#2563EB", "extended": "#0F766E"}

    # Order models by mean PR-AUC on Extended Target A
    sub_ord = bench_df[(bench_df["target"] == "target_a_signal") & (bench_df["feature_set"] == "extended") & (bench_df["phase"] == "benchmark")]
    model_order = sub_ord.sort_values("pr_auc", ascending=True)["model"].tolist()
    y = np.arange(len(model_order))
    h = 0.26

    for ax, (t_key, t_title) in zip(
        axes,
        [
            ("target_a_signal", "A мақсаты: eGFR < 60 және/немесе ACR ≥ 30"),
            ("target_b_acr30", "B мақсаты: Альбуминурия (ACR ≥ 30 мг/г)"),
        ],
    ):
        sub_t = bench_df[(bench_df["target"] == t_key) & (bench_df["phase"] == "benchmark")]
        for idx, fs in enumerate(fset_order):
            vals = []
            for m in model_order:
                row = sub_t[(sub_t["feature_set"] == fs) & (sub_t["model"] == m)]
                vals.append(float(row["pr_auc"].iloc[0]) if len(row) else np.nan)
            offset = (idx - 1) * h
            bars = ax.barh(y + offset, vals, height=h, color=fset_colors[fs], label=fset_labels[fs])
            if fs == "extended":
                for bar in bars:
                    w = bar.get_width()
                    if not np.isnan(w):
                        ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.5, color="#0F172A")

        ax.set_yticks(y)
        ax.set_yticklabels(model_order, fontsize=8.8)
        ax.set_xlabel("PR-AUC (OOF, 5-фолдты тексеру)", fontsize=9.5)
        ax.set_title(t_title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(0.0, max(sub_t["pr_auc"].max() * 1.18, 0.55))
        ax.grid(axis="x", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle("Модельдерді салыстыру: PR-AUC (NHANES 2017–2020, n = 8 019)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    src_df = bench_df[bench_df["phase"] == "benchmark"][
        ["target", "feature_set", "model", "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "roc_auc", "brier_score", "log_loss"]
    ].copy()
    return save_plot_bundle(
        fig,
        src_df,
        "fig_06_model_comparison_pr_roc_kk",
        "Модельдерді салыстыру",
        "Жеке модельдердің PR-AUC және ROC-AUC салыстыруы",
        figures_dir,
        dpi=dpi,
    )


def make_roc_pr_curves_figure(
    df_dev: pd.DataFrame,
    curve_specs: list[dict[str, Any]],
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 7: OOF ROC and PR curves for selected top candidates across feature sets."""
    configure_matplotlib("DejaVu Sans", dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8))
    colors = ["#64748B", "#2563EB", "#0F766E", "#D97706", "#DC2626"]
    source_rows = []

    for row_idx, (t_key, t_title) in enumerate(
        [
            ("target_a_signal", "A: Жалпы зертханалық белгі"),
            ("target_b_acr30", "B: Альбуминурия (ACR ≥ 30)"),
        ]
    ):
        y_true = df_dev[t_key].to_numpy().astype(int)
        prev = float(y_true.mean())
        ax_roc = axes[row_idx, 0]
        ax_pr = axes[row_idx, 1]

        specs_t = [s for s in curve_specs if s["target"] == t_key]
        for idx, sp in enumerate(specs_t):
            col = colors[idx % len(colors)]
            p = sp["oof_prob"]
            fpr, tpr, _ = roc_curve(y_true, p)
            prec, rec, _ = precision_recall_curve(y_true, p)
            roc_v = roc_auc_score(y_true, p)
            pr_v = average_precision_score(y_true, p)
            lbl_roc = f"{sp['label_kk']} (ROC={roc_v:.3f})"
            lbl_pr = f"{sp['label_kk']} (PR={pr_v:.3f})"
            ax_roc.plot(fpr, tpr, color=col, linewidth=1.8, label=lbl_roc)
            ax_pr.plot(rec, prec, color=col, linewidth=1.8, label=lbl_pr)

            # Downsample points cleanly for CSV export
            idx_grid = np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int)
            for k in idx_grid:
                source_rows.append({"Мақсат": t_key, "Үлгі": sp["label_kk"], "Қисық": "ROC", "X": round(float(fpr[k]), 4), "Y": round(float(tpr[k]), 4), "AUC": round(float(roc_v), 4)})
            idx_grid_pr = np.linspace(0, len(rec) - 1, min(60, len(rec)), dtype=int)
            for k in idx_grid_pr:
                source_rows.append({"Мақсат": t_key, "Үлгі": sp["label_kk"], "Қисық": "PR", "X": round(float(rec[k]), 4), "Y": round(float(prec[k]), 4), "AUC": round(float(pr_v), 4)})

        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.0, label="Кездейсоқ (0.500)")
        ax_pr.axhline(prev, linestyle="--", color="#94A3B8", linewidth=1.0, label=f"Базалық жиілік ({prev:.3f})")

        ax_roc.set_title(f"{t_title} — ROC-қисық", fontsize=10.5, fontweight="bold")
        ax_roc.set_xlabel("Жалған оң үлесі (1 - Ерекшелік)", fontsize=9)
        ax_roc.set_ylabel("Сезімталдық (Sensitivity)", fontsize=9)
        ax_roc.grid(alpha=0.4)
        ax_roc.legend(loc="lower right", fontsize=7.6, frameon=True)
        ax_roc.spines["top"].set_visible(False)
        ax_roc.spines["right"].set_visible(False)

        ax_pr.set_title(f"{t_title} — PR-қисық", fontsize=10.5, fontweight="bold")
        ax_pr.set_xlabel("Сезімталдық (Толықтық / Recall)", fontsize=9)
        ax_pr.set_ylabel("Оң болжау құндылығы (Precision / PPV)", fontsize=9)
        ax_pr.grid(alpha=0.4)
        ax_pr.legend(loc="upper right", fontsize=7.6, frameon=True)
        ax_pr.spines["top"].set_visible(False)
        ax_pr.spines["right"].set_visible(False)

    fig.suptitle("Үздік жеке модельдердің ROC және PR қисықтары (OOF, NHANES 2017–2020)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_plot_bundle(
        fig,
        pd.DataFrame(source_rows),
        "fig_07_roc_pr_curves_kk",
        "ROC және PR",
        "Үздік жеке модельдердің ROC және PR қисықтары",
        figures_dir,
        dpi=dpi,
    )


def make_calibration_figure(
    df_dev: pd.DataFrame,
    calib_specs: list[dict[str, Any]],
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 8: OOF calibration curves for top tuned candidates."""
    configure_matplotlib("DejaVu Sans", dpi=dpi)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    colors = ["#2563EB", "#0F766E", "#D97706", "#7C3AED", "#DC2626"]
    rows = []

    for ax, (t_key, t_title) in zip(
        axes,
        [
            ("target_a_signal", "A: Жалпы зертханалық белгі"),
            ("target_b_acr30", "B: Альбуминурия (ACR ≥ 30)"),
        ],
    ):
        y_true = df_dev[t_key].to_numpy().astype(int)
        ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.1, label="Мінсіз калибрлеу")
        specs_t = [s for s in calib_specs if s["target"] == t_key]
        for idx, sp in enumerate(specs_t):
            p = np.clip(sp["oof_prob"], 1e-6, 1.0 - 1e-6)
            prob_true, prob_pred = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
            brier = float(np.mean((y_true - p) ** 2))
            ax.plot(prob_pred, prob_true, marker="o", linewidth=1.7, color=colors[idx % len(colors)], label=f"{sp['label_kk']} (Brier={brier:.4f})")
            for pt, pp in zip(prob_true, prob_pred):
                rows.append({"Мақсат": t_key, "Модель": sp["label_kk"], "Болжанған ықтималдық": round(float(pp), 4), "Нақты жиілік": round(float(pt), 4), "Brier": round(brier, 5)})

        ax.set_xlabel("Болжанған орташа ықтималдық", fontsize=9.5)
        ax.set_ylabel("Нақты байқалған үлес", fontsize=9.5)
        ax.set_title(t_title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(0.0, 0.85)
        ax.set_ylim(0.0, 0.85)
        ax.grid(alpha=0.45)
        ax.legend(loc="upper left", fontsize=8, frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Тәуекелді дұрыс анықтау: ықтималдықтарды калибрлеу қисығы (OOF)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_plot_bundle(
        fig,
        pd.DataFrame(rows),
        "fig_08_calibration_curves_kk",
        "Калибрлеу",
        "OOF калибрлеу қисықтары",
        figures_dir,
        dpi=dpi,
    )


def make_confusion_matrices_figure(
    cm_specs: list[dict[str, Any]],
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 9: Confusion matrices at working thresholds (High Sens >=0.85 and Top-20% referral)."""
    configure_matplotlib("DejaVu Sans", dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    rows = []

    for ax, sp in zip(axes.ravel(), cm_specs):
        y_true = sp["y_true"]
        y_pred = (sp["oof_prob"] >= sp["threshold"]).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        cm_pct = cm / cm.sum() * 100.0

        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        labels_mat = [
            [f"TN = {tn:,}\n({cm_pct[0,0]:.1f}%)".replace(",", " "), f"FP = {fp:,}\n({cm_pct[0,1]:.1f}%)".replace(",", " ")],
            [f"FN = {fn:,}\n({cm_pct[1,0]:.1f}%)".replace(",", " "), f"TP = {tp:,}\n({cm_pct[1,1]:.1f}%)".replace(",", " ")],
        ]
        thresh_c = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, labels_mat[i][j], ha="center", va="center", fontsize=9.5, fontweight="bold", color="white" if cm[i, j] > thresh_c else "#0F172A")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Теріс (0)", "Оң (1)"], fontsize=9)
        ax.set_yticklabels(["Теріс (0)", "Оң (1)"], fontsize=9)
        ax.set_xlabel("Модель нәтижесі", fontsize=9.5)
        ax.set_ylabel("Нақты нәтиже", fontsize=9.5)
        ax.set_title(f"{sp['title_kk']}\nШек = {sp['threshold']:.3f} | Se={tp/(tp+fn):.2f}, Sp={tn/(tn+fp):.2f}", fontsize=9.8, fontweight="bold")
        rows.append({"Нұсқа": sp["title_kk"], "Шек": round(float(sp["threshold"]), 4), "TP": tp, "FP": fp, "TN": tn, "FN": fn})

    fig.suptitle("Қателіктер матрицасы: белгіленген шектердегі модель нәтижесі (OOF)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_plot_bundle(
        fig,
        pd.DataFrame(rows),
        "fig_09_confusion_matrices_kk",
        "Қателіктер матрицасы",
        "Жұмыс шектеріндегі қателіктер матрицасы",
        figures_dir,
        dpi=dpi,
    )


def make_shap_importance_figure(
    imp_df: pd.DataFrame,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 10: SHAP mean |value| and OOF permutation PR-AUC drop for top Extended candidates."""
    configure_matplotlib("DejaVu Sans", dpi=dpi)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.0))

    for ax, (t_key, t_title) in zip(
        axes,
        [
            ("target_a_signal", "A мақсаты (Кеңейтілген, үздік модель)"),
            ("target_b_acr30", "B мақсаты (Кеңейтілген, үздік модель)"),
        ],
    ):
        sub = imp_df[imp_df["target"] == t_key].sort_values("mean_abs_shap", ascending=True).tail(12)
        y = np.arange(len(sub))
        bars = ax.barh(y, sub["mean_abs_shap"], color="#0F766E")
        for bar, perm_v in zip(bars, sub["perm_pr_auc_drop"]):
            w = bar.get_width()
            ax.text(w + sub["mean_abs_shap"].max() * 0.02, bar.get_y() + bar.get_height() / 2, f"SHAP={w:.3f} (ΔPR={perm_v:.3f})", va="center", fontsize=7.6)

        ax.set_yticks(y)
        ax.set_yticklabels(sub["feature_kk"], fontsize=8.8)
        ax.set_xlim(0, sub["mean_abs_shap"].max() * 1.42)
        ax.set_xlabel("Орташа |SHAP| мәні (логарифм-мүмкіндік әсері)", fontsize=9)
        ax.set_title(t_title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Белгілердің маңыздылығы: SHAP және OOF ауыстыру үлесі (себептік дәлел емес)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_plot_bundle(
        fig,
        imp_df,
        "fig_10_shap_feature_importance_kk",
        "Белгі маңыздылығы",
        "SHAP және OOF ауыстыру маңыздылығы",
        figures_dir,
        dpi=dpi,
    )
