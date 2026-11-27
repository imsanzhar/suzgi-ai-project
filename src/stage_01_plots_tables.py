"""Kazakh-language tables, PNG table renders, and >=300 dpi plots for Stage 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def configure_matplotlib(font_family: str = "DejaVu Sans", dpi: int = 300) -> None:
    """Configure matplotlib for crisp Kazakh Cyrillic rendering in PNG and SVG."""
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.sans-serif": [font_family, "Arial", "Segoe UI"],
            "axes.unicode_minus": False,
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "svg.fonttype": "path",
            "pdf.fonttype": 42,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.8,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )


def save_table_bundle(
    df: pd.DataFrame,
    base_name: str,
    sheet_name_kk: str,
    title_kk: str,
    tables_dir: Path,
    dpi: int = 300,
    max_rows_per_page: int = 28,
) -> dict[str, Any]:
    """Save a dataframe as UTF-8 CSV, formatted XLSX (Kazakh sheet), and readable PNG(s)."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / f"{base_name}.csv"
    xlsx_path = tables_dir / f"{base_name}.xlsx"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Safe Excel sheet title <= 31 chars, no invalid chars
    safe_sheet = "".join(c for c in sheet_name_kk if c not in r'[]:*?/\\')[:31] or "Кесте"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=safe_sheet, index=False, startrow=1)
        ws = writer.sheets[safe_sheet]
        ws["A1"] = title_kk
        ws["A1"].font = Font(name="Calibri", size=12, bold=True, color="0F172A")

        header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
        header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        body_font = Font(name="Calibri", size=10, color="1E293B")
        zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=2, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for r_idx in range(3, len(df) + 3):
            for c_idx in range(1, len(df.columns) + 1):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.font = body_font
                if r_idx % 2 == 1:
                    cell.fill = zebra_fill
                cell.alignment = Alignment(vertical="center", wrap_text=True)

        for col_idx, col_name in enumerate(df.columns, start=1):
            col_vals = [str(col_name)] + [str(v) for v in df[col_name].head(200).tolist()]
            max_len = max((len(s) for s in col_vals), default=10)
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), 46)
        ws.freeze_panes = "A3"

    # Render PNG (split into pages if long so text remains readable)
    png_paths: list[Path] = []
    n_rows = len(df)
    n_pages = max(1, int(np.ceil(n_rows / max_rows_per_page)))
    for page in range(n_pages):
        chunk = df.iloc[page * max_rows_per_page : (page + 1) * max_rows_per_page].copy()
        suffix = f"_p{page + 1}" if n_pages > 1 else ""
        png_path = tables_dir / f"{base_name}{suffix}.png"
        page_title = f"{title_kk} ({page + 1}/{n_pages}-бет)" if n_pages > 1 else title_kk
        _render_table_png(chunk, page_title, png_path, dpi=dpi)
        png_paths.append(png_path)

    return {
        "csv": str(csv_path),
        "xlsx": str(xlsx_path),
        "pngs": [str(p) for p in png_paths],
    }


def _wrap_text(val: Any, width: int = 34) -> str:
    s = "" if pd.isna(val) else str(val)
    if len(s) <= width:
        return s
    words = s.split()
    if len(words) <= 1:
        return "\n".join(s[i : i + width] for i in range(0, len(s), width))
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) <= width:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _render_table_png(df: pd.DataFrame, title_kk: str, out_path: Path, dpi: int = 300) -> None:
    """Render a pandas DataFrame into a clean high-DPI PNG table."""
    n_cols = len(df.columns)
    col_wrap = max(16, min(38, int(115 / max(n_cols, 1))))
    headers = [_wrap_text(c, width=max(14, col_wrap - 4)) for c in df.columns]
    cell_text = [[_wrap_text(v, width=col_wrap) for v in row] for row in df.itertuples(index=False)]

    # Compute column widths from wrapped text lengths
    col_char_widths = []
    for j in range(n_cols):
        h_max = max((len(line) for line in headers[j].split("\n")), default=8)
        b_max = max(
            (max((len(line) for line in row[j].split("\n")), default=4) for row in cell_text),
            default=6,
        )
        col_char_widths.append(max(h_max, b_max, 8) + 2)

    total_chars = sum(col_char_widths)
    fig_w = max(8.5, min(18.0, total_chars * 0.115))
    row_lines = [
        max((cell.count("\n") + 1 for cell in row), default=1) for row in cell_text
    ]
    header_lines = max((h.count("\n") + 1 for h in headers), default=1)
    total_line_units = header_lines * 1.4 + sum(row_lines) * 1.15 + 2.0
    fig_h = max(2.8, min(16.0, total_line_units * 0.28 + 0.8))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title_kk, fontsize=11.5, fontweight="bold", color="#0F172A", pad=12, loc="left")

    col_widths = [w / total_chars for w in col_char_widths]
    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        colWidths=col_widths,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    font_size = 8.5 if n_cols <= 7 else 7.5
    table.set_fontsize(font_size)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
            cell.set_height(0.06 * max(1, header_lines * 0.75))
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 0 else "#FFFFFF")
            cell.set_text_props(color="#1E293B")
            lines_here = row_lines[r - 1]
            cell.set_height(0.045 * max(1, lines_here * 0.8))

    # Scale vertically to fit cleanly
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_plot_bundle(
    fig: plt.Figure,
    source_df: pd.DataFrame,
    base_name: str,
    sheet_name_kk: str,
    title_kk: str,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Save figure as PNG (>=300 dpi), SVG, and underlying source CSV + XLSX."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{base_name}.png"
    svg_path = figures_dir / f"{base_name}.svg"
    csv_path = figures_dir / f"{base_name}_data.csv"
    xlsx_path = figures_dir / f"{base_name}_data.xlsx"

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    source_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    safe_sheet = "".join(c for c in sheet_name_kk if c not in r'[]:*?/\\')[:31] or "Деректер"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        source_df.to_excel(writer, sheet_name=safe_sheet, index=False, startrow=1)
        ws = writer.sheets[safe_sheet]
        ws["A1"] = title_kk
        ws["A1"].font = Font(name="Calibri", size=11, bold=True)

    return {
        "png": str(png_path),
        "svg": str(svg_path),
        "csv": str(csv_path),
        "xlsx": str(xlsx_path),
    }


def make_selection_flow_figure(
    flow_df: pd.DataFrame,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 1: NHANES 2017-2020 and 2021-2023 selection cascade."""
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    steps = flow_df["Кезең (қаз.)"].tolist()
    y = np.arange(len(steps))[::-1]
    height = 0.36

    v17 = flow_df["NHANES 2017–2020 (n)"].to_numpy()
    v21 = flow_df["NHANES 2021–2023 (n)"].to_numpy()

    bars1 = ax.barh(y + height / 2, v17, height=height, color="#1D4ED8", label="NHANES 2017–2020 (әзірлеу)")
    bars2 = ax.barh(y - height / 2, v21, height=height, color="#0F766E", label="NHANES 2021–2023 (кейінге қалдырылған тексеру)")

    for bar in bars1:
        w = bar.get_width()
        ax.text(w + 180, bar.get_y() + bar.get_height() / 2, f"{int(w):,}".replace(",", " "), va="center", fontsize=8.5, color="#1E3A8A")
    for bar in bars2:
        w = bar.get_width()
        ax.text(w + 180, bar.get_y() + bar.get_height() / 2, f"{int(w):,}".replace(",", " "), va="center", fontsize=8.5, color="#115E59")

    ax.set_yticks(y)
    ax.set_yticklabels(steps, fontsize=9)
    ax.set_xlim(0, max(v17.max(), v21.max()) * 1.18)
    ax.set_xlabel("Қатысушылар саны (адам)", fontsize=10)
    ax.set_title("NHANES 2017–2020 және 2021–2023 қатысушыларын іріктеу кезеңдері", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)

    return save_plot_bundle(
        fig,
        flow_df,
        "fig_01_selection_flow_kk",
        "Іріктеу кезеңдері",
        "NHANES 2017–2020 және 2021–2023 іріктеу кезеңдері",
        figures_dir,
        dpi=dpi,
    )


def make_missingness_figure(
    miss_df: pd.DataFrame,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 2: Missingness percentage across NHANES feature sets."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    df_plot = miss_df.sort_values("2017–2020 бос үлес (%)", ascending=True).copy()
    y = np.arange(len(df_plot))
    h = 0.36

    b1 = ax.barh(y + h / 2, df_plot["2017–2020 бос үлес (%)"], height=h, color="#2563EB", label="NHANES 2017–2020")
    b2 = ax.barh(y - h / 2, df_plot["2021–2023 бос үлес (%)"], height=h, color="#D97706", label="NHANES 2021–2023")

    for bar in list(b1) + list(b2):
        w = bar.get_width()
        if w > 0:
            ax.text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=7.5)

    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["Көрсеткіш (қаз.)"], fontsize=8.5)
    ax.set_xlim(0, max(df_plot["2017–2020 бос үлес (%)"].max(), df_plot["2021–2023 бос үлес (%)"].max(), 1.0) * 1.22)
    ax.set_xlabel("Бос мәндер үлесі (%)", fontsize=10)
    ax.set_title("Іріктелген ересектердегі бастапқы және зертханалық көрсеткіштердің бос мәндері", fontsize=11, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)

    return save_plot_bundle(
        fig,
        miss_df,
        "fig_02_missingness_kk",
        "Бос мәндер үлесі",
        "NHANES көрсеткіштеріндегі бос мәндер үлесі",
        figures_dir,
        dpi=dpi,
    )


def make_targets_method_figure(
    target_df: pd.DataFrame,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 3: Prevalence of Target A, Target B, and ACR>=30 at eGFR>=60 + CDC method adjustment."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    cats = target_df["Көрсеткіш тобы (қаз.)"].tolist()
    x = np.arange(len(cats))
    w = 0.25

    b1 = ax.bar(x - w, target_df["2017–2020 бастапқы (%)"], width=w, color="#1D4ED8", label="2017–2020 (FIA, бастапқы)")
    b2 = ax.bar(x, target_df["2021–2023 үйлестірілген (%)"], width=w, color="#0F766E", label="2021–2023 (CDC кері Deming)")
    b3 = ax.bar(x + w, target_df["2021–2023 түзетусіз (%)"], width=w, color="#94A3B8", label="2021–2023 (түзетусіз URDACT)")

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5, rotation=12, ha="right")
    ax.set_ylabel("Оң белгі жиілігі (%)", fontsize=10)
    ax.set_ylim(0, max(target_df["2017–2020 бастапқы (%)"].max(), target_df["2021–2023 үйлестірілген (%)"].max()) * 1.25)
    ax.set_title("Мақсатты зертханалық белгілер жиілігі және зәр альбумині әдісін үйлестіру әсері", fontsize=11, fontweight="bold", pad=12)
    ax.grid(axis="y", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True)

    return save_plot_bundle(
        fig,
        target_df,
        "fig_03_targets_and_method_shift_kk",
        "Мақсатты белгілер",
        "Мақсатты зертханалық белгілер жиілігі және әдіс үйлестіру",
        figures_dir,
        dpi=dpi,
    )


def make_distributions_figure(
    df17: pd.DataFrame,
    df21: pd.DataFrame,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 4: Key biomarker distributions across NHANES 2017-2020 and 2021-2023."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    specs = [
        ("egfr_ckdepi_2021", "eGFR (CKD-EPI 2021), мл/мин/1,73 м²", False, 60.0),
        ("acr_harmonized_mg_g", "log10(ACR + 1), мг/г (үйлестірілген)", True, np.log10(30.0 + 1.0)),
        ("hgb_g_l", "Гемоглобин (HGB), г/л", False, None),
        ("hba1c_pct", "Гликирленген гемоглобин (HbA1c), %", False, 6.5),
    ]

    summary_rows = []
    for ax, (col, title, use_log, ref_line) in zip(axes.ravel(), specs):
        s17 = df17[col].dropna().to_numpy()
        s21 = df21[col].dropna().to_numpy()
        v17 = np.log10(np.maximum(s17, 0.0) + 1.0) if use_log else s17
        v21 = np.log10(np.maximum(s21, 0.0) + 1.0) if use_log else s21

        lo = float(min(np.quantile(v17, 0.005), np.quantile(v21, 0.005)))
        hi = float(max(np.quantile(v17, 0.995), np.quantile(v21, 0.995)))
        bins = np.linspace(lo, hi, 32)
        ax.hist(v17, bins=bins, density=True, alpha=0.45, color="#1D4ED8", label="2017–2020")
        ax.hist(v21, bins=bins, density=True, alpha=0.45, color="#0F766E", label="2021–2023")
        if ref_line is not None:
            ax.axvline(ref_line, color="#DC2626", linestyle="--", linewidth=1.2)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_ylabel("Тығыздық", fontsize=8.5)
        ax.grid(axis="y", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, frameon=True)

        for label, raw_arr in [("2017–2020", s17), ("2021–2023", s21)]:
            summary_rows.append(
                {
                    "Көрсеткіш": title,
                    "Кезең": label,
                    "n": len(raw_arr),
                    "Орташа": round(float(np.mean(raw_arr)), 3),
                    "SD": round(float(np.std(raw_arr, ddof=1)), 3),
                    "Медиана": round(float(np.median(raw_arr)), 3),
                    "Q25": round(float(np.quantile(raw_arr, 0.25)), 3),
                    "Q75": round(float(np.quantile(raw_arr, 0.75)), 3),
                }
            )

    fig.suptitle("NHANES 2017–2020 және 2021–2023 негізгі көрсеткіштерінің таралуы", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    summary_df = pd.DataFrame(summary_rows)
    return save_plot_bundle(
        fig,
        summary_df,
        "fig_04_key_distributions_kk",
        "Таралулар",
        "NHANES негізгі көрсеткіштерінің таралуы",
        figures_dir,
        dpi=dpi,
    )


def make_ckd_route_figure(
    dip_df: pd.DataFrame,
    stage_df: pd.DataFrame,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Fig 5: CKD-ROUTE dipstick proteinuria coding (-1..4) and CKD stage vs progression."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8))

    # Left: Dipstick coding audit
    x1 = np.arange(len(dip_df))
    colors1 = ["#64748B" if k in (-1, 0) else "#0284C7" for k in dip_df["Коды"]]
    bars1 = ax1.bar(x1, dip_df["Пациент саны"], color=colors1)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 4, f"{int(h)}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(dip_df["Санат (қаз.)"], fontsize=8.5, rotation=15, ha="right")
    ax1.set_ylabel("Пациент саны", fontsize=9.5)
    ax1.set_title("Тест-жолақ протеинуриясы кодтауы\n(-1 — теріс мән, бос емес)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, dip_df["Пациент саны"].max() * 1.18)
    ax1.grid(axis="y", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: CKD stage vs progression & death
    x2 = np.arange(len(stage_df))
    w = 0.27
    ax2.bar(x2 - w, stage_df["Барлық пациент"], width=w, color="#94A3B8", label="Барлығы")
    ax2.bar(x2, stage_df["СБА үдеуі (CKD prog)"], width=w, color="#DC2626", label="СБА үдеуі")
    ax2.bar(x2 + w, stage_df["Үдеуге дейінгі өлім"], width=w, color="#475569", label="Үдеуге дейінгі өлім")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(stage_df["СБА сатысы"], fontsize=9)
    ax2.set_ylabel("Пациент саны", fontsize=9.5)
    ax2.set_title("CKD-ROUTE: бастапқы саты және нәтижелер\n(n = 1 138, 39 айға дейін бақылау)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    combined_df = pd.concat(
        [
            dip_df.assign(Бөлім="Тест-жолақ протеинуриясы"),
            stage_df.assign(Бөлім="СБА сатысы және нәтижелер"),
        ],
        ignore_index=True,
    )
    return save_plot_bundle(
        fig,
        combined_df,
        "fig_05_ckd_route_audit_kk",
        "CKD-ROUTE аудит",
        "CKD-ROUTE бастапқы сипаттамасы және кодтау аудиті",
        figures_dir,
        dpi=dpi,
    )
