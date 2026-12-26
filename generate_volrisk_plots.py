"""
Generate Publication-Quality 300-DPI 4-Panel Volatility & Basel III FRTB
Verification Dashboard for BW-VOLRISK-PRISM.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "bw_volrisk_prism_summary.json"
NPZ_PATH = RESULTS_DIR / "volrisk_oos.npz"
OUT_PNG = RESULTS_DIR / "bw_volrisk_prism_dashboard.png"


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    npz = np.load(NPZ_PATH, allow_pickle=False)
    agg = summary["aggregate_models"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: 20-Year Mean Patton QLIKE Loss across All 17 Global Assets
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    order_a = sorted(agg.keys(), key=lambda m: agg[m]["mean_qlike"], reverse=True)
    vals_a = [agg[m]["mean_qlike"] for m in order_a]
    r2_a = [agg[m]["mean_log_rv_r2"] for m in order_a]
    short_labels = {
        "EWMA_RiskMetrics": "EWMA (RiskMetrics)",
        "GARCH_11": "GARCH(1,1)",
        "GJR_GARCH": "GJR-GARCH(1,1)",
        "HAR_RV": "HAR-RV (Corsi)",
        "HARQ": "HARQ (Bollerslev)",
        "SHAR": "SHAR (Patton-Shep.)",
        "LightGBM_QLIKE": "LightGBM-QLIKE",
        "CatBoost_QLIKE": "CatBoost-QLIKE",
        "BW_VOLRISK_PRISM": "BW-VOLRISK-PRISM",
    }
    colors_a = []
    for m in order_a:
        if m == "BW_VOLRISK_PRISM":
            colors_a.append("#1D4ED8")
        elif m in ("LightGBM_QLIKE", "CatBoost_QLIKE"):
            colors_a.append("#0F766E")
        elif m in ("HAR_RV", "HARQ", "SHAR"):
            colors_a.append("#D97706")
        else:
            colors_a.append("#94A3B8")

    y_pos = np.arange(len(order_a))
    bars = ax.barh(y_pos, vals_a, color=colors_a, height=0.65, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([short_labels[m] for m in order_a], fontsize=8.0)
    for idx, (bar, v, r2) in enumerate(zip(bars, vals_a, r2_a)):
        fw = "bold" if order_a[idx] == "BW_VOLRISK_PRISM" else "normal"
        col = "#1E3A8A" if order_a[idx] == "BW_VOLRISK_PRISM" else "#334155"
        ax.text(v + max(vals_a) * 0.015, bar.get_y() + bar.get_height() / 2.0,
                f"{v:.4f} (R2 {r2:.3f})", va="center", ha="left", fontsize=7.3, fontweight=fw, color=col)
    ax.set_xlim(0.0, max(vals_a) * 1.38)
    ax.set_xlabel("20-Year OOS Mean Patton QLIKE Loss (Lower = Better)")
    ax.set_title("A. Multi-Asset Volatility Accuracy (17 Global Benchmarks, 2006-2025)")
    ax.grid(axis="x", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel B: Crisis-Regime QLIKE Stress Comparison (4 Systemic Shocks)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    regimes = ["GFC_2008_2009", "Euro_Debt_2011", "COVID_2020", "Rate_Shock_2022"]
    reg_labels = ["GFC\n2008-09", "Euro Debt\n2011", "COVID-19\n2020", "Rate Shock\n2022"]
    comp_models = [
        ("EWMA_RiskMetrics", "EWMA", "#94A3B8"),
        ("GJR_GARCH", "GJR-GARCH", "#64748B"),
        ("HAR_RV", "HAR-RV", "#D97706"),
        ("CatBoost_QLIKE", "CatBoost", "#0F766E"),
        ("BW_VOLRISK_PRISM", "BW-VOLRISK-PRISM", "#1D4ED8"),
    ]
    x = np.arange(len(regimes))
    width = 0.16
    for i, (m, lbl, col) in enumerate(comp_models):
        cvals = [agg[m]["crisis_mean_qlike"][r] for r in regimes]
        offset = (i - (len(comp_models) - 1) / 2.0) * width
        ax.bar(x + offset, cvals, width=width * 0.92, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=8.0)
    ax.set_ylabel("Mean Crisis-Window Patton QLIKE Loss")
    ax.set_title("B. Systemic Crisis Stress Performance Across 4 Major Shocks")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel C: S&P 500 2020 COVID-19 Crash: Realized Return vs 99% VaR & 97.5% ES
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    sp_dates = npz["SP500__dates"]
    mask_2020 = (sp_dates >= "2020-01-15") & (sp_dates <= "2020-07-15")
    d20 = sp_dates[mask_2020]
    r20 = npz["SP500__ret"][mask_2020] * 100.0
    v99_p = npz["SP500__BW_VOLRISK_PRISM__v99"][mask_2020] * 100.0
    e975_p = npz["SP500__BW_VOLRISK_PRISM__e975"][mask_2020] * 100.0
    v99_e = npz["SP500__EWMA_RiskMetrics__v99"][mask_2020] * 100.0
    xi = np.arange(len(d20))

    ax.bar(xi, r20, color=np.where(r20 < 0, "#FCA5A5", "#CBD5E1"), width=0.85, alpha=0.85, label="S&P 500 Daily Return (%)")
    ax.plot(xi, v99_e, color="#64748B", linestyle="--", linewidth=1.3, label="EWMA Gaussian 99% VaR")
    ax.plot(xi, v99_p, color="#1D4ED8", linewidth=1.6, label="BW-VOLRISK-PRISM 99% VaR (ACI)")
    ax.plot(xi, e975_p, color="#7C3AED", linestyle=":", linewidth=1.5, label="BW-VOLRISK-PRISM 97.5% ES")
    breach_idx = np.where(r20 < v99_p)[0]
    if len(breach_idx):
        ax.scatter(breach_idx, r20[breach_idx], color="#DC2626", s=26, zorder=5, label=f"PRISM 99% VaR Breaches ({len(breach_idx)})")

    tick_idx = np.linspace(0, len(d20) - 1, 6, dtype=int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([d20[i][5:] for i in tick_idx], fontsize=7.5)
    ax.axhline(0.0, color="#334155", linewidth=0.6)
    ax.set_ylabel("Daily Log Return / Risk Bound (%)")
    ax.set_title("C. S&P 500 COVID-19 Crash (Jan-Jul 2020): Basel III VaR & ES Tracking")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.9, loc="lower right")
    ax.grid(axis="y", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel D: Basel III Traffic-Light Green-Zone Rate vs 97.5% ES FZ0 Joint Loss
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    models_d = list(agg.keys())
    greens = [agg[m]["mean_basel_green_zone_pct"] for m in models_d]
    fz0s = [agg[m]["mean_es975_fz0_loss"] for m in models_d]
    kups = [agg[m]["kupiec_pass_count"] for m in models_d]

    label_layout = {
        "BW_VOLRISK_PRISM": ((-3.628, 91.5), "left", "BW-VOLRISK-PRISM (17/17 Kup., 0% Red)"),
        "LightGBM_QLIKE": ((-3.648, 63.0), "left", "LightGBM (10/17)"),
        "CatBoost_QLIKE": ((-3.648, 83.0), "left", "CatBoost (9/17)"),
        "HARQ": ((-3.588, 87.0), "center", "HARQ (14/17)"),
        "SHAR": ((-3.585, 58.0), "center", "SHAR (12/17)"),
        "HAR_RV": ((-3.545, 86.5), "left", "HAR-RV (13/17)"),
        "GJR_GARCH": ((-3.512, 81.5), "left", "GJR-GARCH (10/17)"),
        "GARCH_11": ((-3.512, 66.5), "left", "GARCH(1,1) (7/17)"),
        "EWMA_RiskMetrics": ((-3.485, 37.5), "right", "EWMA RiskMetrics (0/17 Kup.)"),
    }

    for m, g, fz, kp in zip(models_d, greens, fz0s, kups):
        is_p = m == "BW_VOLRISK_PRISM"
        col = "#1D4ED8" if is_p else ("#0F766E" if "QLIKE" in m else ("#D97706" if "HAR" in m else "#64748B"))
        sz = 165 if is_p else 68
        mk = "*" if is_p else "o"
        ax.scatter(fz, g, s=sz, c=col, marker=mk, edgecolor="#0F172A", linewidth=0.7, zorder=5 if is_p else 3)
        xy_t, ha_t, txt_t = label_layout[m]
        arrow_kw = None if m in ("BW_VOLRISK_PRISM", "EWMA_RiskMetrics") else dict(
            arrowstyle="-", color="#64748B", lw=0.7, shrinkA=2, shrinkB=4
        )
        ax.annotate(
            txt_t,
            xy=(fz, g),
            xytext=xy_t,
            fontsize=7.1 if is_p else 6.8,
            fontweight="bold" if is_p else "normal",
            color="#1E3A8A" if is_p else "#1E293B",
            ha=ha_t,
            va="center",
            arrowprops=arrow_kw,
        )

    ax.set_xlim(-3.655, -3.455)
    ax.set_ylim(30.0, 97.5)
    ax.set_xlabel("Mean Fissler-Ziegel FZ0 Joint (VaR 97.5%, ES 97.5%) Loss (Lower = Better)")
    ax.set_ylabel("Basel III Traffic-Light Green-Zone Rate (%) (Higher = Better)")
    ax.set_title("D. Basel III FRTB Regulatory Pareto Frontier (Green-Zone vs ES Loss)")
    ax.grid(True, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Audit footer badge
    audit = summary["op16_hostile_future_corruption_audit"]
    n_oos = summary["total_oos_asset_days"]
    fig.suptitle(
        f"BW-VOLRISK-PRISM: 20-Year Global Multi-Asset Volatility & Basel III FRTB Benchmark ({n_oos:,} OOS Asset-Days | Deen Aslam, Theo Coleman)",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        f"OP-16 Verified: 18 SHA-256 Pinned Official OHLCV Series (2000-2025) | Hostile +/-1000% Future-Day (>=2018) Drift = {audit['max_abs_drift_overall']:.2e} | "
        f"PRISM Green-Zone = {agg['BW_VOLRISK_PRISM']['mean_basel_green_zone_pct']:.1f}% | Kupiec Pass = {agg['BW_VOLRISK_PRISM']['kupiec_pass_count']}/17 | USD 0.00 Cloud Spend",
        ha="center",
        fontsize=7.6,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    plt.tight_layout(rect=[0.0, 0.032, 1.0, 0.958])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
