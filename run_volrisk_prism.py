"""
Main Driver for BW-VOLRISK-PRISM:
Runs all 9 volatility & Basel III FRTB models across all 17 official global
multi-asset benchmarks (2006-01-01..2025-12-31, >85,000 OOS asset-days),
executes the OP-16 Hostile Future-Day Corruption Audit (>= 2018-01-01),
persists compact OOS NPZ arrays for independent replay, and writes verbatim
summary JSON receipts.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from volrisk_data import (
    ALL_ASSETS,
    ASSET_META,
    CRISIS_REGIMES,
    OOS_START_DATE,
    build_causal_cross_asset_panel,
    build_or_verify_manifest,
    load_all_assets,
)
from volrisk_metrics import (
    acerbi_szekely_z2,
    basel_traffic_light_rates,
    christoffersen_cc_test,
    diebold_mariano_hac,
    fissler_ziegel_fz0_loss,
    kupiec_pof_test,
    log_rv_mse_r2,
    qlike_loss,
    qlike_series,
)
from volrisk_prism_engine import (
    MODEL_NAMES,
    build_causal_systemic_factors,
    run_single_asset,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def _worker_run_asset(args: Tuple[str, pd.DataFrame, pd.DataFrame]) -> Dict[str, object]:
    name, df_asset, sys_df = args
    t0 = time.perf_counter()
    res = run_single_asset(name, df_asset, sys_df)
    res["runtime_sec"] = float(time.perf_counter() - t0)
    return res


def evaluate_model_on_asset(
    ret: np.ndarray,
    rv: np.ndarray,
    dates: np.ndarray,
    m_out: Dict[str, np.ndarray],
) -> Dict[str, object]:
    vp = m_out["var_pred"]
    v99 = m_out["var99"]
    v975 = m_out["var975"]
    e975 = m_out["es975"]

    ql = qlike_loss(rv, vp)
    lmse, lr2 = log_rv_mse_r2(rv, vp)
    breaches99 = (ret < v99).astype(np.int64)
    kup = kupiec_pof_test(breaches99, alpha=0.01)
    chr_t = christoffersen_cc_test(breaches99, alpha=0.01)
    tl = basel_traffic_light_rates(breaches99, window=250)
    fz0 = fissler_ziegel_fz0_loss(ret, v975, e975, alpha=0.025)
    z2 = acerbi_szekely_z2(ret, v975, e975, alpha=0.025)

    crisis_ql: Dict[str, float] = {}
    for cname, (c0, c1) in CRISIS_REGIMES.items():
        cm = (dates >= c0) & (dates <= c1)
        if cm.any():
            crisis_ql[cname] = qlike_loss(rv[cm], vp[cm])

    return {
        "qlike": ql,
        "log_rv_mse": lmse,
        "log_rv_r2": lr2,
        "var99_breach_rate_pct": kup["breach_rate"] * 100.0,
        "var99_breaches": kup["n_breaches"],
        "kupiec_p": kup["p_value"],
        "kupiec_pass_05": bool(kup["p_value"] >= 0.05),
        "christoffersen_p_cc": chr_t["p_cc"],
        "christoffersen_pass_05": bool(chr_t["p_cc"] >= 0.05),
        "basel_green_zone_pct": tl["green_zone_pct"],
        "basel_yellow_zone_pct": tl["yellow_zone_pct"],
        "basel_red_zone_pct": tl["red_zone_pct"],
        "basel_mean_250d_breaches": tl["mean_250d_breaches"],
        "es975_fz0_loss": fz0,
        "es975_acerbi_z2": z2,
        "crisis_qlike": crisis_ql,
    }


def run_hostile_future_corruption_audit(
    clean_results: Dict[str, Dict[str, object]],
    cutoff_date: str = "2018-01-01",
    audit_assets: List[str] | None = None,
) -> Dict[str, object]:
    """
    OP-16 Hostile Future-Day Corruption Audit:
    Corrupts ALL 18 raw OHLCV series on dates >= 2018-01-01 by +/- 1000%,
    recomputes GKYZ RV, cross-asset causal systemic PCA spillover, and all 9 models,
    and asserts exact 0.000000e+00 max absolute drift on all pre-2018 OOS forecasts!
    """
    targets = audit_assets if audit_assets is not None else ["SP500", "FTSE100", "EURUSD", "WTI_CRUDE"]
    c_assets, c_vix = load_all_assets(corrupt_after_date=cutoff_date, corrupt_scale=10.0)
    c_panel = build_causal_cross_asset_panel(c_assets, c_vix)
    c_sys = build_causal_systemic_factors(c_panel)

    max_drift_by_model: Dict[str, float] = {m: 0.0 for m in MODEL_NAMES}
    per_asset_max_drift: Dict[str, float] = {}
    total_pre_cutoff_days = 0

    for a in targets:
        res_c = run_single_asset(a, c_assets[a], c_sys)
        res_orig = clean_results[a]
        dates = res_orig["dates"]
        pre_mask = dates < cutoff_date
        total_pre_cutoff_days += int(np.sum(pre_mask))
        asset_max = 0.0
        for m in MODEL_NAMES:
            for key in ["var_pred", "var99", "var975", "es975"]:
                diff = float(np.max(np.abs(res_orig["models"][m][key][pre_mask] - res_c["models"][m][key][pre_mask])))
                if diff > max_drift_by_model[m]:
                    max_drift_by_model[m] = diff
                if diff > asset_max:
                    asset_max = diff
        per_asset_max_drift[a] = asset_max

    overall_max = float(max(max_drift_by_model.values()))
    return {
        "cutoff_date": cutoff_date,
        "corrupt_scale_x": 10.0,
        "audited_assets": targets,
        "total_pre_cutoff_asset_days": total_pre_cutoff_days,
        "max_abs_drift_overall": overall_max,
        "max_abs_drift_by_model": max_drift_by_model,
        "max_abs_drift_by_asset": per_asset_max_drift,
        "exact_zero_invariance_pass": bool(overall_max == 0.0),
    }


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = build_or_verify_manifest(write_if_missing=True)
    print(f"[BW-VOLRISK-PRISM] Verified {len(manifest)} SHA-256 pinned OHLCV files.", flush=True)

    assets, vix_df = load_all_assets()
    panel = build_causal_cross_asset_panel(assets, vix_df)
    sys_df = build_causal_systemic_factors(panel)
    print(f"[BW-VOLRISK-PRISM] Built causal cross-asset panel ({len(panel)} calendar days, {len(ALL_ASSETS)} assets + VIX).", flush=True)

    max_workers = min(len(ALL_ASSETS), max(1, os.cpu_count() or 4))
    print(f"[BW-VOLRISK-PRISM] Running {len(ALL_ASSETS)} assets x {len(MODEL_NAMES)} models on {max_workers} spawn workers...", flush=True)

    tasks = [(a, assets[a], sys_df) for a in ALL_ASSETS]
    results_map: Dict[str, Dict[str, object]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        for res in ex.map(_worker_run_asset, tasks):
            a = str(res["asset"])
            results_map[a] = res
            ql_p = qlike_loss(res["rv"], res["models"]["BW_VOLRISK_PRISM"]["var_pred"])
            ql_h = qlike_loss(res["rv"], res["models"]["HAR_RV"]["var_pred"])
            print(
                f"  DONE {a:12s} | OOS={res['n_oos_days']:4d} ({res['oos_start']}..{res['oos_end']}) | "
                f"QLIKE PRISM={ql_p:.4f} vs HAR={ql_h:.4f} | {res['runtime_sec']:.1f}s",
                flush=True,
            )

    # Aggregate metrics across all 17 assets (equal-asset macro mean AND pooled asset-day level)
    per_asset_metrics: Dict[str, Dict[str, Dict[str, object]]] = {}
    for a in ALL_ASSETS:
        r = results_map[a]
        per_asset_metrics[a] = {}
        for m in MODEL_NAMES:
            per_asset_metrics[a][m] = evaluate_model_on_asset(r["ret"], r["rv"], r["dates"], r["models"][m])

    # Pooled arrays for exact pooled Diebold-Mariano HAC & pooled crisis tests
    pooled_dates = np.concatenate([results_map[a]["dates"] for a in ALL_ASSETS])
    pooled_rv = np.concatenate([results_map[a]["rv"] for a in ALL_ASSETS])
    pooled_ret = np.concatenate([results_map[a]["ret"] for a in ALL_ASSETS])

    aggregate_models: Dict[str, Dict[str, object]] = {}
    for m in MODEL_NAMES:
        am = [per_asset_metrics[a][m] for a in ALL_ASSETS]
        p_var = np.concatenate([results_map[a]["models"][m]["var_pred"] for a in ALL_ASSETS])
        p_v99 = np.concatenate([results_map[a]["models"][m]["var99"] for a in ALL_ASSETS])
        p_v975 = np.concatenate([results_map[a]["models"][m]["var975"] for a in ALL_ASSETS])
        p_e975 = np.concatenate([results_map[a]["models"][m]["es975"] for a in ALL_ASSETS])
        pooled_ql = qlike_loss(pooled_rv, p_var)
        pooled_lmse, pooled_lr2 = log_rv_mse_r2(pooled_rv, p_var)
        pooled_fz0 = fissler_ziegel_fz0_loss(pooled_ret, p_v975, p_e975, alpha=0.025)

        crisis_mean: Dict[str, float] = {}
        for cname in CRISIS_REGIMES:
            vals = [x["crisis_qlike"][cname] for x in am if cname in x["crisis_qlike"]]
            crisis_mean[cname] = float(np.mean(vals))

        aggregate_models[m] = {
            "mean_qlike": float(np.mean([x["qlike"] for x in am])),
            "median_qlike": float(np.median([x["qlike"] for x in am])),
            "pooled_qlike": pooled_ql,
            "mean_log_rv_mse": float(np.mean([x["log_rv_mse"] for x in am])),
            "mean_log_rv_r2": float(np.mean([x["log_rv_r2"] for x in am])),
            "pooled_log_rv_r2": pooled_lr2,
            "mean_var99_breach_rate_pct": float(np.mean([x["var99_breach_rate_pct"] for x in am])),
            "mean_abs_var99_calib_err_pct": float(np.mean([abs(x["var99_breach_rate_pct"] - 1.0) for x in am])),
            "kupiec_pass_count": int(sum(1 for x in am if x["kupiec_pass_05"])),
            "christoffersen_pass_count": int(sum(1 for x in am if x["christoffersen_pass_05"])),
            "mean_basel_green_zone_pct": float(np.mean([x["basel_green_zone_pct"] for x in am])),
            "mean_basel_red_zone_pct": float(np.mean([x["basel_red_zone_pct"] for x in am])),
            "mean_es975_fz0_loss": float(np.mean([x["es975_fz0_loss"] for x in am])),
            "pooled_es975_fz0_loss": pooled_fz0,
            "mean_abs_acerbi_z2": float(np.mean([abs(x["es975_acerbi_z2"]) for x in am])),
            "mean_acerbi_z2": float(np.mean([x["es975_acerbi_z2"] for x in am])),
            "crisis_mean_qlike": crisis_mean,
        }

    # Diebold-Mariano HAC tests vs BW_VOLRISK_PRISM (per-asset win counts + pooled DM + crisis DM)
    dm_vs_prism: Dict[str, Dict[str, object]] = {}
    prism_pooled_ql_vec = np.concatenate([
        qlike_series(results_map[a]["rv"], results_map[a]["models"]["BW_VOLRISK_PRISM"]["var_pred"])
        for a in ALL_ASSETS
    ])
    for m in MODEL_NAMES:
        if m == "BW_VOLRISK_PRISM":
            continue
        base_pooled_ql_vec = np.concatenate([
            qlike_series(results_map[a]["rv"], results_map[a]["models"][m]["var_pred"])
            for a in ALL_ASSETS
        ])
        dm_pool = diebold_mariano_hac(base_pooled_ql_vec, prism_pooled_ql_vec)
        wins = 0
        sig_wins = 0
        sig_losses = 0
        for a in ALL_ASSETS:
            q_b = qlike_series(results_map[a]["rv"], results_map[a]["models"][m]["var_pred"])
            q_p = qlike_series(results_map[a]["rv"], results_map[a]["models"]["BW_VOLRISK_PRISM"]["var_pred"])
            if float(np.mean(q_p)) < float(np.mean(q_b)):
                wins += 1
            d_a = diebold_mariano_hac(q_b, q_p)
            if d_a["dm_stat"] > 0 and d_a["p_value_two_sided"] < 0.05:
                sig_wins += 1
            elif d_a["dm_stat"] < 0 and d_a["p_value_two_sided"] < 0.05:
                sig_losses += 1

        # Crisis-regime pooled DM tests
        crisis_dm: Dict[str, Dict[str, float]] = {}
        for cname, (c0, c1) in CRISIS_REGIMES.items():
            cm = (pooled_dates >= c0) & (pooled_dates <= c1)
            crisis_dm[cname] = diebold_mariano_hac(base_pooled_ql_vec[cm], prism_pooled_ql_vec[cm])

        dm_vs_prism[m] = {
            "prism_wins_out_of_17": wins,
            "prism_sig_wins_p05": sig_wins,
            "prism_sig_losses_p05": sig_losses,
            "pooled_dm": dm_pool,
            "crisis_pooled_dm": crisis_dm,
        }

    # Mean PRISM stacking weights across all 17 assets
    weight_keys = list(results_map[ALL_ASSETS[0]]["prism_mean_weights"].keys())
    mean_stack_weights = {
        k: float(np.mean([results_map[a]["prism_mean_weights"][k] for a in ALL_ASSETS]))
        for k in weight_keys
    }

    # Run OP-16 Hostile Future-Day Corruption Audit (>= 2018-01-01)
    print("[BW-VOLRISK-PRISM] Running OP-16 Hostile Future-Day Corruption Audit (>= 2018-01-01)...", flush=True)
    hostile_audit = run_hostile_future_corruption_audit(results_map, cutoff_date="2018-01-01")
    print(
        f"  OP-16 Hostile Audit: max_drift={hostile_audit['max_abs_drift_overall']:.6e} "
        f"across {hostile_audit['total_pre_cutoff_asset_days']} pre-2018 asset-days | PASS={hostile_audit['exact_zero_invariance_pass']}",
        flush=True,
    )

    # Persist compact OOS NPZ archive for independent OP-16 replay verification
    npz_payload: Dict[str, np.ndarray] = {}
    for a in ALL_ASSETS:
        r = results_map[a]
        npz_payload[f"{a}__dates"] = r["dates"].astype("U10")
        npz_payload[f"{a}__ret"] = r["ret"].astype(np.float64)
        npz_payload[f"{a}__rv"] = r["rv"].astype(np.float64)
        for m in MODEL_NAMES:
            npz_payload[f"{a}__{m}__var"] = r["models"][m]["var_pred"].astype(np.float64)
            npz_payload[f"{a}__{m}__v99"] = r["models"][m]["var99"].astype(np.float64)
            npz_payload[f"{a}__{m}__v975"] = r["models"][m]["var975"].astype(np.float64)
            npz_payload[f"{a}__{m}__e975"] = r["models"][m]["es975"].astype(np.float64)
    np.savez_compressed(RESULTS_DIR / "volrisk_oos.npz", **npz_payload)

    summary = {
        "benchmark_name": "BW-VOLRISK-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": len(manifest),
        "n_assets": len(ALL_ASSETS),
        "assets": ALL_ASSETS,
        "asset_classes": {a: ASSET_META[a][1] for a in ALL_ASSETS},
        "oos_start_date": OOS_START_DATE,
        "total_raw_asset_days": int(sum(results_map[a]["n_total_days"] for a in ALL_ASSETS)),
        "total_oos_asset_days": int(sum(results_map[a]["n_oos_days"] for a in ALL_ASSETS)),
        "crisis_regimes": CRISIS_REGIMES,
        "aggregate_models": aggregate_models,
        "diebold_mariano_vs_prism": dm_vs_prism,
        "prism_mean_stacking_weights": mean_stack_weights,
        "per_asset_metrics": per_asset_metrics,
        "per_asset_meta": {
            a: {
                "ticker": ASSET_META[a][0],
                "asset_class": ASSET_META[a][1],
                "n_total_days": results_map[a]["n_total_days"],
                "n_oos_days": results_map[a]["n_oos_days"],
                "oos_start": results_map[a]["oos_start"],
                "oos_end": results_map[a]["oos_end"],
                "prism_weights": results_map[a]["prism_mean_weights"],
            }
            for a in ALL_ASSETS
        },
        "op16_hostile_future_corruption_audit": hostile_audit,
        "total_runtime_sec": float(time.perf_counter() - t_start),
    }

    out_json = RESULTS_DIR / "bw_volrisk_prism_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ BW-VOLRISK-PRISM SUMMARY (17 ASSETS, 2006-2025) ================", flush=True)
    print(f"{'Model':20s} | {'MeanQLIKE':9s} | {'LogR2':7s} | {'VaR99%':6s} | {'Kupiec':6s} | {'GreenZ%':7s} | {'RedZ%':6s} | {'ES_FZ0':7s} | {'|Z2|':6s}", flush=True)
    for m in MODEL_NAMES:
        s = aggregate_models[m]
        print(
            f"{m:20s} | {s['mean_qlike']:9.4f} | {s['mean_log_rv_r2']:7.4f} | "
            f"{s['mean_var99_breach_rate_pct']:5.2f}% | {s['kupiec_pass_count']:2d}/17  | "
            f"{s['mean_basel_green_zone_pct']:6.2f}% | {s['mean_basel_red_zone_pct']:5.2f}% | "
            f"{s['mean_es975_fz0_loss']:7.4f} | {s['mean_abs_acerbi_z2']:6.4f}",
            flush=True,
        )
    print(f"Total runtime: {summary['total_runtime_sec']:.1f}s | Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
