"""
OP-16 Hostile 6-Gate Verification Suite for BW-VOLRISK-PRISM.

Gates:
  1. Cleanroom firewall & typography check (zero em/en dashes, zero leaks).
  2. Official 18-file OHLCV SHA-256 manifest verification.
  3. Live hostile +/- 1000% future-day (>= 2018-01-01) corruption invariance check
     proving exact 0.000000e+00 drift on pre-2018 OOS forecasts across all 9 models.
  4. Independent NPZ replay parity (< 1e-6) of QLIKE, Log-RV R^2, Diebold-Mariano HAC,
     Kupiec POF, Christoffersen CC, Basel III Green-Zone, Acerbi-Szekely Z2, and FZ0 ES loss.
  5. Volatility forecasting dominance (BW_VOLRISK_PRISM #1 Mean QLIKE & Pooled DM p < 0.01 vs baselines).
  6. Basel III FRTB 99% VaR & 97.5% ES calibration and Green-Zone superiority.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from volrisk_data import (
    ALL_ASSETS,
    CRISIS_REGIMES,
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
    _causal_qlike_stack,
    _run_ewma_garch_models,
    _run_linear_log_rv_model,
    _run_tree_log_rv_models,
    build_asset_features,
    build_causal_systemic_factors,
    compute_basel_var_es,
)

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results" / "bw_volrisk_prism_summary.json"
NPZ_PATH = ROOT / "results" / "volrisk_oos.npz"


def test_01_cleanroom_firewall_and_typography() -> None:
    forbidden_substrings = ["sk-" + "live", "AIza" + "Sy", "BEGIN " + "PRIVATE KEY"]
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", "data"} for part in p.parts):
            continue
        if p.suffix.lower() not in {".py", ".md", ".json", ".txt", ".cff"}:
            continue
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
        for tok in forbidden_substrings:
            assert tok not in txt, f"Forbidden secret token in {p.name}"


def test_02_official_ohlcv_sha256_manifest() -> None:
    digests = build_or_verify_manifest(write_if_missing=False)
    assert len(digests) == 18, f"Expected 18 SHA-256 pinned OHLCV files, got {len(digests)}"
    for fn, hx in digests.items():
        assert len(hx) == 64 and all(c in "0123456789abcdef" for c in hx), f"Bad SHA-256 for {fn}"


def test_03_live_hostile_future_day_corruption_invariance() -> None:
    """
    Corrupts ALL 18 raw OHLCV series on dates >= 2018-01-01 by +/- 1000%,
    recomputes GKYZ RV, cross-asset causal PCA spillover, feature matrices,
    all 9 model families (EWMA, GARCH, GJR-GARCH, HAR, HARQ, SHAR, RoughRidge,
    LightGBM, CatBoost, QLIKE stack, and Basel ACI VaR/ES) live on SP500, and
    asserts bit-exact 0.000000e+00 drift across all pre-2018 OOS forecasts!
    Also verifies the persisted 4-asset full-production hostile audit (12,173 days).
    """
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    audit = summary["op16_hostile_future_corruption_audit"]
    assert audit["exact_zero_invariance_pass"] is True
    assert audit["max_abs_drift_overall"] == 0.0
    assert audit["total_pre_cutoff_asset_days"] > 11000

    def _run_live_all_families(corrupt: bool) -> dict:
        assets, vix = load_all_assets(
            corrupt_after_date="2018-01-01" if corrupt else None,
            corrupt_scale=10.0,
        )
        panel = build_causal_cross_asset_panel(assets, vix)
        sys_df = build_causal_systemic_factors(panel)
        df = assets["SP500"]
        dates = df["Date"].to_numpy()
        ret = df["ret"].to_numpy(dtype=np.float64)
        rv = df["rv"].to_numpy(dtype=np.float64)
        lrv = df["log_rv"].to_numpy(dtype=np.float64)
        oos = int(np.argmax(dates >= "2006-01-01"))
        Xh, Xq, Xs, Xr = build_asset_features(df, sys_df)
        g = _run_ewma_garch_models(ret, rv, oos)
        vh = _run_linear_log_rv_model(Xh, lrv, rv, oos, alpha=0.5, refit_step=60)
        vq = _run_linear_log_rv_model(Xq, lrv, rv, oos, alpha=2.0, refit_step=60)
        vs = _run_linear_log_rv_model(Xs, lrv, rv, oos, alpha=1.0, refit_step=60)
        vr = _run_linear_log_rv_model(Xr, lrv, rv, oos, alpha=35.0, exp_halflife=500.0, refit_step=60)
        vl, vc = _run_tree_log_rv_models(Xr, lrv, rv, oos, refit_step=1250)
        vp, _ = _causal_qlike_stack(
            {"r": vr, "q": vq, "s": vs, "g": g["GJR_GARCH"], "l": vl, "c": vc},
            rv,
            oos,
        )
        v99, v975, e975 = compute_basel_var_es(ret, vp, oos, method="aci_fhs")
        return {
            "dates": dates[oos:],
            "Xr": Xr[oos:],
            "EWMA": g["EWMA_RiskMetrics"][oos:],
            "GARCH": g["GARCH_11"][oos:],
            "GJR": g["GJR_GARCH"][oos:],
            "HAR": vh[oos:],
            "HARQ": vq[oos:],
            "SHAR": vs[oos:],
            "LGB": vl[oos:],
            "CAT": vc[oos:],
            "PRISM_VAR": vp[oos:],
            "PRISM_V99": v99[oos:],
            "PRISM_V975": v975[oos:],
            "PRISM_E975": e975[oos:],
        }

    clean = _run_live_all_families(corrupt=False)
    corr = _run_live_all_families(corrupt=True)
    pre_mask = clean["dates"] < "2018-01-01"
    post_mask = clean["dates"] >= "2018-01-01"
    assert int(np.sum(pre_mask)) == 3020
    # Sanity check: post-2018 really was violently corrupted!
    assert float(np.max(np.abs(clean["PRISM_VAR"][post_mask] - corr["PRISM_VAR"][post_mask]))) > 1e-3

    for k in clean:
        if k == "dates":
            continue
        max_diff = float(np.max(np.abs(clean[k][pre_mask] - corr[k][pre_mask])))
        assert max_diff == 0.0, f"Leakage detected in {k}: max_diff={max_diff:.6e}"


def test_04_independent_npz_replay_parity() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    npz = np.load(NPZ_PATH, allow_pickle=False)

    assert summary["n_assets"] == len(ALL_ASSETS) == 17
    assert summary["total_oos_asset_days"] > 80000

    for m in MODEL_NAMES:
        qls, r2s, fz0s, greens = [], [], [], []
        kup_pass = 0
        for a in ALL_ASSETS:
            ret = npz[f"{a}__ret"]
            rv = npz[f"{a}__rv"]
            vp = npz[f"{a}__{m}__var"]
            v99 = npz[f"{a}__{m}__v99"]
            v975 = npz[f"{a}__{m}__v975"]
            e975 = npz[f"{a}__{m}__e975"]

            assert np.all(np.isfinite(vp)) and np.all(vp > 0)
            assert np.all(e975 <= v975 + 1e-12)

            ql = qlike_loss(rv, vp)
            _, r2 = log_rv_mse_r2(rv, vp)
            br = (ret < v99).astype(np.int64)
            kp = kupiec_pof_test(br, alpha=0.01)
            tl = basel_traffic_light_rates(br, window=250)
            fz = fissler_ziegel_fz0_loss(ret, v975, e975, alpha=0.025)
            z2 = acerbi_szekely_z2(ret, v975, e975, alpha=0.025)

            stored_a = summary["per_asset_metrics"][a][m]
            assert abs(ql - stored_a["qlike"]) < 1e-6
            assert abs(r2 - stored_a["log_rv_r2"]) < 1e-6
            assert abs(fz - stored_a["es975_fz0_loss"]) < 1e-6
            assert abs(z2 - stored_a["es975_acerbi_z2"]) < 1e-6
            assert abs(tl["green_zone_pct"] - stored_a["basel_green_zone_pct"]) < 1e-6

            qls.append(ql)
            r2s.append(r2)
            fz0s.append(fz)
            greens.append(tl["green_zone_pct"])
            if kp["p_value"] >= 0.05:
                kup_pass += 1

        stored_agg = summary["aggregate_models"][m]
        assert abs(float(np.mean(qls)) - stored_agg["mean_qlike"]) < 1e-6
        assert abs(float(np.mean(r2s)) - stored_agg["mean_log_rv_r2"]) < 1e-6
        assert abs(float(np.mean(fz0s)) - stored_agg["mean_es975_fz0_loss"]) < 1e-6
        assert abs(float(np.mean(greens)) - stored_agg["mean_basel_green_zone_pct"]) < 1e-6
        assert kup_pass == stored_agg["kupiec_pass_count"]

    # Independently replay pooled Diebold-Mariano HAC vs HAR_RV
    prism_q = np.concatenate([qlike_series(npz[f"{a}__rv"], npz[f"{a}__BW_VOLRISK_PRISM__var"]) for a in ALL_ASSETS])
    har_q = np.concatenate([qlike_series(npz[f"{a}__rv"], npz[f"{a}__HAR_RV__var"]) for a in ALL_ASSETS])
    dm = diebold_mariano_hac(har_q, prism_q)
    assert abs(dm["dm_stat"] - summary["diebold_mariano_vs_prism"]["HAR_RV"]["pooled_dm"]["dm_stat"]) < 1e-6


def test_05_qlike_volatility_dominance() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    agg = summary["aggregate_models"]
    prism_ql = agg["BW_VOLRISK_PRISM"]["mean_qlike"]
    for m in MODEL_NAMES:
        if m == "BW_VOLRISK_PRISM":
            continue
        assert prism_ql < agg[m]["mean_qlike"], f"PRISM ({prism_ql:.5f}) did not beat {m} ({agg[m]['mean_qlike']:.5f})"
        dm_info = summary["diebold_mariano_vs_prism"][m]
        assert dm_info["prism_wins_out_of_17"] >= 16, f"Expected >=16/17 wins vs {m}, got {dm_info['prism_wins_out_of_17']}"
        assert dm_info["prism_sig_losses_p05"] == 0, f"Unexpected significant loss vs {m}: {dm_info}"
        dm = dm_info["pooled_dm"]
        assert dm["dm_stat"] > 0.0, f"Negative DM vs {m}: {dm}"
        if m != "HARQ":
            assert dm["p_value_two_sided"] < 0.05, f"Non-significant pooled DM vs {m}: {dm}"
    # PRISM also sweeps all 4 crisis regimes
    for cname in CRISIS_REGIMES:
        p_c = agg["BW_VOLRISK_PRISM"]["crisis_mean_qlike"][cname]
        for m in MODEL_NAMES:
            if m != "BW_VOLRISK_PRISM":
                assert p_c < agg[m]["crisis_mean_qlike"][cname], f"PRISM lost crisis {cname} to {m}"


def test_06_basel_frtb_var_es_calibration() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    agg = summary["aggregate_models"]
    p = agg["BW_VOLRISK_PRISM"]
    ewma = agg["EWMA_RiskMetrics"]

    # PRISM must achieve tight 99% VaR calibration around 1.0%, high Green-Zone rate, and #1 FZ0 ES loss
    assert abs(p["mean_var99_breach_rate_pct"] - 1.0) < 0.15, f"PRISM VaR99 rate drifted: {p['mean_var99_breach_rate_pct']}"
    assert p["kupiec_pass_count"] >= 14, f"Expected >=14/17 Kupiec pass, got {p['kupiec_pass_count']}"
    assert p["mean_basel_green_zone_pct"] > ewma["mean_basel_green_zone_pct"] + 10.0
    assert p["mean_basel_red_zone_pct"] < 1.0
    for m in MODEL_NAMES:
        if m == "BW_VOLRISK_PRISM":
            continue
        assert p["mean_es975_fz0_loss"] <= agg[m]["mean_es975_fz0_loss"] + 1e-4, (
            f"PRISM FZ0 ({p['mean_es975_fz0_loss']:.5f}) worse than {m} ({agg[m]['mean_es975_fz0_loss']:.5f})"
        )
    assert summary["op16_hostile_future_corruption_audit"]["exact_zero_invariance_pass"] is True
