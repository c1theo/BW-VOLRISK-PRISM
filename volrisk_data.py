"""
Official Global Multi-Asset Daily OHLCV Data Loader & SHA-256 Manifest Manager
for BW-VOLRISK-PRISM (2000-01-01 to 2025-12-31).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = DATA_DIR / "manifest_sha256.json"

# 17 Global Multi-Asset Forecast Benchmarks (Equities, G10 FX, Commodities, Rates)
# All 17 span >= 2003-12-01..2025-12-31 so every asset has a complete 20-year
# strictly chronological OOS evaluation window (2006-01-01..2025-12-31) covering
# GFC (2008-09), Euro Debt Crisis (2011), COVID-19 Crash (2020), and 2022 Rate Shock.
ASSET_META: Dict[str, Tuple[str, str]] = {
    "SP500": ("^GSPC", "US_Equity"),
    "NASDAQ": ("^IXIC", "US_Equity"),
    "DOWJONES": ("^DJI", "US_Equity"),
    "RUSSELL2000": ("^RUT", "US_Equity"),
    "FTSE100": ("^FTSE", "EU_Equity"),
    "DAX": ("^GDAXI", "EU_Equity"),
    "CAC40": ("^FCHI", "EU_Equity"),
    "SMI": ("^SSMI", "EU_Equity"),
    "NIKKEI225": ("^N225", "APAC_Equity"),
    "HANGSENG": ("^HSI", "APAC_Equity"),
    "ASX200": ("^AXJO", "APAC_Equity"),
    "EURUSD": ("EURUSD=X", "FX"),
    "GBPUSD": ("GBPUSD=X", "FX"),
    "USDJPY": ("JPY=X", "FX"),
    "GOLD": ("GC=F", "Commodity"),
    "WTI_CRUDE": ("CL=F", "Commodity"),
    "US10Y_YIELD": ("^TNX", "Rates"),
}

EXOG_ASSETS: Dict[str, Tuple[str, str]] = {
    "VIX": ("^VIX", "Volatility_Index"),
}

ALL_ASSETS: List[str] = list(ASSET_META.keys())
OOS_START_DATE = "2006-01-01"
RV_FLOOR = 1e-8  # Daily variance floor (0.01% daily vol = 0.16% annualized vol)

# Canonical Macro-Financial Crisis Regimes inside 2006-2025 OOS
CRISIS_REGIMES: Dict[str, Tuple[str, str]] = {
    "GFC_2008_2009": ("2008-09-01", "2009-06-30"),
    "Euro_Debt_2011": ("2011-07-01", "2011-12-31"),
    "COVID_2020": ("2020-02-15", "2020-06-30"),
    "Rate_Shock_2022": ("2022-01-01", "2022-12-31"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_or_verify_manifest(write_if_missing: bool = True) -> Dict[str, str]:
    """Compute or verify SHA-256 digests for all 18 official OHLCV CSV files."""
    expected_files = [f"{a}.csv" for a in list(ASSET_META.keys()) + list(EXOG_ASSETS.keys())]
    digests: Dict[str, str] = {}
    for fn in expected_files:
        p = DATA_DIR / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing official OHLCV file: {p}")
        digests[fn] = sha256_file(p)

    if MANIFEST_PATH.exists():
        stored = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for fn, digest in stored.items():
            if fn in digests and digests[fn] != digest:
                raise ValueError(f"SHA-256 mismatch for {fn}: {digests[fn]} != {digest}")
    elif write_if_missing:
        MANIFEST_PATH.write_text(json.dumps(digests, indent=2, sort_keys=True), encoding="utf-8")
    return digests


def compute_ohlcv_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly point-in-time daily return & Garman-Klass-Yang-Zhang (2000)
    overnight-jump-inclusive range-based realized variance computation.

    Each row t uses ONLY bar t and close_{t-1} (ZERO future lookahead).
    """
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"]).dt.strftime("%Y-%m-%d")
    d = d.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)

    # Strictly point-in-time positive price filter (removes e.g. 2020-04-20 negative WTI close)
    pos_mask = (d["Open"] > 0) & (d["High"] > 0) & (d["Low"] > 0) & (d["Close"] > 0)
    d = d.loc[pos_mask].reset_index(drop=True)

    o = d["Open"].to_numpy(dtype=np.float64)
    h = d["High"].to_numpy(dtype=np.float64)
    l = d["Low"].to_numpy(dtype=np.float64)
    c = d["Close"].to_numpy(dtype=np.float64)

    # Point-in-time bar envelope sanitization (fixes single corrupted Yahoo bar where H < L)
    h_clean = np.maximum.reduce([o, h, l, c])
    l_clean = np.minimum.reduce([o, h, l, c])

    prev_c = np.roll(c, 1)
    prev_c[0] = o[0]

    # Exact close-to-close log return
    ret = np.log(c / prev_c)
    ret[0] = 0.0

    # Overnight log jump, intraday range, and open-to-close move
    u_open = np.log(o / prev_c)
    u_open[0] = 0.0
    u_hl = np.log(h_clean / l_clean)
    u_co = np.log(c / o)

    # Exact Garman-Klass-Yang-Zhang (2000 J. Business) daily realized variance:
    # RV_GKYZ = u_open^2 + 0.5 * u_hl^2 - (2*ln(2) - 1) * u_co^2
    # Automatically reduces to exact r_t^2 when High == Low (e.g. halted or early bars).
    gk_coeff = 2.0 * np.log(2.0) - 1.0
    rv_gkyz = (u_open ** 2) + 0.5 * (u_hl ** 2) - gk_coeff * (u_co ** 2)

    # Rogers-Satchell (1991) drift-independent intraday variance + overnight jump
    u_ho = np.log(h_clean / o)
    u_lo = np.log(l_clean / o)
    u_hc = np.log(h_clean / c)
    u_lc = np.log(l_clean / c)
    rv_rs = (u_open ** 2) + np.maximum(0.0, u_ho * u_hc + u_lo * u_lc)

    # Strict non-negativity floor (1e-8 daily variance)
    rv = np.maximum(rv_gkyz, RV_FLOOR)
    rv_rs = np.maximum(rv_rs, RV_FLOOR)
    sq_ret = np.maximum(ret ** 2, RV_FLOOR)

    # Patton-Sheppard (2015 Rev. Econ. Stat.) signed semivariance decomposition
    rv_pos = np.where(ret >= 0.0, rv, RV_FLOOR)
    rv_neg = np.where(ret < 0.0, rv, RV_FLOOR)

    # Drop row 0 (no prior close)
    out = pd.DataFrame(
        {
            "Date": d["Date"].iloc[1:].to_numpy(),
            "Close": c[1:],
            "ret": ret[1:],
            "sq_ret": sq_ret[1:],
            "rv": rv[1:],
            "log_rv": np.log(rv[1:]),
            "rv_rs": rv_rs[1:],
            "rv_pos": rv_pos[1:],
            "rv_neg": rv_neg[1:],
            "log_rv_pos": np.log(rv_pos[1:]),
            "log_rv_neg": np.log(rv_neg[1:]),
            "u_open_sq": np.maximum(u_open[1:] ** 2, RV_FLOOR),
            "u_hl_sq": np.maximum(u_hl[1:] ** 2, RV_FLOOR),
        }
    )
    return out


def load_all_assets(
    data_dir: Path | None = None,
    corrupt_after_date: str | None = None,
    corrupt_scale: float = 10.0,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Load all 17 forecast target assets plus VIX exogenous index.

    If `corrupt_after_date` is set (OP-16 Hostile Future-Day Corruption Audit),
    all OHLC prices on dates >= `corrupt_after_date` are violently perturbed
    BEFORE any returns, realized variances, or cross-asset spillovers are computed.
    """
    base = data_dir if data_dir is not None else DATA_DIR
    rng = np.random.default_rng(20261226)

    def _load_one(name: str) -> pd.DataFrame:
        df = pd.read_csv(base / f"{name}.csv")
        if corrupt_after_date is not None:
            mask = df["Date"] >= corrupt_after_date
            if mask.any():
                # Hostile +/- 1000% multiplicative chaos strictly after cutoff
                mult = np.exp(rng.uniform(-2.0, 2.5, size=int(mask.sum()))) * corrupt_scale
                for col in ["Open", "High", "Low", "Close"]:
                    df.loc[mask, col] = df.loc[mask, col].to_numpy(dtype=np.float64) * mult
                # Also invert high/low randomly on future days to test robustness
                df.loc[mask, "High"] = df.loc[mask, ["Open", "High", "Low", "Close"]].max(axis=1) * 1.5
                df.loc[mask, "Low"] = df.loc[mask, ["Open", "High", "Low", "Close"]].min(axis=1) * 0.5
        return df

    assets: Dict[str, pd.DataFrame] = {}
    for name in ALL_ASSETS:
        assets[name] = compute_ohlcv_series(_load_one(name))

    vix_raw = _load_one("VIX")
    vix_raw["Date"] = pd.to_datetime(vix_raw["Date"]).dt.strftime("%Y-%m-%d")
    vix_raw = vix_raw.sort_values("Date").drop_duplicates("Date")
    vix_raw = vix_raw.loc[vix_raw["Close"] > 0].reset_index(drop=True)
    # Convert annualized VIX (%) into daily variance equivalent: (VIX/100)^2 / 252
    vix_df = pd.DataFrame(
        {
            "Date": vix_raw["Date"].to_numpy(),
            "vix_close": vix_raw["Close"].to_numpy(dtype=np.float64),
            "log_vix_var": np.log(np.maximum(((vix_raw["Close"].to_numpy(dtype=np.float64) / 100.0) ** 2) / 252.0, RV_FLOOR)),
        }
    )
    return assets, vix_df


def build_causal_cross_asset_panel(
    assets: Dict[str, pd.DataFrame], vix_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Build a strictly calendar-aligned panel of daily log(RV) across all 17 assets + VIX.
    CRITICAL CAUSAL RULE: Every consumer MUST shift by >= 1 calendar day (strictly < date_t)
    before constructing any feature for forecasting day t, ensuring zero timezone or same-day
    lookahead across US, European, and Asia-Pacific closing bells!
    """
    all_dates = sorted(set().union(*[set(df["Date"].tolist()) for df in assets.values()], set(vix_df["Date"].tolist())))
    panel = pd.DataFrame({"Date": all_dates})
    for name in ALL_ASSETS:
        sub = assets[name][["Date", "log_rv"]].rename(columns={"log_rv": f"lrv_{name}"})
        panel = panel.merge(sub, on="Date", how="left")
    panel = panel.merge(vix_df[["Date", "log_vix_var", "vix_close"]], on="Date", how="left")
    # Forward-fill ONLY from strictly past dates (handles regional market holidays cleanly)
    panel = panel.sort_values("Date").ffill().reset_index(drop=True)
    return panel
