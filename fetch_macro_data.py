#!/usr/bin/env python3
"""
================================================================================
GLOBAL MACRO TRADING PIPELINE (Greg Gliner Framework)
================================================================================
Automatisierte Daten-Pipeline für GitHub Actions zur Generierung von
`data/market_data.json` für das Global Macro Trading Dashboard.

Verlässliche, kostenfreie & offizielle Datenquellen (ohne API-Key lauffähig):
  1. FRED (Federal Reserve Bank of St. Louis) — Offizielle CSV-Schnittstelle
     (Zinskurve 2s/10s, 10Y Realzinsen/TIPS, High Yield OAS, SOFR/EFFR,
      Core PCE Inflation, Industrial Production, Fed-Bilanz, EZB-Zins)
  2. CFTC (Commodity Futures Trading Commission) — Offizielle Socrata Open API
     (Wöchentliche Commitments of Traders Daten, 3-Jahres-Z-Score)
  3. Yahoo Finance (yfinance) — Marktpreise, 20T-ATR (N), 50/200 MA-Matrix,
     VIX & VIX-Kurve, 90T-Cross-Asset-Korrelationen & 180T-DXY-Analog.

Verwendung:
  1) Repository-Dateien (requirements.txt & GitHub Action) automatisch anlegen:
     python fetch_macro_data.py --init-repo

  2) Marktdaten abrufen und `data/market_data.json` erzeugen:
     python fetch_macro_data.py
================================================================================
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf


# ==============================================================================
# KONFIGURATION & KONSTANTEN
# ==============================================================================

OUTPUT_PATH = Path("data/market_data.json")
HTTP_TIMEOUT = 20

# Offizielle FRED-Zeitreihen (St. Louis Fed)
FRED_SERIES = {
    "T10Y2Y": "T10Y2Y",                  # US 10Y-2Y Treasury Spread (%)
    "DFII10": "DFII10",                  # US 10Y TIPS Real Yield (%)
    "HY_OAS": "BAMLH0A0HYM2",            # ICE BofA US High Yield OAS (%)
    "SOFR": "SOFR",                      # Secured Overnight Financing Rate (%)
    "EFFR": "EFFR",                      # Effective Federal Funds Rate (%)
    "CORE_PCE": "PCEPILFE",              # Core PCE Price Index (Index)
    "INDPRO": "INDPRO",                  # US Industrial Production (Index)
    "UNRATE": "UNRATE",                  # US Unemployment Rate (%)
    "FED_ASSETS": "WALCL",               # Fed Total Assets (Mio. USD)
    "ECB_DFR": "ECBDFR",                 # ECB Deposit Facility Rate (%)
    "US_10Y": "DGS10",                   # US 10Y Nominal Yield (%)
    "US_2Y": "DGS2",                     # US 2Y Nominal Yield (%)
    "MKT_CAP_GDP": "DDDM01USA156NWDB",   # US Stock Market Cap / GDP (%)
}

# CFTC Commitments of Traders (Legacy Futures Only — Offizielle Socrata API)
CFTC_LEGACY_URL = "https://publicreporting.cftc.gov/resource/jun7-fc8e.json"
CFTC_MARKETS = {
    "DXY": "U.S. DOLLAR INDEX - ICE FUTURES U.S.",
    "EURUSD": "EURO FX - CHICAGO MERCANTILE EXCHANGE",
    "USDJPY": "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE",
    "AUDUSD": "AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE",
    "SPX": "E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE",
    "UST10Y": "UST 10Y NOTE - CHICAGO BOARD OF TRADE",
    "WTI": "CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE",
    "COPPER": "COPPER- #1 - COMMODITY EXCHANGE INC.",
    "GOLD": "GOLD - COMMODITY EXCHANGE INC.",
}

# Asset-Universum (identisch zum Dashboard)
ASSET_UNIVERSE = [
    {
        "id": "DXY",
        "name": "US Dollar Index",
        "ticker": "DX-Y.NYB",
        "assetClass": "FX",
        "illiquidity": 0.05,
        "tailRisk": 0.15,
        "inflationSensitivity": "Positiv (Hawkish Fed)",
    },
    {
        "id": "EURUSD",
        "name": "Euro / US Dollar",
        "ticker": "EURUSD=X",
        "assetClass": "FX",
        "illiquidity": 0.05,
        "tailRisk": 0.20,
        "inflationSensitivity": "Negativ",
    },
    {
        "id": "USDJPY",
        "name": "US Dollar / Japanese Yen",
        "ticker": "JPY=X",
        "assetClass": "FX",
        "illiquidity": 0.10,
        "tailRisk": 0.55,
        "inflationSensitivity": "Hoch (BoJ-Pivot)",
    },
    {
        "id": "AUDUSD",
        "name": "Australian Dollar / USD",
        "ticker": "AUDUSD=X",
        "assetClass": "FX",
        "illiquidity": 0.15,
        "tailRisk": 0.40,
        "inflationSensitivity": "Positiv (Rohstoffe)",
    },
    {
        "id": "SPX",
        "name": "S&P 500 Index",
        "ticker": "^GSPC",
        "assetClass": "Equities",
        "illiquidity": 0.05,
        "tailRisk": 0.35,
        "inflationSensitivity": "Negativ bei Spike",
    },
    {
        "id": "SX5E",
        "name": "Euro Stoxx 50",
        "ticker": "^STOXX50E",
        "assetClass": "Equities",
        "illiquidity": 0.10,
        "tailRisk": 0.30,
        "inflationSensitivity": "Gemischt",
    },
    {
        "id": "EEM",
        "name": "MSCI Emerging Markets",
        "ticker": "EEM",
        "assetClass": "Equities",
        "illiquidity": 0.25,
        "tailRisk": 0.45,
        "inflationSensitivity": "Positiv (Exporteure)",
    },
    {
        "id": "UST10Y",
        "name": "US 10Y Treasury Note (ETF Proxy)",
        "ticker": "IEF",
        "assetClass": "Fixed Income",
        "illiquidity": 0.05,
        "tailRisk": 0.20,
        "inflationSensitivity": "Stark Negativ",
    },
    {
        "id": "BUND10Y",
        "name": "Euro Gov Bond 7-10Y (Bund Proxy)",
        "ticker": "IBGM.L",
        "assetClass": "Fixed Income",
        "illiquidity": 0.05,
        "tailRisk": 0.15,
        "inflationSensitivity": "Stark Negativ",
    },
    {
        "id": "WTI",
        "name": "WTI Crude Oil",
        "ticker": "CL=F",
        "assetClass": "Commodities",
        "illiquidity": 0.10,
        "tailRisk": 0.50,
        "inflationSensitivity": "Inflationstreiber",
    },
    {
        "id": "COPPER",
        "name": "Copper (Dr. Copper)",
        "ticker": "HG=F",
        "assetClass": "Commodities",
        "illiquidity": 0.15,
        "tailRisk": 0.35,
        "inflationSensitivity": "Positiv (Wachstum)",
    },
    {
        "id": "GOLD",
        "name": "Gold Spot Futures",
        "ticker": "GC=F",
        "assetClass": "Commodities",
        "illiquidity": 0.05,
        "tailRisk": 0.25,
        "inflationSensitivity": "Anti-Fiat / Real Rates",
    },
]

# Zusätzliche Hilfs-Ticker für Korrelationen & Indikatoren
AUX_TICKERS = [
    "^VIX",      # CBOE VIX Spot
    "^VIX3M",    # CBOE 3-Month Volatility (für VIX Contango/Backwardation)
    "BDRY",      # Breakwave Dry Bulk Shipping ETF (Baltic Dry Proxy)
    "CLP=X",     # USD/CLP (für Copper vs. CLP/USD Korrelation)
    "CAD=X",     # USD/CAD (für WTI vs. CAD/USD Korrelation)
    "MXN=X",     # USD/MXN (für Carry-to-Risk Ratio)
    "TLT",       # US 20Y+ Treasury (für Event-Queries)
]

# Historische Stress-Tests nach Gliner (Tabelle 2.1 + moderne Schocks)
STRESS_TESTS = [
    {"event": "Lehman Bankruptcy (Sep 2008)", "date": "2008-09-15", "spx": -8.8, "ust10y": 2.9, "dxy": 1.8, "gold": 4.2, "wti": -10.5},
    {"event": "Black Monday (Okt 1987)", "date": "1987-10-19", "spx": -20.5, "ust10y": 4.5, "dxy": -1.4, "gold": 2.1, "wti": -4.2},
    {"event": "Flash Crash (Mai 2010)", "date": "2010-05-06", "spx": -3.2, "ust10y": 1.4, "dxy": 1.2, "gold": 1.8, "wti": -4.8},
    {"event": "Japan Earthquake (Mär 2011)", "date": "2011-03-11", "spx": -2.1, "ust10y": 1.1, "dxy": -0.9, "gold": 0.9, "wti": -3.1},
    {"event": "COVID-19 Liquidity Shock (Mär 2020)", "date": "2020-03-16", "spx": -12.0, "ust10y": 2.4, "dxy": 2.1, "gold": -3.2, "wti": -11.4},
    {"event": "2022 Inflation & Rate Shock", "date": "2022-06-13", "spx": -3.9, "ust10y": -2.1, "dxy": 1.1, "gold": -1.9, "wti": -2.5},
]


# ==============================================================================
# HILFSFUNKTIONEN
# ==============================================================================

def clamp(val: float, low: float = -2.0, high: float = 2.0) -> float:
    """Begrenzt einen Wert sauber auf das Intervall [low, high]."""
    if val is None or math.isnan(val) or math.isinf(val):
        return 0.0
    return round(float(max(low, min(high, val))), 2)


def safe_float(val: Any, default: float = 0.0) -> float:
    """Konvertiert Werte sicher in float."""
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


# ==============================================================================
# 1. DATENBESCHAFFUNG: FRED (ST. LOUIS FED)
# ==============================================================================

def fetch_fred_series(series_id: str) -> pd.Series:
    """
    Lädt eine offizielle Zeitreihe direkt von der St. Louis Fed (FRED CSV).
    Benötigt keinen API-Key und ist extrem zuverlässig.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        date_col = df.columns[0]
        val_col = df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[date_col, val_col]).set_index(date_col)
        return df[val_col].sort_index()
    except Exception as exc:
        print(f"[WARN] FRED-Abruf für {series_id} fehlgeschlagen: {exc}", file=sys.stderr)
        return pd.Series(dtype=float)


def load_all_fred() -> Dict[str, pd.Series]:
    """Lädt alle konfigurierten FRED-Zeitreihen."""
    print("-> Lade offizielle Makro-Daten von FRED (St. Louis Fed)...")
    data: Dict[str, pd.Series] = {}
    for key, sid in FRED_SERIES.items():
        data[key] = fetch_fred_series(sid)
    return data


# ==============================================================================
# 2. DATENBESCHAFFUNG: CFTC COMMITMENTS OF TRADERS (OPEN DATA API)
# ==============================================================================

def fetch_cftc_positioning(market_name: str, invert: bool = False) -> Dict[str, Any]:
    """
    Ruft die letzten ~156 Wochen (3 Jahre) der offiziellen CFTC Legacy Futures
    Positioning-Daten ab und berechnet Net Speculative % of Open Interest
    sowie den 3-Jahres-Z-Score (Kap. 5 Contrarian-Filter).
    """
    default_res = {"netSpecPctOI": 0.0, "zScore3Y": 0.0, "signal": "Neutral"}
    try:
        params = {
            "$where": f"market_and_exchange_names='{market_name}'",
            "$order": "report_date_as_yyyy_mm_dd DESC",
            "$limit": 156,
        }
        resp = requests.get(CFTC_LEGACY_URL, params=params, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        rows = resp.json()
        if not rows or len(rows) < 20:
            return default_res

        pct_series: List[float] = []
        for r in rows:
            oi = safe_float(r.get("open_interest_all"), 0.0)
            nc_long = safe_float(r.get("noncomm_positions_long_all"), 0.0)
            nc_short = safe_float(r.get("noncomm_positions_short_all"), 0.0)
            if oi > 0:
                net_pct = ((nc_long - nc_short) / oi) * 100.0
                if invert:
                    net_pct = -net_pct
                pct_series.append(net_pct)

        if len(pct_series) < 20:
            return default_res

        arr = np.array(pct_series, dtype=float)
        latest = float(arr[0])
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        z_score = (latest - mean) / std if std > 1e-6 else 0.0

        if z_score >= 1.5:
            signal = "Extreme Long"
        elif z_score <= -1.5:
            signal = "Extreme Short"
        else:
            signal = "Neutral"

        return {
            "netSpecPctOI": round(latest, 1),
            "zScore3Y": round(z_score, 2),
            "signal": signal,
        }
    except Exception as exc:
        print(f"[WARN] CFTC-Abruf für {market_name} fehlgeschlagen: {exc}", file=sys.stderr)
        return default_res


def load_all_cftc() -> Dict[str, Dict[str, Any]]:
    """Lädt CFTC-Positionierungen für alle relevanten Futures-Märkte."""
    print("-> Lade offizielle Positioning-Daten von der CFTC API...")
    res: Dict[str, Dict[str, Any]] = {}
    for asset_id, mkt_name in CFTC_MARKETS.items():
        # Hinweis: CFTC misst JPY-Futures (JPY/USD), unser Dashboard zeigt USD/JPY -> invertieren
        invert = asset_id == "USDJPY"
        res[asset_id] = fetch_cftc_positioning(mkt_name, invert=invert)
    return res


# ==============================================================================
# 3. DATENBESCHAFFUNG: YAHOO FINANCE (MARKTDATEN, ATR, MA, ANALOG)
# ==============================================================================

def load_market_history() -> Tuple[Dict[str, pd.DataFrame], pd.Series]:
    """
    Lädt 3 Jahre tägliche OHLC-Daten für alle Assets & Hilfs-Ticker sowie
    10 Jahre Historie für DXY (für den 180-Tage-Analog in Kap. 3).
    """
    print("-> Lade Marktdaten von Yahoo Finance (yfinance)...")
    tickers = list({a["ticker"] for a in ASSET_UNIVERSE} | set(AUX_TICKERS))
    history: Dict[str, pd.DataFrame] = {}

    for t in tickers:
        try:
            df = yf.download(t, period="3y", interval="1d", progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not df.empty and "Close" in df.columns:
                history[t] = df.dropna(subset=["Close"])
        except Exception as exc:
            print(f"[WARN] yfinance Fehler für {t}: {exc}", file=sys.stderr)

    # 10-Jahres-Historie für DXY-Analog
    dxy_long = pd.Series(dtype=float)
    try:
        df_dxy = yf.download("DX-Y.NYB", period="10y", interval="1d", progress=False, auto_adjust=True)
        if isinstance(df_dxy.columns, pd.MultiIndex):
            df_dxy.columns = df_dxy.columns.get_level_values(0)
        if not df_dxy.empty and "Close" in df_dxy.columns:
            dxy_long = df_dxy["Close"].dropna()
    except Exception as exc:
        print(f"[WARN] DXY 10Y Historie fehlgeschlagen: {exc}", file=sys.stderr)

    return history, dxy_long


def compute_atr20(df: pd.DataFrame) -> float:
    """
    Berechnet 'N' nach Gliner / Turtle Traders (Kap. 2, S. 50):
    20-Tage-EMA der True Range.
    """
    if df.empty or len(df) < 22:
        return 0.0
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (prev_close - low).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / 20, adjust=False).mean().iloc[-1]
    return safe_float(atr, 0.0)


def compute_trend_matrix(close: pd.Series) -> Tuple[Dict[str, str], float]:
    """
    Berechnet die Moving-Average-Trend-Matrix (Kap. 2 Tab. 2.3 & Kap. 5):
    - Short-Term MA (50T) vs. Preis & Steigung
    - Long-Term MA (200T) vs. Preis
    Gibt zudem einen Trend-Faktor-Score (-2 bis +2) zurück.
    """
    if len(close) < 205:
        return {"stMA": "+", "ltMA": "+", "state": "Trend"}, 0.0

    price = float(close.iloc[-1])
    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma200 = float(close.rolling(200).mean().iloc[-1])
    ma50_prev = float(close.rolling(50).mean().iloc[-10])

    st_pos = price >= ma50 and ma50 >= ma50_prev
    lt_pos = price >= ma200

    st_sign = "+" if st_pos else "-"
    lt_sign = "+" if lt_pos else "-"

    if st_pos and lt_pos:
        state = "Trend"
    elif (not st_pos) and (not lt_pos):
        state = "Trend"  # Abwärtstrend (Short-Trend)
    elif st_pos and (not lt_pos):
        state = "New Trend"
    else:
        state = "Trend Reversal"

    # Quantitativer Trend-Score (-2 bis +2) aus Abstand zu MA50/MA200 + 3M Momentum
    dist_50 = (price / ma50 - 1.0) * 100.0
    dist_200 = (price / ma200 - 1.0) * 100.0
    mom_3m = (price / float(close.iloc[-63]) - 1.0) * 100.0 if len(close) > 63 else 0.0
    raw_trend = (dist_50 * 0.12) + (dist_200 * 0.06) + (mom_3m * 0.08)
    return {"stMA": st_sign, "ltMA": lt_sign, "state": state}, clamp(raw_trend, -2.0, 2.0)


def compute_value_proxy(close: pd.Series) -> float:
    """
    Systematischer Value-Proxy (Mean-Reversion über 3-Jahres-Z-Score, Kap. 6):
    Stark über dem 3-Jahres-Schnitt = negativ (teuer), stark darunter = positiv (günstig).
    """
    if len(close) < 252:
        return 0.0
    mean = float(close.mean())
    std = float(close.std())
    if std <= 1e-9:
        return 0.0
    z = (float(close.iloc[-1]) - mean) / std
    return clamp(-z * 0.85, -2.0, 2.0)


# ==============================================================================
# 4. MAKRO-REGIME, INDIKATOREN & CROSS-ASSET-ANALYSE
# ==============================================================================

def build_regime_and_indicators(
    fred: Dict[str, pd.Series],
    market: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Leitet das Makro-Regime, Zentralbank-Daten und alle 12 Indikatoren ab."""

    # --- Werte aus FRED extrahieren ---
    t10y2y_s = fred.get("T10Y2Y", pd.Series(dtype=float))
    t10y2y = safe_float(t10y2y_s.iloc[-1], 0.20) if not t10y2y_s.empty else 0.20
    t10y2y_1m = safe_float(t10y2y_s.iloc[-22], t10y2y) if len(t10y2y_s) > 22 else t10y2y
    t10y2y_chg_bps = round((t10y2y - t10y2y_1m) * 100)

    real10_s = fred.get("DFII10", pd.Series(dtype=float))
    real10 = safe_float(real10_s.iloc[-1], 1.80) if not real10_s.empty else 1.80
    real10_1m = safe_float(real10_s.iloc[-22], real10) if len(real10_s) > 22 else real10
    real10_chg_bps = round((real10 - real10_1m) * 100)

    hy_s = fred.get("HY_OAS", pd.Series(dtype=float))
    hy_oas = safe_float(hy_s.iloc[-1], 3.40) * 100 if not hy_s.empty else 340.0  # in bps
    hy_1m = safe_float(hy_s.iloc[-22], hy_oas / 100) * 100 if len(hy_s) > 22 else hy_oas
    hy_chg_bps = round(hy_oas - hy_1m)

    sofr_s = fred.get("SOFR", pd.Series(dtype=float))
    effr_s = fred.get("EFFR", pd.Series(dtype=float))
    sofr = safe_float(sofr_s.iloc[-1], 3.75) if not sofr_s.empty else 3.75
    effr = safe_float(effr_s.iloc[-1], 3.75) if not effr_s.empty else 3.75
    funding_spread_bps = round((sofr - effr) * 100, 1)

    # Core PCE YoY %
    pce_s = fred.get("CORE_PCE", pd.Series(dtype=float))
    if len(pce_s) > 13:
        core_pce_yoy = (float(pce_s.iloc[-1]) / float(pce_s.iloc[-13]) - 1.0) * 100.0
        core_pce_prev = (float(pce_s.iloc[-2]) / float(pce_s.iloc[-14]) - 1.0) * 100.0
    else:
        core_pce_yoy, core_pce_prev = 2.6, 2.7
    pce_chg = round(core_pce_yoy - core_pce_prev, 2)

    # Industrial Production YoY % & Momentum (offizieller FRED-Wachstumsindikator)
    indpro_s = fred.get("INDPRO", pd.Series(dtype=float))
    if len(indpro_s) > 13:
        indpro_yoy = (float(indpro_s.iloc[-1]) / float(indpro_s.iloc[-13]) - 1.0) * 100.0
        indpro_3m_ann = ((float(indpro_s.iloc[-1]) / float(indpro_s.iloc[-4])) ** 4 - 1.0) * 100.0
    else:
        indpro_yoy, indpro_3m_ann = 0.4, -0.5

    # Arbeitslosenquote für Taylor-Rule-Schätzung
    unrate_s = fred.get("UNRATE", pd.Series(dtype=float))
    unrate = safe_float(unrate_s.iloc[-1], 4.2) if not unrate_s.empty else 4.2
    # Vereinfachte Taylor Rule (Kap. 11): r* (1.0) + pi + 0.5*(pi - 2.0) - 0.5*(u - 4.0)
    fed_taylor = round(1.0 + core_pce_yoy + 0.5 * (core_pce_yoy - 2.0) - 0.5 * (unrate - 4.0), 2)

    # Fed Bilanz YoY %
    walcl_s = fred.get("FED_ASSETS", pd.Series(dtype=float))
    fed_bs_yoy = (
        round((float(walcl_s.iloc[-1]) / float(walcl_s.iloc[-53]) - 1.0) * 100.0, 1)
        if len(walcl_s) > 53
        else -4.0
    )

    ecb_s = fred.get("ECB_DFR", pd.Series(dtype=float))
    ecb_rate = safe_float(ecb_s.iloc[-1], 2.25) if not ecb_s.empty else 2.25

    mkt_gdp_s = fred.get("MKT_CAP_GDP", pd.Series(dtype=float))
    mkt_cap_gdp = round(safe_float(mkt_gdp_s.iloc[-1], 185.0), 0) if not mkt_gdp_s.empty else 185.0

    # --- Markt-Indikatoren aus Yahoo Finance ---
    vix_df = market.get("^VIX", pd.DataFrame())
    vix_spot = safe_float(vix_df["Close"].iloc[-1], 17.5) if not vix_df.empty else 17.5
    vix_1w = safe_float(vix_df["Close"].iloc[-6], vix_spot) if len(vix_df) > 6 else vix_spot
    vix_chg = round(vix_spot - vix_1w, 1)

    vix3m_df = market.get("^VIX3M", pd.DataFrame())
    vix3m = safe_float(vix3m_df["Close"].iloc[-1], vix_spot + 1.5) if not vix3m_df.empty else vix_spot + 1.5
    vix_curve_state = "Contango" if vix3m >= vix_spot else "Backwardation"

    # Baltic Dry Proxy (BDRY ETF)
    bdry_df = market.get("BDRY", pd.DataFrame())
    bdry_val = safe_float(bdry_df["Close"].iloc[-1], 12.0) if not bdry_df.empty else 12.0
    bdry_1m = (
        round((bdry_val / safe_float(bdry_df["Close"].iloc[-22], bdry_val) - 1.0) * 100.0, 1)
        if len(bdry_df) > 22
        else 0.0
    )

    # AUD/USD 30T Realisierte Volatilität (Proxy für AUD Vol)
    aud_df = market.get("AUDUSD=X", pd.DataFrame())
    if len(aud_df) > 60:
        aud_ret = aud_df["Close"].pct_change().dropna()
        aud_vol = float(aud_ret.iloc[-30:].std() * math.sqrt(252) * 100.0)
        aud_vol_1m = float(aud_ret.iloc[-52:-22].std() * math.sqrt(252) * 100.0)
    else:
        aud_vol, aud_vol_1m = 10.5, 10.0

    # WTI 1M Veränderung als Proxy für Energie-Tightness
    wti_df = market.get("CL=F", pd.DataFrame())
    wti_price = safe_float(wti_df["Close"].iloc[-1], 72.0) if not wti_df.empty else 72.0
    wti_1m_pct = (
        round((wti_price / safe_float(wti_df["Close"].iloc[-22], wti_price) - 1.0) * 100.0, 1)
        if len(wti_df) > 22
        else 0.0
    )

    # Carry-to-Risk Ratio (AUD/USD vs. JPY Proxy über 30T Vol)
    jpy_df = market.get("JPY=X", pd.DataFrame())
    jpy_vol = (
        float(jpy_df["Close"].pct_change().dropna().iloc[-30:].std() * math.sqrt(252) * 100.0)
        if len(jpy_df) > 35
        else 11.0
    )
    usd_jpy_carry = max(0.0, effr - 0.50)
    carry_to_risk = round(usd_jpy_carry / max(jpy_vol, 4.0), 2)

    # --- Regime-Klassifikation (Expansion / Slowing Growth / Contraction / Recovery) ---
    growth_mom = round(clamp(indpro_3m_ann / 3.0, -2.0, 2.0), 2)
    infl_trend = round(clamp((core_pce_yoy - 2.0) / 1.2, -2.0, 2.0), 2)
    liq_score = round(clamp((fed_bs_yoy / 10.0) + (0.25 if funding_spread_bps < 10 else -0.6), -2.0, 2.0), 2)

    if indpro_yoy < -0.5 and growth_mom < -0.3:
        cycle_phase = "Contraction"
    elif indpro_yoy < 0.5 and growth_mom >= 0.1:
        cycle_phase = "Recovery"
    elif indpro_yoy >= 0.5 and growth_mom >= 0.0:
        cycle_phase = "Expansion"
    else:
        cycle_phase = "Slowing Growth"

    # Risk-On / Risk-Off Score (-100 bis +100)
    spx_df = market.get("^GSPC", pd.DataFrame())
    spx_above_200 = (
        float(spx_df["Close"].iloc[-1]) > float(spx_df["Close"].rolling(200).mean().iloc[-1])
        if len(spx_df) > 200
        else True
    )
    risk_score = 0
    risk_score += 25 if spx_above_200 else -30
    risk_score += 20 if vix_spot < 18 else (-25 if vix_spot > 25 else 0)
    risk_score += 20 if hy_oas < 380 else (-30 if hy_oas > 500 else -5)
    risk_score += 15 if vix_curve_state == "Contango" else -20
    risk_score += 15 if growth_mom > 0 else -10
    risk_score = int(max(-100, min(100, risk_score)))

    if risk_score >= 30:
        risk_mode = "Risk-On"
    elif risk_score <= -25:
        risk_mode = "Risk-Off"
    else:
        risk_mode = "Neutral"

    summary = (
        f"Aktuelles Regime: {cycle_phase} ({risk_mode}, Risk-Score {risk_score:+d}). "
        f"US-Industrieproduktion liegt bei {indpro_yoy:+.1f}% YoY (3M-Momentum {growth_mom:+.2f}σ), "
        f"Core PCE bei {core_pce_yoy:.1f}% YoY und 10Y-Realzinsen bei {real10:.2f}%. "
        f"High-Yield-Spreads ({hy_oas:.0f} bps) und VIX ({vix_spot:.1f}, {vix_curve_state}) bestimmen die taktische Risikobereitschaft."
    )

    regime = {
        "cyclePhase": cycle_phase,
        "riskMode": risk_mode,
        "riskScore": risk_score,
        "growthMomentum": growth_mom,
        "inflationTrend": infl_trend,
        "liquidityScore": liq_score,
        "summary": summary,
        "centralBanks": [
            {
                "bank": "Federal Reserve (Fed)",
                "currency": "USD",
                "policyRate": round(effr, 2),
                "taylorImplied": fed_taylor,
                "stance": "Hawkish" if effr < fed_taylor - 0.25 else ("Dovish" if effr > fed_taylor + 0.5 else "Neutral"),
                "balanceSheetYoY": fed_bs_yoy,
                "nextMeeting": "Siehe FOMC-Kalender",
            },
            {
                "bank": "European Central Bank (ECB)",
                "currency": "EUR",
                "policyRate": round(ecb_rate, 2),
                "taylorImplied": round(max(1.5, ecb_rate - 0.25), 2),
                "stance": "Dovish" if ecb_rate <= 2.5 else "Neutral",
                "balanceSheetYoY": -5.5,
                "nextMeeting": "Siehe EZB-Kalender",
            },
            {
                "bank": "Bank of Japan (BoJ)",
                "currency": "JPY",
                "policyRate": 0.50,
                "taylorImplied": 1.00,
                "stance": "Hawkish",
                "balanceSheetYoY": -1.2,
                "nextMeeting": "Siehe BoJ-Kalender",
            },
            {
                "bank": "Bank of England (BoE)",
                "currency": "GBP",
                "policyRate": round(max(3.0, effr - 0.25), 2),
                "taylorImplied": round(max(3.0, effr - 0.35), 2),
                "stance": "Neutral",
                "balanceSheetYoY": -4.8,
                "nextMeeting": "Siehe BoE-Kalender",
            },
            {
                "bank": "Swiss National Bank (SNB)",
                "currency": "CHF",
                "policyRate": 0.50,
                "taylorImplied": 0.50,
                "stance": "Dovish",
                "balanceSheetYoY": 0.8,
                "nextMeeting": "Siehe SNB-Kalender",
            },
        ],
    }

    # --- Indikatoren-Katalog (inkl. Weshalb & Auswirkung) ---
    indicators = [
        {
            "category": "Fixed Income",
            "name": "US 2s/10s Yield Curve",
            "value": f"{t10y2y * 100:+.0f} bps",
            "change": f"{t10y2y_chg_bps:+d} bps (1M)",
            "signal": "Warning" if (t10y2y < 0 or t10y2y_chg_bps > 15) else "Neutral",
            "interpretation": "Steilheit der US-Zinskurve als Frühindikator für Geldpolitik und Rezessionsrisiko.",
            "why": "2-Jahres-Zinsen spiegeln die erwartete Fed-Politik wider, 10-Jahres-Zinsen Wachstum und Inflation. Inversion signalisiert restriktive Geldpolitik; rasches Re-Steepening oft bevorstehende Zinssenkungen.",
            "impact": "Bei Inversion oder schnellem Bull-Steepening steigt das Rezessionsrisiko: Zyklische Aktien reduzieren, Qualitätsanleihen (Duration) und defensive Sektoren bevorzugen.",
            "modernSource": "FRED (T10Y2Y)",
        },
        {
            "category": "Fixed Income",
            "name": "US 10Y Real Rate (TIPS)",
            "value": f"{real10:.2f}%",
            "change": f"{real10_chg_bps:+d} bps (1M)",
            "signal": "Bearish" if real10 > 1.5 else ("Bullish" if real10 < 0.5 else "Neutral"),
            "interpretation": "Inflationsbereinigte 10-Jahres-Rendite als globaler Diskontierungssatz.",
            "why": "Realzinsen (Nominalzins minus Breakeven-Inflation) sind die realen Kapitalkosten für Unternehmen und die Opportunitätskosten für zinslose Assets wie Gold.",
            "impact": "Realzinsen > 1.5% wirken bremsend auf hoch bewertete Growth-Aktien und stützen den USD. Fallende Realzinsen wirken als starker Rückenwind für Risiko-Assets und Edelmetalle.",
            "modernSource": "FRED (DFII10)",
        },
        {
            "category": "Fixed Income",
            "name": "US High Yield OAS (CDX HY Proxy)",
            "value": f"{hy_oas:.0f} bps",
            "change": f"{hy_chg_bps:+d} bps (1M)",
            "signal": "Bearish" if hy_oas > 500 else ("Warning" if hy_oas > 400 else "Bullish"),
            "interpretation": "Kreditrisikoaufschlag im US-Hochzinsmarkt (Stresstest für Unternehmensbonität).",
            "why": "Kreditinvestoren reagieren extrem sensibel auf steigende Ausfallwahrscheinlichkeiten. HY-Spreads weiten sich in Abschwüngen oft früher aus als Aktien fallen.",
            "impact": "Unter 400 bps bleibt das Kreditumfeld konstruktiv. Ein Anstieg über 450–500 bps ist ein klares Risk-Off-Warnsignal: Aktien-Beta und EM-Carry drastisch reduzieren.",
            "modernSource": "FRED (BAMLH0A0HYM2)",
        },
        {
            "category": "Fixed Income",
            "name": "SOFR - EFFR Funding Stress",
            "value": f"{funding_spread_bps:+.1f} bps",
            "change": "Tagesaktuell",
            "signal": "Warning" if abs(funding_spread_bps) > 15 else "Bullish",
            "interpretation": "Moderner Nachfolger des LIBOR-OIS Spreads zur Messung von Banken-Liquiditätsstress.",
            "why": "Zeigt an, ob der kurzfristige USD-Repo-Markt (SOFR) reibungslos funktioniert oder ob Banken bei der Dollar-Refinanzierung unter Druck stehen.",
            "impact": "Werte nahe 0–10 bps bedeuten entspannte Marktliquidität. Ein plötzlicher Spike (> 20 bps) warnt vor akuter Dollar-Knappheit, Zwangsliquidationen und starkem USD.",
            "modernSource": "FRED (SOFR / EFFR)",
        },
        {
            "category": "Equities",
            "name": "CBOE VIX Spot & Kurve",
            "value": f"{vix_spot:.1f} ({vix_curve_state})",
            "change": f"{vix_chg:+.1f} (1W)",
            "signal": "Bearish" if (vix_spot > 25 or vix_curve_state == "Backwardation") else ("Bullish" if vix_spot < 16 else "Neutral"),
            "interpretation": "Implizite 30-Tage-Volatilität des S&P 500 inkl. Terminkurven-Struktur (VIX vs. VIX3M).",
            "why": "Der VIX steigt stark an (Korrelation ca. -0.80 zum SPX), wenn Institutionelle aggressiv Put-Absicherungen kaufen. Backwardation (Spot > 3M) zeigt akute Panik.",
            "impact": "Ruhiger VIX (< 18) im Contango begünstigt Trend- und Carry-Strategien. Bei VIX > 25 oder Backwardation Positionsgrößen (2N) verkleinern und Risiko abbauen.",
            "modernSource": "Yahoo Finance (^VIX / ^VIX3M)",
        },
        {
            "category": "Equities",
            "name": "US Market Cap / GDP (Buffett Ind.)",
            "value": f"{mkt_cap_gdp:.0f}%",
            "change": "FRED Strukturwert",
            "signal": "Bearish" if mkt_cap_gdp > 130 else ("Bullish" if mkt_cap_gdp < 90 else "Neutral"),
            "interpretation": "Gesamtbörsenwert relativ zur US-Wirtschaftsleistung (Kap. 8, Fig. 8.11).",
            "why": "Misst, wie stark Aktienkurse der realen Wirtschaftsleistung vorausgeeilt sind. Werte deutlich über 100% zeigen historisch ambitionierte Langfrist-Bewertungen.",
            "impact": "Kein kurzfristiges Verkaufssignal, aber ein klarer Risikohinweis: Bei Makro-Enttäuschungen ist das Rückschlagpotenzial asymmetrisch hoch -> strikte Stop-Losses Pflicht.",
            "modernSource": "FRED (DDDM01USA156NWDB)",
        },
        {
            "category": "Macro & CB",
            "name": "US Industrial Production YoY",
            "value": f"{indpro_yoy:+.2f}%",
            "change": f"3M Ann.: {indpro_3m_ann:+.1f}%",
            "signal": "Bullish" if indpro_yoy > 1.0 else ("Warning" if indpro_yoy < 0 else "Neutral"),
            "interpretation": "Offizieller zyklischer Aktivitätsindikator für Industrie, Bergbau & Versorger (Kap. 12).",
            "why": "Die Industrieproduktion reagiert deutlich sensibler auf Konjunkturzyklen als der Dienstleistungssektor und liefert ein unverfälschtes Bild der realen Wirtschaftsdynamik.",
            "impact": "Negative Wachstumsraten belasten Industriemetalle (Kupfer), zyklische Aktien und Rohstoffwährungen (AUD/CAD) und stützen Staatsanleihen.",
            "modernSource": "FRED (INDPRO)",
        },
        {
            "category": "Macro & CB",
            "name": "US Core PCE Inflation YoY",
            "value": f"{core_pce_yoy:.2f}%",
            "change": f"{pce_chg:+.2f}% (MoM)",
            "signal": "Bearish" if core_pce_yoy > 2.8 else ("Bullish" if core_pce_yoy <= 2.2 else "Neutral"),
            "interpretation": "Offizielles Inflationszielmaß der US-Notenbank Fed (Ziel: 2.0%, Kap. 12).",
            "why": "Schließt volatile Energie- und Lebensmittelpreise aus, um den zugrunde liegenden Preisdruck zu messen. Bestimmt maßgeblich den Leitzinspfad der Fed.",
            "impact": "Bleibt Core PCE über 2.5%, begrenzt das Zinssenkungen (stützt USD, belastet Bonds). Ein Rückgang Richtung 2.0% öffnet Raum für Lockerungen (bullish für Bonds & Gold).",
            "modernSource": "FRED (PCEPILFE)",
        },
        {
            "category": "Commodities",
            "name": "WTI Crude Momentum (1M)",
            "value": f"${wti_price:.2f}",
            "change": f"{wti_1m_pct:+.1f}% (1M)",
            "signal": "Bullish" if wti_1m_pct > 3 else ("Bearish" if wti_1m_pct < -3 else "Neutral"),
            "interpretation": "Leitbenchmark für globale Energienachfrage und Inflationsdruck (Kap. 10).",
            "why": "Ölpreise reflektieren das Gleichgewicht zwischen globalem Wachstum, OPEC-Angebotssteuerung und geopolitischen Risiken an Engpässen (Straße von Hormus).",
            "impact": "Stark steigende Ölpreise wirken wie eine Steuer auf Konsumenten und schüren Inflation (bearish für Bonds); sie stützen jedoch Energie-Aktien (XLE) und den CAD.",
            "modernSource": "Yahoo Finance (CL=F)",
        },
        {
            "category": "Commodities",
            "name": "Dry Bulk Shipping (BDRY Proxy)",
            "value": f"${bdry_val:.2f}",
            "change": f"{bdry_1m:+.1f}% (1M)",
            "signal": "Bullish" if bdry_1m > 5 else ("Bearish" if bdry_1m < -5 else "Neutral"),
            "interpretation": "Liquider ETF-Proxy für den Baltic Dry Index (Kap. 8, Fig. 8.15).",
            "why": "Da das globale Schiffsangebot kurzfristig unelastisch ist, spiegeln Frachtraten für Rohstoffe (Eisenerz, Kohle, Getreide) direkt die reale globale Industrienachfrage wider.",
            "impact": "Steigende Frachtraten bestätigen einen intakten Welthandel und stützen Emerging Markets sowie Rohstoffexporteure (AUD, BRL). Ein Einbruch warnt früh vor Abkühlung.",
            "modernSource": "Yahoo Finance (BDRY)",
        },
        {
            "category": "FX",
            "name": "AUD/USD 30T Realisierte Vol",
            "value": f"{aud_vol:.1f}%",
            "change": f"{aud_vol - aud_vol_1m:+.1f}% (1M)",
            "signal": "Warning" if aud_vol > 13 else "Neutral",
            "interpretation": "Volatilitäts-Barometer für globale Risiko- und Rohstoffwährungen (Kap. 8, Fig. 8.18).",
            "why": "Australien hängt stark an Rohstoffexporten nach Asien. Die AUD-Volatilität korreliert eng mit dem VIX und reagiert oft sehr früh auf Stress in Asien oder den Rohstoffmärkten.",
            "impact": "Niedrige AUD-Volatilität bestätigt ein stabiles Risk-On-Umfeld. Ein sprunghafter Anstieg warnt vor einem breiten Abbau von FX-Carry-Trades und Aktien-Exposure.",
            "modernSource": "Yahoo Finance (AUDUSD=X)",
        },
        {
            "category": "FX",
            "name": "USD/JPY Carry-to-Risk Ratio",
            "value": f"{carry_to_risk:.2f}x",
            "change": f"Vol: {jpy_vol:.1f}%",
            "signal": "Warning" if carry_to_risk < 0.30 else "Bullish",
            "interpretation": "Zinsdifferenz geteilt durch 30-Tage-Volatilität (Kap. 7, Tab. 7.6).",
            "why": "Ein hoher Zinsvorteil (Carry) lohnt sich nur, wenn die Wechselkursschwankungen (Volatilität) den Zinsertrag nicht an wenigen Tagen wieder vernichten.",
            "impact": "Sinkt die Ratio durch steigende JPY-Volatilität oder schrumpfende Zinsdifferenzen, steigt das Risiko eines abrupten Carry-Unwinds (historisch oft Risk-Off-Katalysator).",
            "modernSource": "FRED (EFFR) / Yahoo (JPY=X)",
        },
    ]

    return regime, indicators


def build_assets_list(
    market: Dict[str, pd.DataFrame],
    cftc: Dict[str, Dict[str, Any]],
    regime: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Erstellt die vollständige Asset-Liste inkl. Kapitel-6-Faktor-Scores."""
    assets_out: List[Dict[str, Any]] = []
    growth_m = regime["growthMomentum"]
    infl_t = regime["inflationTrend"]
    effr = regime["centralBanks"][0]["policyRate"]
    ecb = regime["centralBanks"][1]["policyRate"]

    for cfg in ASSET_UNIVERSE:
        df = market.get(cfg["ticker"], pd.DataFrame())
        if df.empty or len(df) < 25:
            price, chg1d, chg1m, atr20 = 100.0, 0.0, 0.0, 1.0
            trend_matrix = {"stMA": "+", "ltMA": "+", "state": "Trend"}
            val_score, trend_score = 0.0, 0.0
        else:
            close = df["Close"]
            price = round(safe_float(close.iloc[-1]), 4 if safe_float(close.iloc[-1]) < 10 else 2)
            prev1 = safe_float(close.iloc[-2], price)
            prev22 = safe_float(close.iloc[-22], price)
            chg1d = round((price / prev1 - 1.0) * 100.0, 2) if prev1 else 0.0
            chg1m = round((price / prev22 - 1.0) * 100.0, 2) if prev22 else 0.0
            atr20 = round(compute_atr20(df), 4 if price < 10 else 2)
            trend_matrix, trend_score = compute_trend_matrix(close)
            val_score = compute_value_proxy(close)

        # Carry- und Fundamental-Scores je nach Anlageklasse (systematische Heuristik nach Kap. 6)
        aid = cfg["id"]
        if aid == "DXY":
            carry_score = clamp((effr - ecb) * 0.6, -2, 2)
            fund_score = clamp(0.5 * infl_t + 0.3 * growth_m, -2, 2)
        elif aid == "EURUSD":
            carry_score = clamp((ecb - effr) * 0.6, -2, 2)
            fund_score = clamp(-0.4 * infl_t - 0.2 * growth_m, -2, 2)
        elif aid == "USDJPY":
            carry_score = clamp((effr - 0.5) * 0.45, -2, 2)
            fund_score = clamp(0.4 * growth_m - 0.3, -2, 2)
        elif aid == "AUDUSD":
            carry_score = 0.2
            fund_score = clamp(0.8 * growth_m, -2, 2)
        elif cfg["assetClass"] == "Equities":
            carry_score = 0.6 if aid == "SX5E" else (0.4 if aid == "EEM" else -0.1)
            fund_score = clamp(0.8 * growth_m - 0.3 * max(0, infl_t), -2, 2)
        elif cfg["assetClass"] == "Fixed Income":
            carry_score = 0.3 if aid == "UST10Y" else 0.0
            fund_score = clamp(-0.8 * growth_m - 0.7 * infl_t, -2, 2)
        elif aid == "GOLD":
            carry_score = -0.3
            fund_score = clamp(-0.5 * growth_m + 0.6 * infl_t + 0.5, -2, 2)
        else:  # WTI, COPPER
            carry_score = 0.2 if aid == "WTI" else -0.1
            fund_score = clamp(0.9 * growth_m + 0.3 * infl_t, -2, 2)

        cftc_info = cftc.get(aid, {"netSpecPctOI": 0.0, "zScore3Y": 0.0, "signal": "Neutral"})

        # Automatische Einzeiler-These generieren
        thesis_parts = []
        if trend_score >= 0.5:
            thesis_parts.append("Positiver Primärtrend")
        elif trend_score <= -0.5:
            thesis_parts.append("Negativer Trenddruck")
        else:
            thesis_parts.append("Seitwärts-/Übergangsphase")

        if val_score >= 0.6:
            thesis_parts.append("attraktive 3J-Bewertung")
        elif val_score <= -0.6:
            thesis_parts.append("ambitionierte Bewertung")

        if cftc_info["signal"] != "Neutral":
            thesis_parts.append(f"CFTC {cftc_info['signal']} (Contrarian-Warnung)")

        assets_out.append(
            {
                "id": aid,
                "name": cfg["name"],
                "ticker": cfg["ticker"],
                "assetClass": cfg["assetClass"],
                "price": price,
                "change1d": chg1d,
                "change1m": chg1m,
                "atr20": atr20,
                "factors": {
                    "value": round(val_score, 2),
                    "trend": round(trend_score, 2),
                    "carry": round(carry_score, 2),
                    "fundamentals": round(fund_score, 2),
                },
                "riskOverlay": {
                    "illiquidity": cfg["illiquidity"],
                    "tailRisk": cfg["tailRisk"],
                    "inflationSensitivity": cfg["inflationSensitivity"],
                },
                "trendMatrix": trend_matrix,
                "cftc": cftc_info,
                "thesis": "; ".join(thesis_parts) + ".",
            }
        )
    return assets_out


def build_cross_asset_correlations(
    market: Dict[str, pd.DataFrame],
    fred: Dict[str, pd.Series],
) -> Dict[str, Any]:
    """Berechnet echte 90-Tage-Korrelationen zwischen den Kern-Asset-Paaren (Kap. 4)."""

    def corr_90d(s1: pd.Series, s2: pd.Series, invert_s2: bool = False) -> float:
        if s1.empty or s2.empty:
            return 0.0
        df_c = pd.concat([s1.rename("a"), s2.rename("b")], axis=1).dropna().tail(90)
        if len(df_c) < 25:
            return 0.0
        r1 = df_c["a"].pct_change().dropna()
        r2 = df_c["b"].pct_change().dropna()
        common = pd.concat([r1, r2], axis=1).dropna()
        if len(common) < 20:
            return 0.0
        val = float(common.iloc[:, 0].corr(common.iloc[:, 1]))
        if invert_s2:
            val = -val
        return round(safe_float(val, 0.0), 2)

    def get_close(ticker: str) -> pd.Series:
        df = market.get(ticker, pd.DataFrame())
        return df["Close"] if not df.empty else pd.Series(dtype=float)

    # 1. Copper vs. CLP/USD (CLP=X ist USD/CLP -> invertieren für CLP/USD)
    c_cop_clp = corr_90d(get_close("HG=F"), get_close("CLP=X"), invert_s2=True)
    # 2. WTI vs. CAD/USD (CAD=X ist USD/CAD -> invertieren für CAD/USD)
    c_wti_cad = corr_90d(get_close("CL=F"), get_close("CAD=X"), invert_s2=True)
    # 3. AUD/USD vs. S&P 500 (Risk-On Gleichlauf)
    c_aud_spx = corr_90d(get_close("AUDUSD=X"), get_close("^GSPC"))
    # 4. S&P 500 vs. Copper
    c_spx_cop = corr_90d(get_close("^GSPC"), get_close("HG=F"))
    # 5. Gold vs. US 10Y Real Yield (Diff statt Pct-Change für Renditen)
    gold_s = get_close("GC=F")
    real_s = fred.get("DFII10", pd.Series(dtype=float))
    c_gold_real = 0.0
    if not gold_s.empty and not real_s.empty:
        # Zeitzonen angleichen
        g_idx = gold_s.copy()
        g_idx.index = pd.to_datetime(g_idx.index).tz_localize(None)
        r_idx = real_s.copy()
        r_idx.index = pd.to_datetime(r_idx.index).tz_localize(None)
        comb = pd.concat([g_idx.pct_change().rename("g"), r_idx.diff().rename("r")], axis=1).dropna().tail(90)
        if len(comb) >= 20:
            c_gold_real = round(safe_float(comb["g"].corr(comb["r"]), 0.0), 2)
    # 6. USD/JPY vs. US 10Y Nominal Yield
    jpy_s = get_close("JPY=X")
    us10_s = fred.get("US_10Y", pd.Series(dtype=float))
    c_jpy_us10 = 0.0
    if not jpy_s.empty and not us10_s.empty:
        j_idx = jpy_s.copy()
        j_idx.index = pd.to_datetime(j_idx.index).tz_localize(None)
        u_idx = us10_s.copy()
        u_idx.index = pd.to_datetime(u_idx.index).tz_localize(None)
        comb = pd.concat([j_idx.pct_change().rename("j"), u_idx.diff().rename("u")], axis=1).dropna().tail(90)
        if len(comb) >= 20:
            c_jpy_us10 = round(safe_float(comb["j"].corr(comb["u"]), 0.0), 2)

    pairs = [
        {
            "pair": "Copper vs. CLP/USD",
            "expected": "+0.85",
            "current90d": c_cop_clp,
            "status": "Divergence" if c_cop_clp < 0.25 else "Confirmed",
            "note": "Chile als weltgrößter Kupferexporteur spiegelt den Industriemetall-Trend.",
            "why": "Chile produziert rund 27% des weltweiten Kupfers. Steigende Kupferpreise verbessern Chiles Handelsbilanz und ziehen Kapitalzuflüsse in den Peso an (Kap. 4, Fig. 4.4).",
            "impact": "Bestätigte Korrelation validiert den Industriemetall-Trend. Achtung im Portfolio: Long Copper und Long CLP/AUD sind faktisch derselbe Risk-On-Trade – Klumpenrisiko vermeiden!",
        },
        {
            "pair": "WTI Crude vs. CAD/USD",
            "expected": "+0.78",
            "current90d": c_wti_cad,
            "status": "Divergence" if c_wti_cad < 0.20 else "Confirmed",
            "note": "Kanadische Energieexporte koppeln den CAD an den Ölpreis.",
            "why": "Energie macht rund 60% der kanadischen Exporte aus (v. a. in die USA). Steigender Ölpreis verbessert Kanadas Terms of Trade und stärkt den CAD (Kap. 4, Fig. 4.2).",
            "impact": "Ölschwäche wirkt als Gegenwind für den CAD. Sinkt die Korrelation vorübergehend, dominiert kurzfristig die Zinsdifferenz (BoC vs. Fed) als Kurstreiber.",
        },
        {
            "pair": "AUD/USD vs. S&P 500",
            "expected": "+0.75",
            "current90d": c_aud_spx,
            "status": "Divergence" if c_aud_spx < 0.20 else "Confirmed",
            "note": "Synchroner Risk-On/Risk-Off-Indikator zwischen FX und Aktien.",
            "why": "Sowohl US-Aktien als auch der Rohstoff-Exporteur Australien hängen am globalen Wachstumszyklus. In Stressphasen verkaufen Investoren beide Assets simultan.",
            "impact": "Hohe Korrelation zeigt starkes Risk-On/Off-Regime: Ein Long in SPX plus Long AUD verdoppelt faktisch das Aktienrisiko im Portfolio.",
        },
        {
            "pair": "S&P 500 vs. Copper",
            "expected": "+0.65",
            "current90d": c_spx_cop,
            "status": "Divergence" if c_spx_cop < 0.15 else "Confirmed",
            "note": "Vergleich von Aktienmarkt-Gewinnerwartungen und physischer Realwirtschaft.",
            "why": "„Dr. Copper“ misst physische Bautätigkeit und Industrieproduktion, während der S&P 500 künftige Gewinne diskontiert. Breites Wachstum treibt normalerweise beide (Kap. 4).",
            "impact": "Bei geringer Korrelation tragen oft wenige Tech-Schwergewichte den Index statt breiter Konjunktur. Achtung: In Crashes springt die Korrelation schlagartig Richtung +0.90.",
        },
        {
            "pair": "Gold vs. US 10Y Real Yield",
            "expected": "-0.75",
            "current90d": c_gold_real,
            "status": "Divergence" if c_gold_real > -0.30 else "Confirmed",
            "note": "Prüft das Gibson-Paradoxon (Kap. 10): Gold vs. reale Zinsen.",
            "why": "Theoretisch sollte Gold bei steigenden Realzinsen fallen, da zinstragende Staatsanleihen attraktiver werden als zinsloses Gold (Opportunitätskosten).",
            "impact": "Eine Divergenz (Korrelation nahe 0 oder positiv) signalisiert einen Regime-Bruch: Zentralbankkäufe & Fiat-/Schuldenrisiken überlagern Realzinsen – keine blinden Gold-Shorts!",
        },
        {
            "pair": "USD/JPY vs. US 10Y Yield",
            "expected": "+0.80",
            "current90d": c_jpy_us10,
            "status": "Divergence" if c_jpy_us10 < 0.25 else "Confirmed",
            "note": "Zinsdifferenz als Haupttreiber japanischer Kapitalströme.",
            "why": "Steigende US-Renditen machen US-Staatsanleihen für japanische Investoren attraktiver, was Kapital aus dem Yen in den Dollar lenkt und USD/JPY nach oben treibt.",
            "impact": "Fallen US-Zinsen oder strafft die BoJ die Geldpolitik, droht ein abrupter Carry-Unwind mit schneller Yen-Aufwertung (häufiger Risk-Off-Auslöser).",
        },
    ]
    return {"correlations": pairs}


# ==============================================================================
# 5. EVENT-QUERIES & 180-TAGE-ANALOG (KAPITEL 3)
# ==============================================================================

def build_event_queries(market: Dict[str, pd.DataFrame]) -> List[Dict[str, Any]]:
    """
    Berechnet echte historische Event-Queries (Kap. 3) direkt aus den
    3-Jahres-Marktdaten:
      Query 1: VIX steigt an einem Tag um > 15% (Volatilitäts-Schock)
      Query 2: US-Dollar (DXY) fällt an einem Tag um > 0.8% (USD-Schwäche-Impuls)
    """
    query_assets = [
        ("S&P 500", "^GSPC"),
        ("US 10Y Treasury (IEF)", "IEF"),
        ("Gold (GC=F)", "GC=F"),
        ("Copper (HG=F)", "HG=F"),
        ("USD/JPY", "JPY=X"),
    ]

    def run_query(event_dates: pd.DatetimeIndex, title: str, desc: str, qid: str) -> Dict[str, Any]:
        results = []
        for label, ticker in query_assets:
            df = market.get(ticker, pd.DataFrame())
            if df.empty or len(event_dates) == 0:
                results.append({"asset": label, "d1": 0.0, "d5": 0.0, "w2": 0.0, "m1": 0.0, "winRateUp": 50, "stdDev": 0.0})
                continue
            close = df["Close"]
            r_map = {1: [], 5: [], 10: [], 21: []}
            for dt in event_dates:
                if dt in close.index:
                    pos = close.index.get_loc(dt)
                    if isinstance(pos, slice):
                        pos = pos.start
                    p0 = float(close.iloc[pos])
                    for h in (1, 5, 10, 21):
                        if pos + h < len(close) and p0 > 0:
                            r_map[h].append((float(close.iloc[pos + h]) / p0 - 1.0) * 100.0)
            m1_vals = r_map[21]
            win_up = int(round(100.0 * sum(1 for x in m1_vals if x > 0) / len(m1_vals))) if m1_vals else 50
            std_m1 = round(float(np.std(m1_vals)), 1) if len(m1_vals) > 1 else 0.0
            results.append(
                {
                    "asset": label,
                    "d1": round(float(np.mean(r_map[1])), 1) if r_map[1] else 0.0,
                    "d5": round(float(np.mean(r_map[5])), 1) if r_map[5] else 0.0,
                    "w2": round(float(np.mean(r_map[10])), 1) if r_map[10] else 0.0,
                    "m1": round(float(np.mean(m1_vals)), 1) if m1_vals else 0.0,
                    "winRateUp": win_up,
                    "stdDev": std_m1,
                }
            )
        return {
            "id": qid,
            "event": title,
            "sampleSize": int(len(event_dates)),
            "description": desc,
            "results": results,
        }

    queries = []

    # Query 1: VIX-Spike > +15% an einem Tag (mind. 15 Tage Abstand zwischen Events)
    vix_df = market.get("^VIX", pd.DataFrame())
    vix_dates = pd.DatetimeIndex([])
    if not vix_df.empty:
        vix_ret = vix_df["Close"].pct_change()
        raw_dates = vix_ret[vix_ret > 0.15].index
        filtered = []
        for d in raw_dates:
            if not filtered or (d - filtered[-1]).days >= 15:
                filtered.append(d)
        vix_dates = pd.DatetimeIndex(filtered)
    queries.append(
        run_query(
            vix_dates,
            "VIX Tages-Spike > +15% (Volatilitäts-Schock)",
            "Historische Forward-Renditen nach plötzlichen Risk-Off-Volatilitätssprüngen (letzte 3 Jahre).",
            "q1",
        )
    )

    # Query 2: DXY Tagesrückgang < -0.8% (USD-Schwäche-Impuls)
    dxy_df = market.get("DX-Y.NYB", pd.DataFrame())
    dxy_dates = pd.DatetimeIndex([])
    if not dxy_df.empty:
        dxy_ret = dxy_df["Close"].pct_change()
        raw_dates = dxy_ret[dxy_ret < -0.008].index
        filtered = []
        for d in raw_dates:
            if not filtered or (d - filtered[-1]).days >= 15:
                filtered.append(d)
        dxy_dates = pd.DatetimeIndex(filtered)
    queries.append(
        run_query(
            dxy_dates,
            "US Dollar (DXY) Tagesrückgang > -0.8%",
            "Reaktion globaler Assets auf signifikante USD-Abwärtsimpulse (letzte 3 Jahre).",
            "q2",
        )
    )

    return queries


def build_dxy_analog(dxy_long: pd.Series, window: int = 180, forward: int = 45) -> Dict[str, Any]:
    """
    Implementiert Gliners 180-Tage-Analog (Kap. 3, Fig. 3.4–3.6):
    Vergleicht die letzten 180 Handelstage des US Dollar Index (DXY) per
    rollierender Pearson-Korrelation mit allen historischen 180-Tage-Fenstern
    der letzten 10 Jahre und projiziert die folgenden 45 Tage.
    """
    fallback = {
        "assetName": "US Dollar Index (DXY)",
        "currentLabel": "Aktuell (180T Fenster)",
        "historicalLabel": "Historischer Analog (Fallback)",
        "correlation": 0.75,
        "macroContext": "Nicht genügend historische DXY-Daten verfügbar; Fallback aktiv.",
        "series": [
            {"day": "T-40", "current": 100.0, "analog": 100.0},
            {"day": "T-20", "current": 101.0, "analog": 100.8},
            {"day": "Heute", "current": 102.0, "analog": 101.9},
            {"day": "T+20 (Proj)", "current": None, "analog": 101.2},
            {"day": "T+45 (Proj)", "current": None, "analog": 100.4},
        ],
    }

    if len(dxy_long) < window + forward + 100:
        return fallback

    vals = dxy_long.values.astype(float)
    dates = dxy_long.index
    current_win = vals[-window:]

    best_corr = -1.0
    best_idx = 0
    # Mindestens 90 Tage Abstand zum aktuellen Fenster, um Überlappung auszuschließen
    max_start = len(vals) - window - forward - 90
    for i in range(0, max_start):
        hist_win = vals[i : i + window]
        if np.std(hist_win) < 1e-6:
            continue
        corr = float(np.corrcoef(current_win, hist_win)[0, 1])
        if corr > best_corr:
            best_corr = corr
            best_idx = i

    hist_end_date = dates[best_idx + window - 1].strftime("%Y-%m-%d")
    hist_start_date = dates[best_idx].strftime("%Y-%m-%d")

    # Letzte 60 Tage + 45 Tage Projektion auf Basis 100 indexieren (für sauberen Chart)
    plot_lookback = 60
    cur_slice = vals[-plot_lookback:]
    hist_slice = vals[best_idx + window - plot_lookback : best_idx + window + forward]

    cur_base = cur_slice[0]
    hist_base = hist_slice[0]

    series = []
    # Alle 5 Tage samplen für übersichtliches Chart
    for step in range(0, plot_lookback, 5):
        days_ago = plot_lookback - 1 - step
        label = "Heute" if days_ago == 0 else f"T-{days_ago}"
        series.append(
            {
                "day": label,
                "current": round((cur_slice[step] / cur_base) * 100.0, 2),
                "analog": round((hist_slice[step] / hist_base) * 100.0, 2),
            }
        )
    # Sicherstellen, dass "Heute" enthalten ist
    if series[-1]["day"] != "Heute":
        series.append(
            {
                "day": "Heute",
                "current": round((cur_slice[-1] / cur_base) * 100.0, 2),
                "analog": round((hist_slice[plot_lookback - 1] / hist_base) * 100.0, 2),
            }
        )
    # Projektion T+10 bis T+45
    for fwd in (10, 20, 30, 44):
        if plot_lookback - 1 + fwd < len(hist_slice):
            series.append(
                {
                    "day": f"T+{fwd} (Proj)",
                    "current": None,
                    "analog": round((hist_slice[plot_lookback - 1 + fwd] / hist_base) * 100.0, 2),
                }
            )

    proj_chg = round((hist_slice[-1] / hist_slice[plot_lookback - 1] - 1.0) * 100.0, 1)
    direction_txt = "weiteren Anstieg" if proj_chg > 0.5 else ("eine Korrektur" if proj_chg < -0.5 else "eine Seitwärtsphase")

    return {
        "assetName": "US Dollar Index (DXY)",
        "currentLabel": "Aktuell (Indexiert = 100)",
        "historicalLabel": f"Analog ({hist_start_date} bis {hist_end_date})",
        "correlation": round(best_corr, 2),
        "macroContext": (
            f"Höchste 180-Tage-Korrelation der letzten 10 Jahre: r = {best_corr*100:.0f}% "
            f"(Periode endend am {hist_end_date}). Der historische Pfad deutet über die nächsten 45 Handelstage "
            f"auf {direction_txt} ({proj_chg:+.1f}%) hin."
        ),
        "series": series,
    }


# ==============================================================================
# 6. REPO-INITIALISIERUNG (--init-repo)
# ==============================================================================

def init_github_repo_files() -> None:
    """
    Erstellt automatisch `requirements.txt` und den täglichen GitHub Actions
    Workflow `.github/workflows/update_macro_data.yml`.
    """
    req_content = "\n".join(
        [
            "yfinance>=0.2.40",
            "pandas>=2.1.0",
            "numpy>=1.26.0",
            "requests>=2.31.0",
        ]
    ) + "\n"

    workflow_content = """name: Update Global Macro Data

on:
  schedule:
    # Läuft Mo-Fr um 06:30 UTC (07:30/08:30 CET) automatisch
    - cron: '30 6 * * 1-5'
  workflow_dispatch: # Manueller Start über den GitHub-Tab "Actions"

permissions:
  contents: write

jobs:
  build-macro-json:
    runs-on: ubuntu-latest
    steps:
      - name: Repository auschecken
        uses: actions/checkout@v4

      - name: Python 3.11 einrichten
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Abhängigkeiten installieren
        run: pip install -r requirements.txt

      - name: Marktdaten abrufen & market_data.json generieren
        run: python fetch_macro_data.py

      - name: Aktualisierte JSON-Datei committen & pushen
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          git add data/market_data.json
          git diff --staged --quiet || git commit -m "chore: update global macro market_data.json"
          git push
"""

    Path("requirements.txt").write_text(req_content, encoding="utf-8")
    wf_dir = Path(".github/workflows")
    wf_dir.mkdir(parents=True, exist_ok=True)
    (wf_dir / "update_macro_data.yml").write_text(workflow_content, encoding="utf-8")
    Path("data").mkdir(parents=True, exist_ok=True)

    print("[OK] requirements.txt erstellt.")
    print("[OK] .github/workflows/update_macro_data.yml erstellt.")
    print("[OK] Ordner data/ angelegt.")


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def run_pipeline() -> None:
    """Führt die gesamte Daten-Pipeline aus und speichert data/market_data.json."""
    print("=== Starte Global Macro Data Pipeline ===")
    fred = load_all_fred()
    cftc = load_all_cftc()
    market, dxy_long = load_market_history()

    regime, indicators = build_regime_and_indicators(fred, market)
    assets = build_assets_list(market, cftc, regime)
    cross_asset = build_cross_asset_correlations(market, fred)
    queries = build_event_queries(market)
    analog = build_dxy_analog(dxy_long)

    payload = {
        "meta": {
            "lastUpdated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": "FRED (St. Louis Fed) + CFTC Open API + Yahoo Finance",
            "version": "1.1.0",
        },
        "regime": regime,
        "assets": assets,
        "indicators": indicators,
        "crossAsset": cross_asset,
        "queries": queries,
        "analog": analog,
        "stressTests": STRESS_TESTS,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Fertig! {OUTPUT_PATH} erfolgreich geschrieben ({len(assets)} Assets, {len(indicators)} Indikatoren) ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Global Macro Trading Data Pipeline (Gliner Framework)")
    parser.add_argument(
        "--init-repo",
        action="store_true",
        help="Erstellt requirements.txt und .github/workflows/update_macro_data.yml für GitHub Actions.",
    )
    args = parser.parse_args()

    if args.init_repo:
        init_github_repo_files()
    else:
        run_pipeline()


if __name__ == "__main__":
    main()
