"""
utils/yfinance_api.py
=====================
Fetches live financial data from Yahoo Finance using the yfinance library.

STUDENT EXPLANATION:
    yfinance is a free Python library that wraps Yahoo Finance's API.
    It gives us access to:
    - Income statements (revenue, net income, EBIT, etc.)
    - Balance sheets (assets, liabilities, equity)
    - Key statistics (P/E ratio, market cap, etc.)
    - Historical prices
    - Peer/sector information

HOW TO USE:
    import yfinance as yf
    ticker = yf.Ticker("AAPL")
    info   = ticker.info          # dict of company metadata
    income = ticker.income_stmt   # DataFrame of annual income statement
    balance= ticker.balance_sheet # DataFrame of annual balance sheet

FUNCTIONS:
    get_ticker_info(symbol)         → dict of company info + computed ratios
    get_sector_peers(symbol, n)     → list of peer ticker symbols
    get_peer_financials(symbols)    → DataFrame with one row per peer
    get_price_history(symbol, period) → DataFrame of daily price history
"""

import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st


# ── Industry peer maps (hardcoded fallback when yfinance has no data) ──
SECTOR_PEERS = {
    "Technology": ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "AMD", "INTC", "CRM", "ORCL", "IBM"],
    "Healthcare": ["JNJ", "PFE", "UNH", "ABT", "MRK", "TMO", "DHR", "AMGN", "GILD", "CVS"],
    "Finance":    ["JPM", "BAC", "WFC", "GS", "MS", "BLK", "C", "AXP", "USB", "PNC"],
    "Consumer":   ["AMZN", "WMT", "HD", "TGT", "COST", "LOW", "MCD", "SBUX", "NKE", "DIS"],
    "Energy":     ["XOM", "CVX", "COP", "SLB", "EOG", "PXD", "MPC", "VLO", "OXY", "KMI"],
    "Industrial": ["CAT", "DE", "HON", "MMM", "GE", "UPS", "FDX", "RTX", "LMT", "NOC"],
    "Utilities":  ["NEE", "DUK", "SO", "D", "AEP", "EXC", "XEL", "PEG", "ES", "ETR"],
    "Real Estate":["AMT", "PLD", "CCI", "EQIX", "PSA", "DLR", "O", "SPG", "WELL", "ARE"],
}

ALL_SECTORS = list(SECTOR_PEERS.keys())


@st.cache_data(ttl=3600)  # Cache for 1 hour to avoid re-fetching
def get_ticker_info(symbol: str) -> dict | None:
    """
    Fetch key financial info and compute ratios for a single ticker.

    STUDENT NOTE:
        @st.cache_data tells Streamlit to cache the result.
        ttl=3600 means the cache expires after 1 hour (3600 seconds).
        This avoids hammering Yahoo Finance on every page reload.

    Returns a dict with keys like:
        name, sector, market_cap, pe_ratio, current_ratio, net_margin, etc.
    Returns None if the ticker is invalid or data unavailable.
    """
    try:
        tk = yf.Ticker(symbol)
        info = tk.info

        if not info or info.get("regularMarketPrice") is None:
            return None

        # ── Pull balance sheet & income stmt ──────────────────────
        bs = tk.balance_sheet      # columns = dates, index = line items
        inc = tk.income_stmt

        def _get(df, *keys):
            """Safely get the most recent value for any of the given row labels."""
            if df is None or df.empty:
                return np.nan
            for key in keys:
                for idx in df.index:
                    if key.lower() in str(idx).lower():
                        vals = df.loc[idx].dropna()
                        if len(vals):
                            return float(vals.iloc[0])
            return np.nan

        current_assets  = _get(bs, "Current Assets", "Total Current Assets")
        current_liab    = _get(bs, "Current Liabilities", "Total Current Liabilities")
        total_assets    = _get(bs, "Total Assets")
        total_equity    = _get(bs, "Total Stockholder Equity", "Stockholders Equity", "Common Stock Equity")
        total_debt      = _get(bs, "Total Debt", "Long Term Debt")
        revenue         = _get(inc, "Total Revenue", "Net Revenue")
        net_income      = _get(inc, "Net Income")
        gross_profit    = _get(inc, "Gross Profit")
        ebit            = _get(inc, "EBIT", "Operating Income")
        total_liab      = _get(bs, "Total Liabilities Net Minority Interest", "Total Liabilities")

        def sdiv(a, b):
            if b and not np.isnan(b) and b != 0 and not np.isnan(a):
                return round(a / b, 4)
            return np.nan

        return {
            "symbol":           symbol.upper(),
            "name":             info.get("longName", symbol),
            "sector":           info.get("sector", "Unknown"),
            "industry":         info.get("industry", "Unknown"),
            "market_cap":       info.get("marketCap", np.nan),
            "pe_ratio":         info.get("trailingPE", np.nan),
            "price":            info.get("regularMarketPrice", np.nan),
            # ── Computed ratios ────────────────────────────────────
            "current_ratio":    sdiv(current_assets, current_liab),
            "net_margin":       sdiv(net_income, revenue),
            "gross_margin":     sdiv(gross_profit, revenue),
            "roa":              sdiv(net_income, total_assets),
            "roe":              sdiv(net_income, total_equity),
            "debt_to_equity":   sdiv(total_debt, total_equity),
            "debt_to_assets":   sdiv(total_liab, total_assets),
            "asset_turnover":   sdiv(revenue, total_assets),
            # ── Raw financials ─────────────────────────────────────
            "revenue":          revenue,
            "net_income":       net_income,
            "total_assets":     total_assets,
            "total_equity":     total_equity,
        }

    except Exception as e:
        return None


@st.cache_data(ttl=3600)
def get_peer_financials(symbols: list[str]) -> pd.DataFrame:
    """
    Fetch financial data for a list of ticker symbols.
    Returns a DataFrame with one row per company.

    STUDENT NOTE:
        We loop over the symbols and call get_ticker_info for each.
        We skip any that return None (bad ticker or no data).
    """
    rows = []
    for sym in symbols:
        info = get_ticker_info(sym)
        if info:
            rows.append(info)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).set_index("symbol")


@st.cache_data(ttl=3600)
def get_price_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch historical daily price data.
    period: "1mo", "3mo", "6mo", "1y", "2y", "5y"
    """
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        return hist[["Open", "High", "Low", "Close", "Volume"]]
    except Exception:
        return pd.DataFrame()


def sector_peer_list(sector: str, n: int = 8) -> list[str]:
    """Return a list of n peer tickers for the given sector."""
    peers = SECTOR_PEERS.get(sector, SECTOR_PEERS["Technology"])
    return peers[:n]
