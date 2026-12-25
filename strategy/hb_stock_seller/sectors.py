"""Broad economic NSE F&O sector classification for HB Stock Seller concentration limits."""
from __future__ import annotations

import logging
from typing import Callable, Dict, Optional, Tuple

from strategy.hb_stock_seller.models import UniverseSnapshot

logger = logging.getLogger("strategy.hb_stock_seller.sectors")

# Fast-path deterministic mapping grouping Banks + NBFCs + Brokers + Insurers into FINANCIALS.
KNOWN_FNO_SECTORS: Dict[str, str] = {
    # FINANCIALS (Banks, NBFCs, Brokers, Asset Managers, Insurance)
    "360ONE": "FINANCIALS",
    "ABCAPITAL": "FINANCIALS",
    "ANGELONE": "FINANCIALS",
    "AUBANK": "FINANCIALS",
    "AXISBANK": "FINANCIALS",
    "BAJAJFINSV": "FINANCIALS",
    "BAJFINANCE": "FINANCIALS",
    "BANDHANBNK": "FINANCIALS",
    "BANKBARODA": "FINANCIALS",
    "BANKINDIA": "FINANCIALS",
    "BSE": "FINANCIALS",
    "CANBK": "FINANCIALS",
    "CHOLAFIN": "FINANCIALS",
    "FEDERALBNK": "FINANCIALS",
    "HDFCAMC": "FINANCIALS",
    "HDFCBANK": "FINANCIALS",
    "HDFCLIFE": "FINANCIALS",
    "ICICIBANK": "FINANCIALS",
    "ICICIGI": "FINANCIALS",
    "ICICIPRULI": "FINANCIALS",
    "IDFCFIRSTB": "FINANCIALS",
    "INDUSINDBK": "FINANCIALS",
    "JIOFIN": "FINANCIALS",
    "KOTAKBANK": "FINANCIALS",
    "LICHSGFIN": "FINANCIALS",
    "LTF": "FINANCIALS",
    "M&MFIN": "FINANCIALS",
    "MANAPPURAM": "FINANCIALS",
    "MCX": "FINANCIALS",
    "MOTILALOFS": "FINANCIALS",
    "MUTHOOTFIN": "FINANCIALS",
    "NAM-INDIA": "FINANCIALS",
    "PFC": "FINANCIALS",
    "PNB": "FINANCIALS",
    "POLICYBZR": "FINANCIALS",
    "RBLBANK": "FINANCIALS",
    "RECLTD": "FINANCIALS",
    "SBICARD": "FINANCIALS",
    "SBILIFE": "FINANCIALS",
    "SBIN": "FINANCIALS",
    "SHRIRAMFIN": "FINANCIALS",
    "UNIONBANK": "FINANCIALS",
    # AUTO
    "ASHOKLEY": "AUTO",
    "BAJAJ-AUTO": "AUTO",
    "BALKRISIND": "AUTO",
    "BHARATFORG": "AUTO",
    "BOSCHLTD": "AUTO",
    "EICHERMOT": "AUTO",
    "ESCORTS": "AUTO",
    "EXIDEIND": "AUTO",
    "HEROMOTOCO": "AUTO",
    "M&M": "AUTO",
    "MARUTI": "AUTO",
    "MOTHERSON": "AUTO",
    "MRF": "AUTO",
    "SONACOMS": "AUTO",
    "TATAMOTORS": "AUTO",
    "TIINDIA": "AUTO",
    "TMPV": "AUTO",
    "TVSMOTOR": "AUTO",
    "UNOMINDA": "AUTO",
    # IT
    "COFORGE": "IT",
    "CYIENT": "IT",
    "HCLTECH": "IT",
    "INFY": "IT",
    "KPITTECH": "IT",
    "LTIM": "IT",
    "LTTS": "IT",
    "MPHASIS": "IT",
    "OFSS": "IT",
    "PERSISTENT": "IT",
    "TATAELXSI": "IT",
    "TCS": "IT",
    "TECHM": "IT",
    "WIPRO": "IT",
    # PHARMA_HEALTH
    "ABBOTINDIA": "PHARMA_HEALTH",
    "ALKEM": "PHARMA_HEALTH",
    "APOLLOHOSP": "PHARMA_HEALTH",
    "AUROPHARMA": "PHARMA_HEALTH",
    "BIOCON": "PHARMA_HEALTH",
    "CIPLA": "PHARMA_HEALTH",
    "DIVISLAB": "PHARMA_HEALTH",
    "DRREDDY": "PHARMA_HEALTH",
    "FORTIS": "PHARMA_HEALTH",
    "GLENMARK": "PHARMA_HEALTH",
    "GRANULES": "PHARMA_HEALTH",
    "LAURUSLABS": "PHARMA_HEALTH",
    "LUPIN": "PHARMA_HEALTH",
    "MAXHEALTH": "PHARMA_HEALTH",
    "SUNPHARMA": "PHARMA_HEALTH",
    "TORNTPHARM": "PHARMA_HEALTH",
    "ZYDUSLIFE": "PHARMA_HEALTH",
    # METALS_MINING
    "COALINDIA": "METALS_MINING",
    "HINDALCO": "METALS_MINING",
    "HINDCOPPER": "METALS_MINING",
    "JINDALSTEL": "METALS_MINING",
    "JSWSTEEL": "METALS_MINING",
    "NATIONALUM": "METALS_MINING",
    "NMDC": "METALS_MINING",
    "SAIL": "METALS_MINING",
    "TATASTEEL": "METALS_MINING",
    "VEDL": "METALS_MINING",
    # ENERGY_POWER
    "ADANIGREEN": "ENERGY_POWER",
    "ADANIPOWER": "ENERGY_POWER",
    "BPCL": "ENERGY_POWER",
    "GAIL": "ENERGY_POWER",
    "HINDPETRO": "ENERGY_POWER",
    "IGL": "ENERGY_POWER",
    "IOC": "ENERGY_POWER",
    "JSWENERGY": "ENERGY_POWER",
    "MGL": "ENERGY_POWER",
    "NHPC": "ENERGY_POWER",
    "NTPC": "ENERGY_POWER",
    "ONGC": "ENERGY_POWER",
    "PETRONET": "ENERGY_POWER",
    "POWERGRID": "ENERGY_POWER",
    "RELIANCE": "ENERGY_POWER",
    "TATAPOWER": "ENERGY_POWER",
    "TORNTPOWER": "ENERGY_POWER",
    # INFRA_CAPGOODS (Capital Goods, Defence, Cement, Logistics, Ports, Renewables Mfg)
    "ABB": "INFRA_CAPGOODS",
    "ADANIENSOL": "INFRA_CAPGOODS",
    "ADANIENT": "INFRA_CAPGOODS",
    "ADANIPORTS": "INFRA_CAPGOODS",
    "AMBUJACEM": "INFRA_CAPGOODS",
    "APLAPOLLO": "INFRA_CAPGOODS",
    "ASTRAL": "INFRA_CAPGOODS",
    "BDL": "INFRA_CAPGOODS",
    "BEL": "INFRA_CAPGOODS",
    "BHEL": "INFRA_CAPGOODS",
    "CGPOWER": "INFRA_CAPGOODS",
    "COCHINSHIP": "INFRA_CAPGOODS",
    "CONCOR": "INFRA_CAPGOODS",
    "CUMMINSIND": "INFRA_CAPGOODS",
    "DALBHARAT": "INFRA_CAPGOODS",
    "DIXON": "INFRA_CAPGOODS",
    "GMRAIRPORT": "INFRA_CAPGOODS",
    "GRASIM": "INFRA_CAPGOODS",
    "HAL": "INFRA_CAPGOODS",
    "HAVELLS": "INFRA_CAPGOODS",
    "INDIGO": "INFRA_CAPGOODS",
    "INOXWIND": "INFRA_CAPGOODS",
    "IRCTC": "INFRA_CAPGOODS",
    "KAYNES": "INFRA_CAPGOODS",
    "LT": "INFRA_CAPGOODS",
    "MAZDOCK": "INFRA_CAPGOODS",
    "POLYCAB": "INFRA_CAPGOODS",
    "RVNL": "INFRA_CAPGOODS",
    "SHREECEM": "INFRA_CAPGOODS",
    "SIEMENS": "INFRA_CAPGOODS",
    "SUZLON": "INFRA_CAPGOODS",
    "ULTRACEMCO": "INFRA_CAPGOODS",
    # REALTY
    "DLF": "REALTY",
    "GODREJPROP": "REALTY",
    "LODHA": "REALTY",
    "OBEROIRLTY": "REALTY",
    "PHOENIXLTD": "REALTY",
    "PRESTIGE": "REALTY",
    # FMCG_CONSUMER
    "ASIANPAINT": "FMCG_CONSUMER",
    "BRITANNIA": "FMCG_CONSUMER",
    "COLPAL": "FMCG_CONSUMER",
    "DABUR": "FMCG_CONSUMER",
    "DMART": "FMCG_CONSUMER",
    "ETERNAL": "FMCG_CONSUMER",
    "GODFRYPHLP": "FMCG_CONSUMER",
    "GODREJCP": "FMCG_CONSUMER",
    "HINDUNILVR": "FMCG_CONSUMER",
    "INDHOTEL": "FMCG_CONSUMER",
    "ITC": "FMCG_CONSUMER",
    "MARICO": "FMCG_CONSUMER",
    "NESTLEIND": "FMCG_CONSUMER",
    "TITAN": "FMCG_CONSUMER",
    "TRENT": "FMCG_CONSUMER",
    "UNITDSPR": "FMCG_CONSUMER",
    "VBL": "FMCG_CONSUMER",
    # TELECOM_MEDIA
    "BHARTIARTL": "TELECOM_MEDIA",
    "INDUSTOWER": "TELECOM_MEDIA",
    "NAUKRI": "TELECOM_MEDIA",
    "TATACOMM": "TELECOM_MEDIA",
}


def map_yahoo_meta_to_broad_sector(yf_sector: str, yf_industry: str) -> str:
    """Map Yahoo Finance sector/industry metadata into a broad NSE risk bucket."""
    sec = (yf_sector or "").lower()
    ind = (yf_industry or "").lower()

    if sec == "financial services" or any(
        k in ind for k in ("bank", "credit", "financial", "insurance", "capital markets", "asset management", "broker")
    ):
        return "FINANCIALS"
    if any(k in ind for k in ("auto", "tire", "motorcycle", "recreational vehicles")):
        return "AUTO"
    if sec == "technology" or any(k in ind for k in ("software", "information technology", "it services", "computer")):
        return "IT"
    if sec == "healthcare" or any(k in ind for k in ("drug", "pharma", "biotech", "healthcare", "medical", "hospital")):
        return "PHARMA_HEALTH"
    if sec == "real estate" or "real estate" in ind or "reit" in ind:
        return "REALTY"
    if any(k in ind for k in ("steel", "aluminum", "copper", "metal", "mining", "coal", "zinc")):
        return "METALS_MINING"
    if sec in ("energy", "utilities") or any(k in ind for k in ("oil", "gas", "power", "utilities", "solar", "petrol")):
        return "ENERGY_POWER"
    if sec == "consumer defensive" or any(
        k in ind for k in ("food", "beverage", "tobacco", "household", "retail", "apparel", "hotel", "restaurant", "internet retail")
    ):
        return "FMCG_CONSUMER"
    if sec == "communication services" or any(k in ind for k in ("telecom", "media", "broadcasting")):
        return "TELECOM_MEDIA"
    if sec in ("industrials", "basic materials", "consumer cyclical"):
        return "INFRA_CAPGOODS"
    return "OTHER"


def _default_yf_sector_fetch(symbol: str) -> Tuple[str, str]:
    try:
        import yfinance as yf

        info = yf.Ticker(f"{symbol}.NS").info or {}
        return str(info.get("sector") or ""), str(info.get("industry") or "")
    except Exception as exc:  # noqa: BLE001 - optional network fallback
        logger.debug("Yahoo sector lookup failed for %s: %s", symbol, exc)
        return "", ""


def resolve_stock_sector(
    symbol: str,
    yf_fetcher: Optional[Callable[[str], Tuple[str, str]]] = None,
) -> str:
    """Resolve broad risk sector via known map first, falling back cleanly to Yahoo metadata."""
    sym = symbol.split(":")[-1].strip().upper()
    known = KNOWN_FNO_SECTORS.get(sym)
    if known:
        return known
    fetcher = yf_fetcher or _default_yf_sector_fetch
    yf_sec, yf_ind = fetcher(sym)
    if not yf_sec and not yf_ind:
        return "OTHER"
    return map_yahoo_meta_to_broad_sector(yf_sec, yf_ind)


def backfill_universe_sectors(
    snapshot: UniverseSnapshot,
    yf_fetcher: Optional[Callable[[str], Tuple[str, str]]] = None,
) -> bool:
    """Populate missing ``sector`` fields in-place on a cached UniverseSnapshot."""
    changed = False
    for stock in snapshot.stocks:
        if not stock.sector:
            stock.sector = resolve_stock_sector(stock.symbol, yf_fetcher=yf_fetcher)
            changed = True
    return changed
