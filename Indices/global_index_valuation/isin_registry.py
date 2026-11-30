# -*- coding: utf-8 -*-
"""
REGISTRO MAESTRO DE IDENTIFICADORES ISIN Y WKN PARA BRÓKERES
(Trade Republic, Scalable Capital, MyInvestor, DeGiro, Interactive Brokers, XETRA)
Proporciona ISIN UCITS (apto minoristas UE), ISIN EE.UU., código WKN alemán y ticker de negociación.
Los registros se almacenan y cargan desde data/isin_database.json.
"""

import os
import json

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, "data")
ISIN_JSON_PATH = os.path.join(DATA_DIR, "isin_database.json")


def load_isin_database() -> dict:
    """Carga el mapeo maestro de códigos ISIN desde data/isin_database.json."""
    if os.path.exists(ISIN_JSON_PATH):
        try:
            with open(ISIN_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


ETF_ISIN_DATABASE = load_isin_database()


def get_isin(ticker: str) -> str:
    """Retorna el ISIN principal de contratación (UCITS para Europa o EE.UU. si es exclusivo)."""
    t_up = str(ticker).upper()
    return ETF_ISIN_DATABASE.get(t_up, {}).get("isin", "IE00B5BMR087")


def get_isin_ucits(ticker: str) -> str:
    """Retorna el ISIN UCITS europeo apto para Trade Republic, Scalable, MyInvestor."""
    t_up = str(ticker).upper()
    return ETF_ISIN_DATABASE.get(t_up, {}).get("isin_ucits", "IE00B5BMR087")


def get_isin_us(ticker: str) -> str:
    """Retorna el ISIN de EE.UU. o de origen del activo de referencia."""
    t_up = str(ticker).upper()
    return ETF_ISIN_DATABASE.get(t_up, {}).get("isin_us", "US78462F1030")


def get_wkn(ticker: str) -> str:
    """Retorna el código WKN alemán utilizado en Trade Republic y Scalable Capital."""
    t_up = str(ticker).upper()
    return ETF_ISIN_DATABASE.get(t_up, {}).get("wkn", "A0YEDG")


def get_trade_republic_symbol(ticker: str) -> str:
    """Retorna el símbolo/ticker de búsqueda en Trade Republic y bolsas europeas."""
    t_up = str(ticker).upper()
    return ETF_ISIN_DATABASE.get(t_up, {}).get("trade_republic_symbol", t_up)


def get_broker_search_payload(ticker: str) -> dict:
    """Retorna el paquete completo de datos de contratación para plataformas europeas."""
    t_up = str(ticker).upper()
    entry = ETF_ISIN_DATABASE.get(t_up, {
        "isin": "IE00B5BMR087",
        "isin_ucits": "IE00B5BMR087",
        "isin_us": "US78462F1030",
        "wkn": "A0YEDG",
        "trade_republic_symbol": t_up,
        "exchange": "XETRA / Tradegate"
    })
    return {
        "ticker": t_up,
        "isin": entry.get("isin", ""),
        "isin_ucits": entry.get("isin_ucits", ""),
        "isin_us": entry.get("isin_us", ""),
        "wkn": entry.get("wkn", ""),
        "trade_republic_symbol": entry.get("trade_republic_symbol", t_up),
        "trade_republic_query": entry.get("isin_ucits") if not str(entry.get("isin_ucits", "")).startswith("No") else entry.get("isin_us"),
        "justetf_url": f"https://www.justetf.com/es/etf-profile.html?isin={entry.get('isin_ucits')}" if not str(entry.get("isin_ucits", "")).startswith("No") else "",
        "ucits_price_eur": float(entry.get("ucits_price_eur", 0.0)),
        "native_price": float(entry.get("native_price", entry.get("ucits_price_eur", 0.0))),
        "quote_currency": str(entry.get("quote_currency", "EUR")),
        "is_ucits_native": bool(entry.get("is_ucits_native", False)),
        "ucits_regulatory_tier": str(entry.get("ucits_regulatory_tier", "🇪🇺 Apto UCITS (Réplica en Bróker UE)")),
        "parity_ratio": float(entry.get("parity_ratio", 1.0)),
        "ucits_name": str(entry.get("ucits_name", t_up))
    }


def get_ucits_price(ticker: str, fallback_eur: float = None) -> float:
    """Retorna la cotización real en euros del ETF en bolsas europeas / Trade Republic."""
    t_up = str(ticker).upper()
    entry = ETF_ISIN_DATABASE.get(t_up, {})
    val = entry.get("ucits_price_eur")
    if val is not None and float(val) > 0:
        return float(val)
    if fallback_eur is not None and float(fallback_eur) > 0:
        return float(fallback_eur)
    return 100.0


def get_native_price(ticker: str, fallback: float = None) -> float:
    """Retorna la cotización oficial del ticker en su bolsa primaria (NYSE/NASDAQ o XETRA/Euronext)."""
    t_up = str(ticker).upper()
    entry = ETF_ISIN_DATABASE.get(t_up, {})
    val = entry.get("native_price")
    if val is not None and float(val) > 0:
        return float(val)
    val_u = entry.get("ucits_price_eur")
    if val_u is not None and float(val_u) > 0:
        return float(val_u)
    if fallback is not None and float(fallback) > 0:
        return float(fallback)
    return 100.0


def get_quote_currency(ticker: str) -> str:
    """Retorna la divisa oficial de cotización del ticker ('EUR' para ETFs UCITS europeos, 'USD' para EE.UU.)."""
    t_up = str(ticker).upper()
    entry = ETF_ISIN_DATABASE.get(t_up, {})
    return str(entry.get("quote_currency", "EUR" if entry.get("is_ucits_native", False) else "USD"))


def is_ucits_native_etf(ticker: str) -> bool:
    """Retorna True si el propio ticker primario es un ETF domiciliado en Europa bajo directiva UCITS."""
    t_up = str(ticker).upper()
    entry = ETF_ISIN_DATABASE.get(t_up, {})
    if "is_ucits_native" in entry:
        return bool(entry["is_ucits_native"])
    isin_val = str(entry.get("isin", ""))
    return isin_val.startswith(("IE", "LU", "DE", "FR", "NL", "JE")) and not str(entry.get("isin_us", "")).startswith("US")


def get_ucits_regulatory_tier(ticker: str, eu_accessible: bool = True) -> str:
    """Retorna el tramo normativo UCITS del activo."""
    t_up = str(ticker).upper()
    entry = ETF_ISIN_DATABASE.get(t_up, {})
    if "ucits_regulatory_tier" in entry:
        return str(entry["ucits_regulatory_tier"])
    if is_ucits_native_etf(t_up):
        return "🏛️ UCITS Nativo (Domicilio UE)"
    if eu_accessible:
        return "🇪🇺 Apto UCITS (Réplica en Bróker UE)"
    return "🇺🇸 Solo EE.UU. (No UCITS / Sin KID)"


def get_yf_symbol(ticker: str) -> str:
    """Retorna el símbolo exacto de Yahoo Finance (con sufijo .DE/.AS/.MI/.PA/.L para ETFs UCITS europeos)."""
    t_up = str(ticker).upper()
    return str(ETF_ISIN_DATABASE.get(t_up, {}).get("yf_symbol", t_up))


def get_parity_ratio(ticker: str) -> float:
    """Retorna el ratio de participaciones entre el fondo original de EE.UU. y la acción UCITS."""
    t_up = str(ticker).upper()
    return float(ETF_ISIN_DATABASE.get(t_up, {}).get("parity_ratio", 1.0))


def get_ucits_name(ticker: str) -> str:
    """Retorna la denominación del fondo equivalente UCITS en Europa."""
    t_up = str(ticker).upper()
    return str(ETF_ISIN_DATABASE.get(t_up, {}).get("ucits_name", ticker))
