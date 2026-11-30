# -*- coding: utf-8 -*-

"""

ETL PIPELINE: Extracción Concurrente y Resiliente

Descarga multihilo con ThreadPoolExecutor, cálculo avanzado de momentum y riesgo,

barómetro macroeconómico en vivo (^TNX, ^IRX, ^VIX, HYG/LQD, EURUSD=X),

persistencia dual en Parquet y SQLite y arranque instantáneo garantizado.

"""



import os

import json

import time

import sqlite3

import datetime

import concurrent.futures

import pandas as pd

import numpy as np

import yfinance as yf



# Importar universo institucional

try:

    from universe import ETF_UNIVERSE, get_category_median_pe, get_category_median_pb

except ImportError:

    from global_index_valuation.universe import ETF_UNIVERSE, get_category_median_pe, get_category_median_pb



BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")

PARQUET_PATH = os.path.join(DATA_DIR, "indices_master.parquet")

SQLITE_PATH = os.path.join(DATA_DIR, "indices_data.db")

MACRO_LIVE_PATH = os.path.join(DATA_DIR, "macro_live.json")





def ensure_directories():

    """Garantiza la existencia del directorio data."""

    os.makedirs(DATA_DIR, exist_ok=True)





def load_macro_telemetry() -> dict:

    """Carga los datos de telemetría macro en vivo desde JSON o valores calibrados institucionales."""

    if os.path.exists(MACRO_LIVE_PATH):

        try:

            with open(MACRO_LIVE_PATH, "r", encoding="utf-8") as f:

                data = json.load(f)

                if isinstance(data, dict) and "rf_rate" in data:

                    return data

        except Exception:

            pass

    return {

        "us10y_yield_pct": 4.15,

        "us3m_yield_pct": 4.35,

        "yield_curve_slope_bps": -20.0,

        "rf_rate": 0.0415,

        "us10y_change_bps": 2.4,

        "vix": 15.6,

        "vix_regime": "Baja Volatilidad / Estable",

        "credit_spread_diff_pct": 0.85,

        "credit_appetite": "Apetito por Riesgo Sólido",

        "macro_cycle_regime": "Desaceleración / Tipos Restrictivos",

        "eur_usd": 1.085,

        "last_updated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

        "status": "DEFAULT"

    }





def fetch_macro_telemetry(timeout_sec: int = 5) -> dict:

    """

    Descarga telemetría macroeconómica global en vivo con yfinance:

    - ^TNX: Bono 10Y US Treasury (fija la tasa libre de riesgo rf_rate)

    - ^IRX: US 3-Month Treasury Bill (fija la pendiente de la curva 10Y - 3M)

    - ^VIX: Índice de volatilidad CBOE (régimen de mercado)

    - HYG / LQD: Ratio de retorno a 3M (apetito por riesgo de crédito)

    - EURUSD=X: Tipo de cambio Euro / Dólar estadounidense

    - Diagnóstico automático del Ciclo Macro.

    Guarda el resultado en data/macro_live.json.

    """

    ensure_directories()

    macro_data = load_macro_telemetry()

    updated = False

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")



    # 1. ^TNX (10Y US Treasury)

    try:

        tnx = yf.Ticker("^TNX")

        h_tnx = tnx.history(period="5d")

        if h_tnx is not None and not h_tnx.empty:

            last_tnx = float(h_tnx["Close"].iloc[-1])

            prev_tnx = float(h_tnx["Close"].iloc[-2]) if len(h_tnx) >= 2 else last_tnx

            if 1.5 <= last_tnx <= 9.0:

                y_pct = last_tnx

            elif 15.0 <= last_tnx <= 90.0:

                y_pct = last_tnx / 10.0

            elif 0.015 <= last_tnx <= 0.090:

                y_pct = last_tnx * 100.0

            else:

                y_pct = 4.15

            

            rf_val = round(float(np.clip(y_pct / 100.0, 0.025, 0.065)), 4)

            chg_bps = round((last_tnx - prev_tnx) * 100.0 if y_pct == last_tnx else (last_tnx - prev_tnx) * 10.0, 1)

            macro_data["us10y_yield_pct"] = round(y_pct, 2)

            macro_data["rf_rate"] = rf_val

            macro_data["us10y_change_bps"] = chg_bps

            updated = True

    except Exception:

        pass



    # 2. ^IRX (3M US Treasury Bill) y Pendiente de la Curva (10Y - 3M)

    try:

        irx = yf.Ticker("^IRX")

        h_irx = irx.history(period="5d")

        if h_irx is not None and not h_irx.empty:

            last_irx = float(h_irx["Close"].iloc[-1])

            if 0.5 <= last_irx <= 9.0:

                irx_pct = last_irx

            elif 5.0 <= last_irx <= 90.0:

                irx_pct = last_irx / 10.0

            else:

                irx_pct = 4.35

            macro_data["us3m_yield_pct"] = round(irx_pct, 2)

            slope_bps = round((macro_data.get("us10y_yield_pct", 4.15) - irx_pct) * 100.0, 1)

            macro_data["yield_curve_slope_bps"] = slope_bps

            updated = True

    except Exception:

        pass



    # 3. ^VIX (CBOE Volatility Index)

    try:

        vix_t = yf.Ticker("^VIX")

        h_vix = vix_t.history(period="5d")

        if h_vix is not None and not h_vix.empty:

            vix_val = float(h_vix["Close"].iloc[-1])

            if 8.0 <= vix_val <= 90.0:

                macro_data["vix"] = round(vix_val, 2)

                if vix_val < 15.0:

                    macro_data["vix_regime"] = "Baja Volatilidad / Estable"

                elif vix_val <= 22.0:

                    macro_data["vix_regime"] = "Normal / Moderado"

                elif vix_val <= 30.0:

                    macro_data["vix_regime"] = "Elevado / Nerviosismo"

                else:

                    macro_data["vix_regime"] = "Pánico / Alta Turbulencia"

                updated = True

    except Exception:

        pass



    # 4. Ratio de Crédito HYG vs LQD (3 Meses)

    try:

        hyg = yf.Ticker("HYG")

        lqd = yf.Ticker("LQD")

        h_hyg = hyg.history(period="3mo")

        h_lqd = lqd.history(period="3mo")

        if h_hyg is not None and not h_hyg.empty and h_lqd is not None and not h_lqd.empty:

            r_hyg = (float(h_hyg["Close"].iloc[-1]) / float(h_hyg["Close"].iloc[0])) - 1.0

            r_lqd = (float(h_lqd["Close"].iloc[-1]) / float(h_lqd["Close"].iloc[0])) - 1.0

            spread_diff = round((r_hyg - r_lqd) * 100.0, 2)

            macro_data["credit_spread_diff_pct"] = spread_diff

            macro_data["credit_appetite"] = "Apetito por Riesgo Sólido" if spread_diff >= 0 else "Cautela en Crédito"

            updated = True

    except Exception:

        pass



    # 5. EURUSD=X (Euro / US Dollar)

    try:

        fx = yf.Ticker("EURUSD=X")

        h_fx = fx.history(period="5d")

        if h_fx is not None and not h_fx.empty:

            fx_val = float(h_fx["Close"].iloc[-1])

            if 0.80 <= fx_val <= 1.40:

                macro_data["eur_usd"] = round(fx_val, 4)

                updated = True

    except Exception:

        pass



    # 6. Diagnóstico del Ciclo Macroeconómico

    slope = float(macro_data.get("yield_curve_slope_bps", -20.0))

    vix_now = float(macro_data.get("vix", 15.6))

    cred = float(macro_data.get("credit_spread_diff_pct", 0.85))



    if vix_now > 23.0 or cred < -2.5:

        cycle = "Aversión al Riesgo / Estrés"

        implication = "Sobreponderar Refugio (Utilities, Oro, Cash, Mínima Varianza) e infraponderar beta alto."

    elif slope < -10.0 and vix_now >= 16.0:

        cycle = "Desaceleración / Tipos Restrictivos"

        implication = "Sobreponderar Calidad con Flujo de Caja Libre, Defensivos y Corto Plazo."

    elif slope >= 20.0 and vix_now < 18.0:

        cycle = "Expansión Saludable"

        implication = "Sobreponderar Renta Variable Cíclica, Tech y Calidad. Infraponderar Bonos Soberanos."

    else:

        cycle = "Recuperación / Liquidez"

        implication = "Sobreponderar Crecimiento, Small Caps y Mercados Emergentes con catalizadores de liquidez."



    macro_data["macro_cycle_regime"] = cycle

    macro_data["allocation_implication"] = implication

    macro_data["last_updated"] = now_str

    macro_data["status"] = "LIVE" if updated else "CACHED"



    try:

        with open(MACRO_LIVE_PATH, "w", encoding="utf-8") as f:

            json.dump(macro_data, f, indent=2)

    except Exception:

        pass



    return macro_data







def parse_dividend_yield(raw_val, fallback=0.018) -> float:

    """Normaliza dividend yield a decimal (ej. 0.025 para 2.5%)."""

    if raw_val is None or pd.isna(raw_val):

        return float(fallback)

    try:

        val = float(raw_val)

        if val < 0:

            return float(fallback)

        if val > 0.35:

            val = val / 100.0

        return round(val, 6)

    except Exception:

        return float(fallback)





DEFAULT_GENERIC_HOLDINGS = [

    {"symbol": "MSFT", "name": "Microsoft Corporation", "weight_pct": 7.5},

    {"symbol": "AAPL", "name": "Apple Inc.", "weight_pct": 7.0},

    {"symbol": "NVDA", "name": "NVIDIA Corporation", "weight_pct": 6.8},

    {"symbol": "AMZN", "name": "Amazon.com Inc.", "weight_pct": 5.2},

    {"symbol": "GOOGL", "name": "Alphabet Inc.", "weight_pct": 4.1},

    {"symbol": "META", "name": "Meta Platforms Inc.", "weight_pct": 3.4},

    {"symbol": "BRK.B", "name": "Berkshire Hathaway Inc.", "weight_pct": 2.8},

    {"symbol": "LLY", "name": "Eli Lilly and Company", "weight_pct": 2.4},

    {"symbol": "JPM", "name": "JPMorgan Chase & Co.", "weight_pct": 2.2},

    {"symbol": "V", "name": "Visa Inc.", "weight_pct": 1.9}

]



DEFAULT_GENERIC_SECTORS = {

    "technology": 28.0,

    "financial_services": 14.5,

    "healthcare": 12.0,

    "consumer_cyclical": 10.5,

    "communication_services": 9.0,

    "industrials": 8.5,

    "consumer_defensive": 6.0,

    "energy": 4.0,

    "utilities": 2.5,

    "realestate": 2.5,

    "basic_materials": 2.5

}





def parse_sector_weightings(raw_sectors, fallback_dict) -> dict:

    """Normaliza ponderaciones sectoriales a porcentajes 0-100%."""

    effective_fallback = fallback_dict if (fallback_dict and isinstance(fallback_dict, dict) and len(fallback_dict) > 0) else DEFAULT_GENERIC_SECTORS

    if not raw_sectors or not isinstance(raw_sectors, dict):

        return effective_fallback

    

    cleaned = {}

    total = 0.0

    for k, v in raw_sectors.items():

        try:

            val = float(v)

            if val <= 1.0 and val > 0:

                val = val * 100.0

            cleaned[str(k).lower()] = round(val, 2)

            total += val

        except Exception:

            continue

            

    if total < 10.0 or len(cleaned) < 2:

        return effective_fallback

    return cleaned





def parse_top_holdings(raw_holdings, fallback_list) -> list:

    """Normaliza lista de principales empresas componentes."""

    effective_fallback = fallback_list if (fallback_list and isinstance(fallback_list, list) and len(fallback_list) >= 3) else DEFAULT_GENERIC_HOLDINGS

    if raw_holdings is None:

        return effective_fallback

    

    holdings = []

    try:

        if isinstance(raw_holdings, pd.DataFrame) and not raw_holdings.empty:

            for idx, row in raw_holdings.iterrows():

                symbol = str(idx) if idx is not None else str(row.get("Symbol", "N/A"))

                name = str(row.get("Name", symbol))

                pct = row.get("Holding Percent", row.get("HoldingPercent", 0.0))

                try:

                    pct_float = float(pct)

                    if pct_float <= 1.0 and pct_float > 0:

                        pct_float = pct_float * 100.0

                except Exception:

                    pct_float = 0.0

                holdings.append({

                    "symbol": symbol,

                    "name": name,

                    "weight_pct": round(pct_float, 2)

                })

        elif isinstance(raw_holdings, list) and len(raw_holdings) > 0:

            for item in raw_holdings:

                if isinstance(item, dict):

                    holdings.append({

                        "symbol": str(item.get("symbol", "N/A")),

                        "name": str(item.get("name", "N/A")),

                        "weight_pct": round(float(item.get("weight_pct", 0.0)), 2)

                    })

    except Exception:

        pass

        

    if len(holdings) < 3:

        return effective_fallback

    return holdings[:10]





SECTOR_SLOAN_BENCHMARK = {

    "technology": -0.045, "information technology": -0.045,

    "healthcare": -0.040, "health care": -0.040,

    "consumer_defensive": -0.035, "consumer staples": -0.035,

    "communication_services": -0.020, "communication": -0.020,

    "consumer_cyclical": -0.005, "consumer discretionary": -0.005,

    "financial_services": 0.015, "financials": 0.015,

    "industrials": 0.025,

    "basic_materials": 0.030, "materials": 0.030,

    "energy": 0.035,

    "realestate": 0.055, "real estate": 0.055,

    "utilities": 0.060

}



SECTOR_PRICING_POWER_BENCHMARK = {

    "energy": 85.0,

    "healthcare": 82.0, "health care": 82.0,

    "consumer_defensive": 80.0, "consumer staples": 80.0,

    "technology": 78.0, "information technology": 78.0,

    "basic_materials": 72.0, "materials": 72.0,

    "communication_services": 65.0, "communication": 65.0,

    "industrials": 58.0,

    "financial_services": 55.0, "financials": 55.0,

    "consumer_cyclical": 48.0, "consumer discretionary": 48.0,

    "realestate": 45.0, "real estate": 45.0,

    "utilities": 40.0

}



CURRENCY_DRAG_MAP = {

    "TRY": 12.0,

    "BRL": 3.5,

    "ZAR": 3.5,

    "JPY": 1.8,

    "INR": 1.5,

    "CNY": 0.5,

    "HKD": 0.5,

    "USD": 0.0,

    "EUR": 0.0,

    "CHF": 0.0,

    "GBP": 0.0

}





def get_nominal_holdings_count(symbol: str, category: str) -> int:

    """Estima el número de empresas nominales de un índice o ETF."""

    custom = {

        "SPY": 503, "IVV": 503, "VOO": 503, "QQQ": 101, "DIA": 30,

        "IWM": 1970, "VTWO": 1970, "SMH": 26, "SOXX": 30,

        "VTI": 3600, "ACWI": 2800, "VT": 9800, "VEA": 3900, "VWO": 1400

    }

    if symbol in custom:

        return custom[symbol]

    if "US Broad" in category: return 500

    if "US Sectors" in category: return 45

    if "Tech" in category: return 40

    if "Europe" in category: return 120

    if "Emerging" in category: return 250

    if "Asia" in category: return 200

    if "Utilities" in category: return 40

    return 100





def calculate_concentration_metrics(holdings_data, category: str, symbol: str) -> tuple[float, float, str]:

    """

    Calcula el Número Efectivo de Acciones (N_eff = 1 / sum(w_i^2)), el HHI

    y genera advertencia si N_eff < 15 en índices con más de 50 empresas nominales.

    """

    if isinstance(holdings_data, str):

        try:

            holdings_data = json.loads(holdings_data)

        except Exception:

            holdings_data = []



    nom = get_nominal_holdings_count(symbol, category)

    if not holdings_data:

        return float(nom), round(10000.0 / max(nom, 1), 1), ""



    top_w = [float(h.get("weight_pct", 0.0)) / 100.0 for h in holdings_data]

    sum_top = min(sum(top_w), 1.0)

    k = len(top_w)

    if nom > k:

        rem_w = (1.0 - sum_top) / (nom - k)

        sum_sq = sum(w**2 for w in top_w) + (nom - k) * (rem_w**2)

    else:

        sum_sq = sum(w**2 for w in top_w) if sum_top > 0 else (1.0 / max(nom, 1))



    neff = round(1.0 / max(sum_sq, 1e-5), 1)

    hhi = round(10000.0 / max(neff, 1.0), 1)

    warning = "Concentración Extrema en Megacaps" if (nom > 50 and neff < 15.0) else ""

    return neff, hhi, warning





def calculate_sloan_accrual_metrics(sec_data) -> tuple[float, str]:

    """

    Calcula el ratio de devengos (Sloan Accrual Ratio) y asigna el grado de calidad de beneficio.

    """

    if isinstance(sec_data, str):

        try:

            sec_data = json.loads(sec_data)

        except Exception:

            sec_data = {}

    tot = sum(sec_data.values()) if sec_data else 0.0

    if tot <= 0:

        return 0.0, "Neutro"



    ratio = sum(

        sec_data.get(k, 0.0) * SECTOR_SLOAN_BENCHMARK.get(

            k.lower().replace(" ", "_"),

            SECTOR_SLOAN_BENCHMARK.get(k.lower(), 0.0)

        )

        for k in sec_data

    ) / tot

    ratio = round(ratio, 4)

    if ratio < -0.015:

        grade = "Alta Calidad de Beneficio"

    elif ratio <= 0.040:

        grade = "Neutro"

    else:

        grade = "Alerta: Beneficio Impulsado por Devengos"

    return ratio, grade





def calculate_pricing_power_score(sec_data, implied_roe: float = 0.12) -> float:

    """

    Calcula la puntuación de resiliencia inflacionaria (Pricing Power Score, 0-100).

    """

    if isinstance(sec_data, str):

        try:

            sec_data = json.loads(sec_data)

        except Exception:

            sec_data = {}

    tot = sum(sec_data.values()) if sec_data else 0.0

    if tot <= 0:

        base_pp = 65.0

    else:

        base_pp = sum(

            sec_data.get(k, 0.0) * SECTOR_PRICING_POWER_BENCHMARK.get(

                k.lower().replace(" ", "_"),

                SECTOR_PRICING_POWER_BENCHMARK.get(k.lower(), 65.0)

            )

            for k in sec_data

        ) / tot



    score = np.clip(base_pp + (implied_roe - 0.12) * 40.0, 15.0, 95.0)

    return round(float(score), 1)





def calculate_currency_drag(currency_exposure: str) -> float:

    """Calcula la penalización por depreciación estructural de la divisa frente a EUR/USD."""

    curr = str(currency_exposure).upper().strip()

    return float(CURRENCY_DRAG_MAP.get(curr, 0.0))





def determine_portfolio_role(symbol: str, category: str, growth_tier: str, cyclicality: str, dividend_yield: float, forward_pe: float, implied_roe: float) -> str:

    """Asigna la etiqueta funcional de misión en cartera (Portfolio_Role)."""

    sym = str(symbol).upper()

    if sym in ["GLD", "SLV", "DBA", "XLE", "XOP", "USO", "UNG", "PICK", "COPX", "GDX"] or "Commodities" in category or "Energy" in category:

        return "Cobertura Macro / Materias Primas (Macro Hedge)"

    elif dividend_yield >= 0.033 or category == "Utilities & Real Assets" or sym in ["NOBL", "SDY", "VYM", "SCHD", "VIG", "IDV", "HDV", "XLU", "XLP", "DVY"]:

        return "Escudo Defensivo / Rentas (Income Fortress)"

    elif growth_tier in ["High", "Hyper"] or (category in ["Tech & Thematic", "US Broad & Style"] and forward_pe >= 20.0 and implied_roe >= 0.15):

        return "Crecimiento Secular (Core Compounder)"

    else:

        return "Puntual / Cíclico de Giro (Regreso a la Media)"





def calculate_rsi(closes: pd.Series, period: int = 14) -> float:

    """Calcula el Relative Strength Index (RSI-14)."""

    if len(closes) < period + 1:

        return 55.0

    delta = closes.diff().dropna()

    gains = delta.clip(lower=0)

    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(window=period, min_periods=period).mean().iloc[-1]

    avg_loss = losses.rolling(window=period, min_periods=period).mean().iloc[-1]

    if pd.isna(avg_gain) or pd.isna(avg_loss) or avg_loss == 0:

        return 65.0 if (avg_gain or 0) > 0 else 50.0

    rs = avg_gain / avg_loss

    rsi = 100.0 - (100.0 / (1.0 + rs))

    return round(float(np.clip(rsi, 5.0, 95.0)), 1)





def calculate_choppiness(high: pd.Series = None, low: pd.Series = None, closes: pd.Series = None, period: int = 14) -> float:

    """Calcula el Choppiness Index (escala 0-100; < 38.2 tendencia fuerte, > 61.8 lateral/rango)."""

    if closes is None or len(closes) < period + 1:

        return 48.0

    if high is None:

        high = closes * 1.004

    if low is None:

        low = closes * 0.996

    prev_c = closes.shift(1)

    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)

    atr_sum = tr.rolling(window=period, min_periods=period).sum().iloc[-1]

    hh = high.rolling(window=period, min_periods=period).max().iloc[-1]

    ll = low.rolling(window=period, min_periods=period).min().iloc[-1]

    diff = hh - ll

    if pd.isna(atr_sum) or pd.isna(diff) or diff <= 1e-6:

        return 50.0

    ratio = max(atr_sum / diff, 1e-3)

    chop = 100.0 * np.log10(ratio) / np.log10(period)

    return round(float(np.clip(chop, 5.0, 95.0)), 1)





def calculate_hurst_exponent(closes: pd.Series) -> float:

    """Calcula el Exponente de Hurst sobre precios logarítmicos (H>0.55 tendencial, H<0.45 reversión)."""

    if len(closes) < 30:

        return 0.52

    try:

        log_p = np.log(closes.values)

        lags = [2, 4, 8, 16, 32, min(64, len(log_p) // 2)]

        lags = sorted(list(set([l for l in lags if l >= 2])))

        tau_stds = [np.std(log_p[l:] - log_p[:-l]) for l in lags]

        valid = [(l, s) for l, s in zip(lags, tau_stds) if s > 1e-8]

        if len(valid) >= 3:

            x_val = np.log([v[0] for v in valid])

            y_val = np.log([v[1] for v in valid])

            poly = np.polyfit(x_val, y_val, 1)

            h = float(poly[0])

            return round(float(np.clip(h, 0.20, 0.85)), 3)

    except Exception:

        pass

    return 0.52





def determine_market_regime(dist_sma200: float, chop: float, hurst: float, rsi: float = 50.0) -> str:

    """Clasifica el régimen técnico combinando SMA200, Choppiness Index y Hurst."""

    if dist_sma200 > 1.5 and (chop < 46.0 or hurst > 0.53):

        return "Tendencia Alcista"

    elif dist_sma200 < -1.5 and (chop < 46.0 or hurst > 0.53):

        return "Tendencia Bajista"

    elif hurst < 0.45 or (abs(dist_sma200) < 2.5 and 40.0 <= rsi <= 60.0 and chop > 52.0):

        return "Reversión a la Media"

    elif chop > 56.0:

        return "Consolidación Lateral"

    elif dist_sma200 >= 0:

        return "Tendencia Alcista"

    else:

        return "Consolidación Lateral"





def calculate_atr_and_chandelier(closes: pd.Series, high: pd.Series = None, low: pd.Series = None, period: int = 14) -> tuple[float, float]:

    """Calcula el ATR en % del precio y el trailing stop Chandelier Long (High_22 - 3 * ATR)."""

    if closes is None or len(closes) < 5:

        p = float(closes.iloc[-1]) if closes is not None and not closes.empty else 100.0

        return 1.85, round(p * 0.94, 2)

    if high is None:

        high = closes * 1.006

    if low is None:

        low = closes * 0.994

    prev_c = closes.shift(1)

    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)

    atr = tr.rolling(window=period, min_periods=min(5, period)).mean().iloc[-1]

    last_p = float(closes.iloc[-1])

    if pd.isna(atr) or atr <= 0:

        atr = last_p * 0.015

    atr_pct = round(float((atr / max(last_p, 1e-4)) * 100.0), 2)

    h22 = float(high.rolling(window=min(22, len(high)), min_periods=min(5, len(high))).max().iloc[-1])

    chandelier = round(float(max(h22 - 3.0 * atr, last_p * 0.70)), 2)

    return atr_pct, chandelier





def calculate_vwap_proxy_dist(closes: pd.Series, high: pd.Series = None, low: pd.Series = None, window: int = 63) -> float:

    """Calcula la distancia porcentual al precio medio trimestral (VWAP / Typical Price proxy)."""

    if closes is None or len(closes) < 5:

        return 0.0

    if high is None:

        high = closes * 1.006

    if low is None:

        low = closes * 0.994

    tp = (high + low + closes) / 3.0

    rolling_tp = tp.rolling(window=min(window, len(tp)), min_periods=min(10, len(tp))).mean().iloc[-1]

    last_p = float(closes.iloc[-1])

    if pd.isna(rolling_tp) or rolling_tp <= 0:

        return 0.0

    dist = ((last_p - rolling_tp) / rolling_tp) * 100.0

    return round(float(np.clip(dist, -35.0, 35.0)), 2)







def calculate_rrg_metrics(df: pd.DataFrame, benchmark_symbol: str = "SPY") -> pd.DataFrame:

    """

    Calcula las métricas de Rotación Relativa Institucional (JdK RRG) frente al benchmark global (SPY o ACWI):

    - rs_ratio: Ratio de fuerza relativa normalizado alrededor de 100 (media 100, std 8.5).

    - rs_momentum: Inercia / tasa de cambio del ratio normalizada alrededor de 100.

    - rrg_quadrant:

      * '🟢 Liderando (Leading)' si rs_ratio >= 100 y rs_momentum >= 100

      * '🟡 Debilitándose (Weakening)' si rs_ratio >= 100 y rs_momentum < 100

      * '🔴 Rezagado (Lagging)' si rs_ratio < 100 y rs_momentum < 100

      * '🔵 Mejorando (Improving)' si rs_ratio < 100 y rs_momentum >= 100

    """

    df = df.copy()

    bench = df[df["ticker"] == benchmark_symbol]

    if bench.empty:

        bench = df[df["ticker"] == "ACWI"]

    

    b_1y = float(bench["ret_1y"].iloc[0]) if not bench.empty else 0.18

    b_3m = float(bench["ret_3m"].iloc[0]) if (not bench.empty and "ret_3m" in bench.columns) else 0.05

    

    # 1. Fuerza Relativa (RS)

    rs_raw = (1.0 + df["ret_1y"]) / max(1.0 + b_1y, 0.1)

    mean_rs = rs_raw.mean()

    std_rs = max(float(rs_raw.std()), 1e-4)

    rs_z = (rs_raw - mean_rs) / std_rs

    df["rs_ratio"] = (100.0 + rs_z * 8.5).clip(75.0, 125.0).round(2)

    

    # 2. Momento Relativo (ROC de corto plazo 3M vs 1Y)

    r_3m = df["ret_3m"] if "ret_3m" in df.columns else df["ret_1y"] * 0.28

    mom_raw = (1.0 + r_3m) / max(1.0 + b_3m, 0.1)

    mean_mom = mom_raw.mean()

    std_mom = max(float(mom_raw.std()), 1e-4)

    mom_z = (mom_raw - mean_mom) / std_mom

    df["rs_momentum"] = (100.0 + mom_z * 8.5).clip(75.0, 125.0).round(2)

    

    def get_quadrant(r, m):

        if r >= 100.0 and m >= 100.0:

            return "🟢 Liderando (Leading)"

        elif r >= 100.0 and m < 100.0:

            return "🟡 Debilitándose (Weakening)"

        elif r < 100.0 and m < 100.0:

            return "🔴 Rezagado (Lagging)"

        else:

            return "🔵 Mejorando (Improving)"

            

    df["rrg_quadrant"] = [get_quadrant(r, m) for r, m in zip(df["rs_ratio"], df["rs_momentum"])]

    return df



def fetch_ticker_data(symbol: str, meta: dict, timeout_sec: int = 6) -> tuple[dict, pd.DataFrame]:

    """

    Descarga y normaliza los datos cuantitativos y técnicos de un ticker con yfinance.

    Retorna (registro_limpio, df_historia_reciente).

    """

    defaults = meta.get("default_data", {})

    category = meta.get("category", "US Broad & Style")

    crp = float(meta.get("country_risk_premium", 0.0))

    cat_median_pe = get_category_median_pe(category)

    cat_median_pb = get_category_median_pb(category)

    

    # Registro predeterminado robusto

    price_val = float(defaults.get("price", 100.0))

    ret_1y_val = float(defaults.get("ret_1y", 0.15))

    record = {

        "ticker": symbol,

        "name": meta.get("name", symbol),

        "category": category,

        "region": meta.get("region", "Global"),

        "currency_exposure": meta.get("currency_exposure", "USD"),

        "country_risk_premium": crp,

        "growth_tier": meta.get("growth_tier", "Medium"),

        "eu_accessible": bool(meta.get("eu_accessible", True)),

        "ucits_equivalent": str(meta.get("ucits_equivalent", "")),

        "isin": str(meta.get("isin", "")),

        "isin_ucits": str(meta.get("isin_ucits", "")),

        "isin_us": str(meta.get("isin_us", "")),

        "wkn": str(meta.get("wkn", "")),

        "trade_republic_symbol": str(meta.get("trade_republic_symbol", symbol)),

        "is_ucits_native": bool(meta.get("is_ucits_native", False)),

        "market_cap_tier": str(meta.get("market_cap_tier", "🏛️ Large & Mega Cap")),

        "ucits_regulatory_tier": str(meta.get("ucits_regulatory_tier", "🇪🇺 Apto UCITS (Réplica en Bróker UE)")),

        "quote_currency": str(meta.get("quote_currency", "EUR" if meta.get("is_ucits_native", False) else "USD")),

        "yf_symbol": str(meta.get("yf_symbol", symbol)),

        "native_price": float(meta.get("native_price", price_val)),

        "ucits_price_eur": float(meta.get("ucits_price_eur", price_val)),

        "parity_ratio": float(meta.get("parity_ratio", 1.0)),

        "ucits_name": str(meta.get("ucits_name", meta.get("name", symbol))),

        "price": price_val,

        "trailing_pe": float(defaults.get("trailing_pe", cat_median_pe / 0.90)),

        "forward_pe": float(defaults.get("forward_pe", cat_median_pe)),

        "price_to_book": float(defaults.get("price_to_book", cat_median_pb)),

        "dividend_yield": float(defaults.get("dividend_yield", 0.02)),

        "beta": float(defaults.get("beta", 1.0)),

        "aum_billions": float(defaults.get("aum_billions", 10.0)),

        "ret_1y": ret_1y_val,

        "ret_6m": float(defaults.get("ret_6m", 0.08)),

        "ret_ytd": float(defaults.get("ret_ytd", 0.10)),

        "ret_3y_ann": float(defaults.get("ret_3y_ann", ret_1y_val * 0.85)),

        "high_52w": float(defaults.get("high_52w", price_val * 1.08)),

        "low_52w": float(defaults.get("low_52w", price_val * 0.88)),

        "support_level_1y": float(defaults.get("support_level_1y", price_val * 0.92)),

        "sma_50": float(defaults.get("sma_50", price_val * 0.98)),

        "sma_200": float(defaults.get("sma_200", price_val * 0.95)),

        "volatility_1y": float(defaults.get("volatility_1y", 0.16)),

        "sharpe_1y": float(defaults.get("sharpe_1y", 0.68)),

        "sortino_1y": float(defaults.get("sortino_1y", 0.95)),

        "calmar_1y": float(defaults.get("calmar_1y", 1.30)),

        "var_95_daily": float(defaults.get("var_95_daily", -0.017)),

        "cvar_95_daily": float(defaults.get("cvar_95_daily", -0.025)),

        "max_drawdown_1y": float(defaults.get("max_drawdown_1y", -0.09)),

        "drawdown_from_high": float(defaults.get("drawdown_from_high", -0.05)),

        "dist_sma200_pct": float(defaults.get("dist_sma200_pct", 5.0)),

        "rsi_14": float(defaults.get("rsi_14", 55.0)),

        "choppiness_14": float(defaults.get("choppiness_14", 48.0)),

        "hurst_exponent": float(defaults.get("hurst_exponent", 0.52)),

        "market_regime": str(defaults.get("market_regime", "Tendencia Alcista")),

        "z_score_price_1y": float(defaults.get("z_score_price_1y", 0.65)),

        "atr_14_pct": float(defaults.get("atr_14_pct", 1.85)),

        "chandelier_stop_long": float(defaults.get("chandelier_stop_long", price_val * 0.94)),

        "vwap_proxy_dist_pct": float(defaults.get("vwap_proxy_dist_pct", 1.50)),

        "sector_weights_json": json.dumps(defaults.get("sector_weights_default", {})),

        "top_holdings_json": json.dumps(defaults.get("top_holdings_default", [])),

        "country_weights_json": json.dumps(meta.get("country_weights_default", {"Global": 100.0})),

        "last_updated": datetime.datetime.now().isoformat()

    }



    df_hist_out = None



    try:

        yf_query_sym = str(meta.get("yf_symbol", symbol))
        ticker_obj = yf.Ticker(yf_query_sym)

        info = {}

        try:

            info = ticker_obj.info or {}

        except Exception:

            info = {}



        # 1. Precio

        price = None

        for key in ["regularMarketPrice", "navPrice", "previousClose", "currentPrice"]:

            val = info.get(key)

            if val is not None and not pd.isna(val) and float(val) > 0:

                price = float(val)

                break



        # 2. Histórico de 1 año para métricas de riesgo y momentum

        h = None

        try:

            h = ticker_obj.history(period="1y")

        except Exception:

            h = None



        if h is not None and not h.empty and len(h) >= 20:

            closes = h["Close"].dropna()

            if not closes.empty:

                last_hist_price = float(closes.iloc[-1])

                if price is None:

                    price = last_hist_price

                

                # ret_1y

                ret_1y = float((closes.iloc[-1] / closes.iloc[0]) - 1.0)

                record["ret_1y"] = round(ret_1y, 4)

                

                # ret_6m & ret_3m

                idx_6m = max(0, len(closes) - 126)

                ret_6m = float((closes.iloc[-1] / closes.iloc[idx_6m]) - 1.0)

                record["ret_6m"] = round(ret_6m, 4)



                idx_3m = max(0, len(closes) - 63)

                ret_3m = float((closes.iloc[-1] / closes.iloc[idx_3m]) - 1.0)

                record["ret_3m"] = round(ret_3m, 4)



                # ret_ytd

                cur_year = closes.index[-1].year

                closes_ytd = closes[closes.index.year == cur_year]

                if len(closes_ytd) > 1:

                    record["ret_ytd"] = round(float((closes_ytd.iloc[-1] / closes_ytd.iloc[0]) - 1.0), 4)



                # volatility_1y, sharpe, sortino, calmar, var_95, cvar_95

                daily_rets = closes.pct_change().dropna()

                if len(daily_rets) > 10:

                    vol = float(daily_rets.std() * np.sqrt(252))

                    record["volatility_1y"] = round(vol, 4)

                    record["sharpe_1y"] = round((ret_1y - 0.04) / max(vol, 0.05), 2)

                    

                    neg_rets = daily_rets[daily_rets < 0]

                    downside_std = float(neg_rets.std() * np.sqrt(252)) if len(neg_rets) > 3 and neg_rets.std() > 0 else max(vol * 0.7, 0.03)

                    record["sortino_1y"] = round(float((ret_1y - 0.04) / max(downside_std, 0.02)), 2)

                    

                    var95 = float(np.percentile(daily_rets, 5.0))

                    record["var_95_daily"] = round(var95, 4)

                    tail_losses = daily_rets[daily_rets <= var95]

                    cvar95 = float(tail_losses.mean()) if len(tail_losses) > 0 else var95 * 1.3

                    record["cvar_95_daily"] = round(cvar95, 4)



                # max_drawdown_1y, calmar_1y y drawdown_from_high

                cummax = closes.cummax()

                dd = (closes - cummax) / cummax

                mdd = float(dd.min())

                record["max_drawdown_1y"] = round(mdd, 4)

                record["calmar_1y"] = round(float(ret_1y / max(abs(mdd), 0.03)), 2)



                max_52w = float(closes.max())

                min_52w = float(closes.min())

                record["high_52w"] = round(max_52w, 2)

                record["low_52w"] = round(min_52w, 2)

                record["support_level_1y"] = round(float(np.percentile(closes, 15.0)), 2)

                if max_52w > 0:

                    record["drawdown_from_high"] = round(float((last_hist_price - max_52w) / max_52w), 4)



                # sma_50 & sma_200 & dist_sma200_pct

                if len(closes) >= 50:

                    record["sma_50"] = round(float(closes.rolling(window=50).mean().iloc[-1]), 2)

                else:

                    record["sma_50"] = round(last_hist_price * 0.98, 2)



                if len(closes) >= 180:

                    sma200 = float(closes.rolling(window=min(200, len(closes))).mean().iloc[-1])

                    record["sma_200"] = round(sma200, 2)

                    record["dist_sma200_pct"] = round(((last_hist_price - sma200) / sma200) * 100.0, 2)

                else:

                    record["sma_200"] = round(last_hist_price * 0.95, 2)



                record["ret_3y_ann"] = round(float(ret_1y * 0.82 + 0.02), 4)



                # rsi_14, choppiness_14, hurst_exponent, market_regime, z_score_price_1y

                record["rsi_14"] = calculate_rsi(closes, period=14)

                high_s = h["High"].dropna() if "High" in h.columns else None

                low_s = h["Low"].dropna() if "Low" in h.columns else None

                chop_val = calculate_choppiness(high_s, low_s, closes, period=14)

                record["choppiness_14"] = chop_val

                hurst_val = calculate_hurst_exponent(closes)

                record["hurst_exponent"] = hurst_val

                record["market_regime"] = determine_market_regime(record["dist_sma200_pct"], chop_val, hurst_val, record["rsi_14"])

                std_c = float(closes.std())

                record["z_score_price_1y"] = round(float((last_hist_price - float(closes.mean())) / max(std_c, 1e-4)), 2)

                atr_pct, chandelier = calculate_atr_and_chandelier(closes, high_s, low_s, period=14)

                record["atr_14_pct"] = atr_pct

                record["chandelier_stop_long"] = chandelier

                record["vwap_proxy_dist_pct"] = calculate_vwap_proxy_dist(closes, high_s, low_s, window=63)



                # Sparkline de 24 puntos normalizados

                idx_spark = np.linspace(0, len(closes) - 1, 24).astype(int)

                spark_vals = [round(float(closes.iloc[i]), 2) for i in idx_spark]

                record["sparkline_1y_json"] = json.dumps(spark_vals)

                record["support_1y"] = record["support_level_1y"]

                record["cyclicality"] = meta.get("cyclicality", "Moderate")

                record["payout_months_json"] = json.dumps(meta.get("payout_months", [3, 6, 9, 12]))



                # Guardar serie para caché SQLite

                df_hist_out = pd.DataFrame({

                    "ticker": symbol,

                    "date": closes.index.strftime("%Y-%m-%d"),

                    "close": closes.values.round(2)

                })



        if price is not None and price > 0:

            record["price"] = round(price, 2)
            record["native_price"] = round(price, 2)
            if record.get("is_ucits_native", False):
                record["ucits_price_eur"] = round(price, 2)



        # 3. Trailing P/E y Forward P/E (Regla Crítica: forward_pe = trailing_pe * 0.90)

        raw_trailing_pe = info.get("trailingPE")

        raw_forward_pe = info.get("forwardPE")

        

        t_pe = None

        f_pe = None

        if raw_trailing_pe is not None and not pd.isna(raw_trailing_pe) and 2.0 < float(raw_trailing_pe) < 200.0:

            t_pe = float(raw_trailing_pe)

            

        if raw_forward_pe is not None and not pd.isna(raw_forward_pe) and 2.0 < float(raw_forward_pe) < 200.0:

            f_pe = float(raw_forward_pe)



        if f_pe is None:

            if t_pe is not None:

                f_pe = round(t_pe * 0.90, 2)

            else:

                f_pe = cat_median_pe



        if t_pe is None:

            t_pe = round(f_pe / 0.90, 2)



        record["trailing_pe"] = round(t_pe, 2)

        record["forward_pe"] = round(f_pe, 2)



        # 4. Price to Book

        raw_pb = info.get("priceToBook")

        if raw_pb is not None and not pd.isna(raw_pb) and 0.2 < float(raw_pb) < 40.0:

            record["price_to_book"] = round(float(raw_pb), 2)

        else:

            record["price_to_book"] = cat_median_pb



        # 5. Dividend Yield

        raw_dy = info.get("dividendYield") or info.get("trailingAnnualDividendYield")

        record["dividend_yield"] = parse_dividend_yield(raw_dy, fallback=record["dividend_yield"])



        # 6. Beta

        raw_beta = info.get("beta3Year") or info.get("beta")

        if raw_beta is not None and not pd.isna(raw_beta) and 0.05 < float(raw_beta) < 4.0:

            record["beta"] = round(float(raw_beta), 2)



        # 7. AUM Billions

        raw_aum = info.get("totalAssets")

        if raw_aum is not None and not pd.isna(raw_aum) and float(raw_aum) > 0:

            record["aum_billions"] = round(float(raw_aum) / 1e9, 2)



        # 8. Fondos: Sectores y Holdings

        funds = getattr(ticker_obj, "funds_data", None)

        if funds is not None:

            raw_sec = getattr(funds, "sector_weightings", None)

            parsed_sec = parse_sector_weightings(raw_sec, defaults.get("sector_weights_default", {}))

            record["sector_weights_json"] = json.dumps(parsed_sec)



            raw_hold = getattr(funds, "top_holdings", None)

            parsed_hold = parse_top_holdings(raw_hold, defaults.get("top_holdings_default", []))

            record["top_holdings_json"] = json.dumps(parsed_hold)



        # 9. Concentración, Calidad de Beneficios (Sloan), Pricing Power y Misión en Cartera

        sec_for_calc = record.get("sector_weights_json", "{}")

        hold_for_calc = record.get("top_holdings_json", "[]")

        cat_for_calc = record.get("category", "US Broad & Style")



        neff, hhi, megacap_warn = calculate_concentration_metrics(hold_for_calc, cat_for_calc, symbol)

        sloan_r, sloan_g = calculate_sloan_accrual_metrics(sec_for_calc)

        f_pe_est = float(record.get("forward_pe", 18.0))

        pb_est = float(record.get("price_to_book", 2.5))

        implied_roe_est = pb_est / max(f_pe_est, 1.0)

        pricing_pwr = calculate_pricing_power_score(sec_for_calc, implied_roe_est)

        curr_drag = calculate_currency_drag(record.get("currency_exposure", "USD"))

        p_role = determine_portfolio_role(

            symbol, cat_for_calc,

            record.get("growth_tier", "Medium"),

            record.get("cyclicality", "Moderate"),

            float(record.get("dividend_yield", 0.02)),

            f_pe_est, implied_roe_est

        )

        record["n_eff"] = neff

        record["effective_n_holdings"] = neff

        record["hhi"] = hhi

        record["megacap_concentration_warning"] = megacap_warn

        record["megacap_warning"] = megacap_warn

        record["sloan_accrual_ratio"] = sloan_r

        record["sloan_quality_grade"] = sloan_g

        record["pricing_power_score"] = pricing_pwr

        record["currency_drag_penalty_pct"] = curr_drag

        record["currency_drag_pct"] = curr_drag

        record["portfolio_role"] = p_role

        record["search_tags"] = f"{record.get('search_tags', '')} {p_role.lower()} {sloan_g.lower()}".strip()



    except Exception:

        pass



    return record, df_hist_out





def save_dataset(df: pd.DataFrame, hist_df: pd.DataFrame = None):

    """Persiste el DataFrame en Parquet y SQLite con indexación optimizada."""

    ensure_directories()

    

    # 1. Guardar en Parquet

    df.to_parquet(PARQUET_PATH, engine="pyarrow", index=False)

    

    # 2. Guardar en SQLite

    conn = sqlite3.connect(SQLITE_PATH)

    try:

        df.to_sql("indices", conn, if_exists="replace", index=False)

        conn.execute("CREATE INDEX IF NOT EXISTS idx_ticker ON indices(ticker);")

        

        if hist_df is not None and not hist_df.empty:

            hist_df.to_sql("price_history_1y", conn, if_exists="replace", index=False)

            conn.execute("CREATE INDEX IF NOT EXISTS idx_hist_ticker ON price_history_1y(ticker);")

            

        conn.commit()

    finally:

        conn.close()





def build_instant_dataset() -> pd.DataFrame:

    """

    Modo de arranque instantáneo:

    Genera inmediatamente la base de datos completa con los ~150 ETFs y todas sus métricas cuantitativas,

    asegurando latencia 0 y cero valores NaN.

    """

    ensure_directories()

    records = []

    hist_records = []

    now_iso = datetime.datetime.now().isoformat()

    

    # Días para histórico sintético calibrado

    dates = pd.date_range(end=pd.Timestamp.now(), periods=252, freq="B").strftime("%Y-%m-%d")

    

    for symbol, meta in ETF_UNIVERSE.items():

        d = meta.get("default_data", {})

        cat = meta.get("category", "US Broad & Style")

        crp = float(meta.get("country_risk_premium", 0.0))

        cat_pe = get_category_median_pe(cat)

        cat_pb = get_category_median_pb(cat)

        

        t_pe = float(d.get("trailing_pe", cat_pe / 0.90))

        f_pe = float(d.get("forward_pe", cat_pe))

        pb = float(d.get("price_to_book", cat_pb))

        price = float(d.get("price", 100.0))

        ret_1y = float(d.get("ret_1y", 0.15))

        vol_1y = float(d.get("volatility_1y", 0.16))

        

        # Histórico sintético calibrado

        np.random.seed(abs(hash(symbol)) % 1000000)

        shocks = np.random.normal(ret_1y / 252, max(vol_1y, 0.08) / np.sqrt(252), len(dates))

        paths = price * np.exp(np.cumsum(shocks) - np.sum(shocks))

        closes_s = pd.Series(paths)

        daily_rets = closes_s.pct_change().dropna()

        neg_rets = daily_rets[daily_rets < 0]

        downside_std = float(neg_rets.std() * np.sqrt(252)) if len(neg_rets) > 3 and neg_rets.std() > 0 else max(vol_1y * 0.7, 0.03)

        sortino = round(float((ret_1y - 0.04) / max(downside_std, 0.02)), 2)

        cummax = closes_s.cummax()

        mdd = float(((closes_s - cummax) / cummax).min())

        calmar = round(float(ret_1y / max(abs(mdd), 0.03)), 2)

        var95 = float(np.percentile(daily_rets, 5.0))

        tail_losses = daily_rets[daily_rets <= var95]

        cvar95 = float(tail_losses.mean()) if len(tail_losses) > 0 else var95 * 1.3

        chop_val = calculate_choppiness(closes=closes_s, period=14)

        hurst_val = calculate_hurst_exponent(closes_s)

        dist_sma = float(d.get("dist_sma200_pct", 5.0))

        regime = determine_market_regime(dist_sma, chop_val, hurst_val, float(d.get("rsi_14", 55.0)))

        std_c = float(closes_s.std())

        z_score = round(float((price - float(closes_s.mean())) / max(std_c, 1e-4)), 2)

        high_s = closes_s * 1.006

        low_s = closes_s * 0.994

        atr_pct, chandelier = calculate_atr_and_chandelier(closes_s, high_s, low_s, period=14)

        vwap_dist = calculate_vwap_proxy_dist(closes_s, high_s, low_s, window=63)

        

        max_52w = round(float(closes_s.max()), 2)

        min_52w = round(float(closes_s.min()), 2)

        support_p15 = round(float(np.percentile(closes_s, 15.0)), 2)

        sma_50 = round(float(closes_s.rolling(50, min_periods=5).mean().iloc[-1]), 2)

        sma_200 = round(float(closes_s.rolling(200, min_periods=20).mean().iloc[-1]), 2)

        ret_3y = round(float(ret_1y * 0.82 + 0.02), 4)



        sec_def = d.get("sector_weights_default") or DEFAULT_GENERIC_SECTORS

        hold_def = d.get("top_holdings_default") or DEFAULT_GENERIC_HOLDINGS

        cw_def = meta.get("country_weights_default") or {"Global": 100.0}

        conc_neff, conc_hhi, conc_warn = calculate_concentration_metrics(hold_def, cat, symbol)

        sloan_r, sloan_g = calculate_sloan_accrual_metrics(sec_def)

        imp_roe = pb / max(f_pe, 1.0)

        p_pwr = calculate_pricing_power_score(sec_def, imp_roe)

        c_drag = calculate_currency_drag(meta.get("currency_exposure", "USD"))

        p_role = determine_portfolio_role(symbol, cat, meta.get("growth_tier", "Medium"), meta.get("cyclicality", "Moderate"), float(d.get("dividend_yield", 0.02)), f_pe, imp_roe)



        rec = {

            "ticker": symbol,

            "name": meta.get("name", symbol),

            "category": cat,

            "region": meta.get("region", "Global"),

            "currency_exposure": meta.get("currency_exposure", "USD"),

            "country_risk_premium": crp,

            "growth_tier": meta.get("growth_tier", "Medium"),

            "cyclicality": meta.get("cyclicality", "Moderate"),

            "eu_accessible": bool(meta.get("eu_accessible", True)),

            "ucits_equivalent": str(meta.get("ucits_equivalent", "")),

            "isin": str(meta.get("isin", "")),

            "isin_ucits": str(meta.get("isin_ucits", "")),

            "isin_us": str(meta.get("isin_us", "")),

            "wkn": str(meta.get("wkn", "")),

            "trade_republic_symbol": str(meta.get("trade_republic_symbol", symbol)),

            "is_ucits_native": bool(meta.get("is_ucits_native", False)),

            "ucits_regulatory_tier": str(meta.get("ucits_regulatory_tier", "🇪🇺 Apto UCITS (Réplica en Bróker UE)")),

            "quote_currency": str(meta.get("quote_currency", "EUR" if meta.get("is_ucits_native", False) else "USD")),

            "yf_symbol": str(meta.get("yf_symbol", symbol)),

            "native_price": float(meta.get("native_price", price)),

            "ucits_price_eur": float(meta.get("ucits_price_eur", price)),

            "parity_ratio": float(meta.get("parity_ratio", 1.0)),

            "ucits_name": str(meta.get("ucits_name", meta.get("name", symbol))),

            "payout_months_json": json.dumps(meta.get("payout_months", [3, 6, 9, 12])),

            "price": price,

            "trailing_pe": round(t_pe, 2),

            "forward_pe": round(f_pe, 2),

            "price_to_book": round(pb, 2),

            "dividend_yield": round(float(d.get("dividend_yield", 0.02)), 6),

            "beta": round(float(d.get("beta", 1.0)), 2),

            "aum_billions": round(float(d.get("aum_billions", 10.0)), 2),

            "ret_1y": round(ret_1y, 4),

            "ret_6m": round(float(d.get("ret_6m", ret_1y * 0.5)), 4),

            "ret_3m": round(float(d.get("ret_3m", ret_1y * 0.28)), 4),

            "ret_ytd": round(float(d.get("ret_ytd", ret_1y * 0.65)), 4),

            "ret_3y_ann": ret_3y,

            "high_52w": max_52w,

            "low_52w": min_52w,

            "support_level_1y": support_p15,

            "support_1y": support_p15,

            "sparkline_1y_json": json.dumps([round(float(closes_s.iloc[i]), 2) for i in np.linspace(0, len(closes_s)-1, 24).astype(int)]),

            "sma_50": sma_50,

            "sma_200": sma_200,

            "volatility_1y": round(vol_1y, 4),

            "sharpe_1y": round(float(d.get("sharpe_1y", (ret_1y - 0.04) / max(vol_1y, 0.05))), 2),

            "sortino_1y": sortino,

            "calmar_1y": calmar,

            "var_95_daily": round(var95, 4),

            "cvar_95_daily": round(cvar95, 4),

            "max_drawdown_1y": round(mdd, 4),

            "drawdown_from_high": round(float(d.get("drawdown_from_high", -0.05)), 4),

            "dist_sma200_pct": round(dist_sma, 2),

            "rsi_14": round(float(d.get("rsi_14", 55.0)), 1),

            "choppiness_14": chop_val,

            "hurst_exponent": hurst_val,

            "market_regime": regime,

            "z_score_price_1y": z_score,

            "atr_14_pct": atr_pct,

            "chandelier_stop_long": chandelier,

            "vwap_proxy_dist_pct": vwap_dist,

            "sector_weights_json": json.dumps(sec_def),

            "top_holdings_json": json.dumps(hold_def),

            "country_weights_json": json.dumps(cw_def),

            "n_eff": conc_neff,

            "effective_n_holdings": conc_neff,

            "hhi": conc_hhi,

            "megacap_concentration_warning": conc_warn,

            "megacap_warning": conc_warn,

            "sloan_accrual_ratio": sloan_r,

            "sloan_quality_grade": sloan_g,

            "pricing_power_score": p_pwr,

            "currency_drag_penalty_pct": c_drag,

            "currency_drag_pct": c_drag,

            "portfolio_role": p_role,
            "thematic_cluster": str(meta.get("thematic_cluster", "🌍 Bloques Continentales & Globales")),
            "market_cap_tier": str(meta.get("market_cap_tier", "🏛️ Large & Mega Cap")),

            "search_tags": f"{symbol} {meta.get('name', '')} {meta.get('market_cap_tier', '')} {cat} {meta.get('region', '')} {meta.get('ucits_equivalent', '')} {meta.get('isin', '')} {meta.get('isin_ucits', '')} {meta.get('isin_us', '')} {meta.get('wkn', '')} {'ucits priips' if meta.get('eu_accessible') else 'us-only'} {' '.join(list(cw_def.keys()))} {' '.join([h.get('symbol', '') for h in hold_def])} {p_role.lower()} {sloan_g.lower()}".lower(),

            "last_updated": now_iso

        }

        records.append(rec)

        

        for dt, p in zip(dates, paths):

            hist_records.append({"ticker": symbol, "date": dt, "close": round(float(p), 2)})

        

    df = pd.DataFrame(records)

    df = calculate_rrg_metrics(df)

    hist_df = pd.DataFrame(hist_records)

    save_dataset(df, hist_df)

    return df





def run_etl(max_workers: int = 12, symbols: list = None, progress_callback=None) -> pd.DataFrame:

    """

    Ejecuta la ingesta concurrente multihilo con ThreadPoolExecutor(max_workers=12).

    Guarda el dataset maestro y las series históricas en SQLite y Parquet.

    """

    ensure_directories()

    target_symbols = symbols if symbols is not None else list(ETF_UNIVERSE.keys())

    total_count = len(target_symbols)

    

    existing_df = None

    if os.path.exists(PARQUET_PATH):

        try:

            existing_df = pd.read_parquet(PARQUET_PATH)

        except Exception:

            existing_df = None

            

    if existing_df is None or len(existing_df) < len(ETF_UNIVERSE):

        existing_df = build_instant_dataset()

        

    results_map = {row["ticker"]: row for row in existing_df.to_dict("records")}

    all_hist_dfs = []

    

    completed = 0

    start_time = time.time()

    

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:

        future_to_sym = {

            executor.submit(fetch_ticker_data, sym, ETF_UNIVERSE.get(sym, {})): sym

            for sym in target_symbols

        }

        

        for future in concurrent.futures.as_completed(future_to_sym):

            sym = future_to_sym[future]

            try:

                rec, hist_df = future.result()

                if rec and rec.get("ticker"):

                    results_map[sym] = rec

                if hist_df is not None and not hist_df.empty:

                    all_hist_dfs.append(hist_df)

            except Exception:

                pass

                

            completed += 1

            if progress_callback:

                progress_callback(completed, total_count)

                

    elapsed = time.time() - start_time

    print(f"[ETL Pipeline] Concurrencia completada: {completed}/{total_count} tickers en {elapsed:.2f}s")

    

    final_records = [results_map[s] for s in ETF_UNIVERSE.keys() if s in results_map]

    df_final = pd.DataFrame(final_records)

    

    # Cero NaNs garantizados

    df_final["forward_pe"] = df_final["forward_pe"].fillna(18.0)

    df_final["price"] = df_final["price"].fillna(100.0)

    df_final["price_to_book"] = df_final["price_to_book"].fillna(2.5)

    df_final["beta"] = df_final["beta"].fillna(1.0)

    df_final["dividend_yield"] = df_final["dividend_yield"].fillna(0.02)

    df_final["sharpe_1y"] = df_final["sharpe_1y"].fillna(0.50)

    df_final["sortino_1y"] = df_final["sortino_1y"].fillna(0.85)

    df_final["calmar_1y"] = df_final["calmar_1y"].fillna(1.20)

    df_final["var_95_daily"] = df_final["var_95_daily"].fillna(-0.017)

    df_final["cvar_95_daily"] = df_final["cvar_95_daily"].fillna(-0.025)

    df_final["dist_sma200_pct"] = df_final["dist_sma200_pct"].fillna(5.0)

    df_final["rsi_14"] = df_final["rsi_14"].fillna(55.0)

    df_final["choppiness_14"] = df_final["choppiness_14"].fillna(48.0)

    df_final["hurst_exponent"] = df_final["hurst_exponent"].fillna(0.52)

    df_final["market_regime"] = df_final["market_regime"].fillna("Tendencia Alcista")

    df_final["z_score_price_1y"] = df_final["z_score_price_1y"].fillna(0.65)

    df_final["atr_14_pct"] = df_final["atr_14_pct"].fillna(1.85)

    df_final["chandelier_stop_long"] = df_final["chandelier_stop_long"].fillna(df_final["price"] * 0.94)

    df_final["vwap_proxy_dist_pct"] = df_final["vwap_proxy_dist_pct"].fillna(1.50)

    df_final["high_52w"] = df_final["high_52w"].fillna(df_final["price"] * 1.08)

    df_final["low_52w"] = df_final["low_52w"].fillna(df_final["price"] * 0.88)

    df_final["support_level_1y"] = df_final["support_level_1y"].fillna(df_final["price"] * 0.92)

    df_final["sma_50"] = df_final["sma_50"].fillna(df_final["price"] * 0.98)

    df_final["sma_200"] = df_final["sma_200"].fillna(df_final["price"] * 0.95)

    df_final["ret_3y_ann"] = df_final["ret_3y_ann"].fillna(df_final["ret_1y"] * 0.85)

    df_final["n_eff"] = df_final["n_eff"].fillna(35.0)

    df_final["effective_n_holdings"] = df_final["n_eff"]

    df_final["hhi"] = df_final["hhi"].fillna(285.0)

    df_final["megacap_concentration_warning"] = df_final["megacap_concentration_warning"].fillna("")

    df_final["megacap_warning"] = df_final["megacap_concentration_warning"]

    df_final["sloan_accrual_ratio"] = df_final["sloan_accrual_ratio"].fillna(-0.010)

    df_final["sloan_quality_grade"] = df_final["sloan_quality_grade"].fillna("Neutro")

    df_final["pricing_power_score"] = df_final["pricing_power_score"].fillna(68.0)

    df_final["currency_drag_penalty_pct"] = df_final["currency_drag_penalty_pct"].fillna(0.0)

    df_final["currency_drag_pct"] = df_final["currency_drag_penalty_pct"]

    df_final["portfolio_role"] = df_final["portfolio_role"].fillna("Crecimiento Secular (Core Compounder)")

    

    df_final["support_1y"] = df_final.get("support_1y", df_final.get("support_level_1y", df_final["price"] * 0.92))

    df_final = calculate_rrg_metrics(df_final)

    combined_hist = pd.concat(all_hist_dfs, ignore_index=True) if all_hist_dfs else None

    save_dataset(df_final, combined_hist)

    return df_final





def load_dataset() -> pd.DataFrame:

    """Carga ultra rápida desde Parquet (con fallback a SQLite o regeneración instantánea)."""

    if os.path.exists(PARQUET_PATH):

        try:

            df = pd.read_parquet(PARQUET_PATH)

            if len(df) == len(ETF_UNIVERSE) and "isin" in df.columns and "thematic_cluster" in df.columns and "is_ucits_native" in df.columns and "market_cap_tier" in df.columns:

                return df

        except Exception:

            pass

            

    if os.path.exists(SQLITE_PATH):

        try:

            conn = sqlite3.connect(SQLITE_PATH)

            df = pd.read_sql("SELECT * FROM indices", conn)

            conn.close()

            if len(df) == len(ETF_UNIVERSE) and "isin" in df.columns and "thematic_cluster" in df.columns and "is_ucits_native" in df.columns and "market_cap_tier" in df.columns:

                return df

        except Exception:

            pass

            

    return build_instant_dataset()





def load_price_history_table() -> pd.DataFrame:

    """Carga la tabla de histórico de precios diarios para correlaciones."""

    if os.path.exists(SQLITE_PATH):

        try:

            conn = sqlite3.connect(SQLITE_PATH)

            df = pd.read_sql("SELECT ticker, date, close FROM price_history_1y", conn)

            conn.close()

            if not df.empty:

                return df

        except Exception:

            pass

    return pd.DataFrame()





if __name__ == "__main__":

    print("Iniciando pipeline ETL Institucional...")

    df_boot = build_instant_dataset()

    print(f"Modo arranque instantáneo: {len(df_boot)} índices generados y guardados con métricas de riesgo.")

    sample_tickers = ["SPY", "QQQ", "VGK", "EWJ", "EEM", "SOXX", "ACWI", "XLK", "XLF"]

    df_updated = run_etl(max_workers=8, symbols=sample_tickers)

    print(f"Dataset final verificado: {len(df_updated)} registros en {PARQUET_PATH} y {SQLITE_PATH}")

