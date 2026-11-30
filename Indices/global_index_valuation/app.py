# -*- coding: utf-8 -*-
"""
GLOBAL INDEX & ETF QUANT TERMINAL
Terminal Cuantitativo de Alta Frecuencia para Valoración Intrínseca Multi-Modelo,
Composición, Simulación Estocástica y Ejecución de Carteras de ~150 Índices y ETFs Globales.
Desplegado en http://localhost:8504
"""

import os
import sys
import json
import datetime
import numpy as np
import pandas as pd
import scipy.stats as stats
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

# Configurar path para módulos locales
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from universe import (
    ETF_UNIVERSE, COUNTRY_TO_ISO3, get_country_iso3,
    get_etf_replication_type, get_free_float_factor, get_expense_ratio
)
from isin_registry import (
    get_isin, get_isin_ucits, get_isin_us, get_wkn,
    get_trade_republic_symbol, get_ucits_name, get_ucits_price
)
from search_engine import (
    smart_search_indices,
    get_formatted_selector_options,
    get_ticker_from_selector_option,
    get_ticker_to_option_map,
    search_ticker_candidates
)
from etl_pipeline import (
    load_dataset, run_etl, load_price_history_table,
    load_macro_telemetry, fetch_macro_telemetry,
    PARQUET_PATH, SQLITE_PATH
)
from valuation_engine import IndexValuationEngine
from report_generator import (
    generate_index_tearsheet_html,
    generate_portfolio_report_html,
    generate_order_sheet_html,
    generate_one_page_factsheet_html,
    export_tickers_for_platforms
)
from scipy.cluster.hierarchy import linkage, leaves_list


# -----------------------------------------------------------------------------
# 1. REGLA ESTRICTA DE RENDERIZADO HTML Y NAVEGACIÓN DIRECTA A RADIOGRAFÍA 360°
# -----------------------------------------------------------------------------
def jump_to_radiografia_360(ticker: str, switch_tab: bool = True):
    """Sincroniza el activo seleccionado y salta automáticamente a la pestaña Radiografía 360° sin latencia."""
    st.session_state["selected_ticker"] = ticker
    st.session_state["tab2_smart_selector"] = ticker
    st.session_state["tab2_search_query"] = ""
    if switch_tab:
        st.session_state["pending_nav_tab"] = "🎯 Radiografía 360°"
    st.rerun()


def render_html(html_str: str, sidebar: bool = False):
    """
    Renderiza HTML eliminando cualquier indentación inicial para prevenir
    que el parser Markdown de Streamlit interprete líneas con >=4 espacios como bloques <pre><code>.
    """
    clean = " ".join(line.strip() for line in html_str.splitlines() if line.strip())
    if sidebar:
        st.sidebar.markdown(clean, unsafe_allow_html=True)
    else:
        st.markdown(clean, unsafe_allow_html=True)


def render_sidebar_html(html_str: str):
    """Alias para renderizar HTML sin indentación en la barra lateral."""
    render_html(html_str, sidebar=True)


def render_plotly_chart(fig, **kwargs):
    """Renderizado acelerado de Plotly sin barra de herramientas ruidosa y con redimensionamiento nativo."""
    kwargs.setdefault("use_container_width", True)
    kwargs.setdefault("config", {"displayModeBar": False, "responsive": True})
    return st.plotly_chart(fig, **kwargs)


# -----------------------------------------------------------------------------
# PERSISTENCIA Y GESTIÓN DE WATCHLIST
# -----------------------------------------------------------------------------
WATCHLIST_FILE = os.path.join(BASE_DIR, "data", "watchlist.json")


def load_watchlist() -> list:
    """Carga los tickers de la watchlist institucional desde data/watchlist.json."""
    if os.path.exists(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    return data
        except Exception:
            pass
    return ["SPY", "QQQ", "SMH", "SCHD", "VGK"]


def save_watchlist(tickers: list):
    """Persiste los tickers de la watchlist en data/watchlist.json."""
    try:
        os.makedirs(os.path.dirname(WATCHLIST_FILE), exist_ok=True)
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            json.dump(tickers, f, indent=2)
    except Exception:
        pass


# -----------------------------------------------------------------------------
# 2. GENERADOR DEL ICONO: PLANETA DE RED AZUL (BLUE NETWORK WIREFRAME GLOBE)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_blue_network_planet_icon() -> Image.Image:
    """
    Genera un icono esférico de 64x64 px de un Planeta de Red Azul (Wireframe Globe)
    en fondo transparente, con cian eléctrico (#00E5FF), azul profundo (#0D254C)
    y nodos luminosos en las intersecciones para la pestaña del navegador.
    """
    icon_png = os.path.join(BASE_DIR, 'assets', 'quant_indices_icon.png')
    if os.path.exists(icon_png):
        try:
            return Image.open(icon_png)
        except Exception:
            pass
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Base esférica con relleno translúcido azul profundo y borde cian
    draw.ellipse([6, 6, 58, 58], fill=(13, 37, 76, 235), outline=(0, 229, 255, 255), width=2)

    # Paralelos de latitud (elipses horizontales)
    draw.ellipse([10, 15, 54, 49], outline=(41, 121, 255, 170), width=1)
    draw.ellipse([16, 23, 48, 41], outline=(0, 229, 255, 140), width=1)
    draw.line([6, 32, 58, 32], fill=(0, 229, 255, 220), width=1)

    # Meridianos de longitud (elipses verticales)
    draw.ellipse([17, 6, 47, 58], outline=(41, 121, 255, 170), width=1)
    draw.ellipse([24, 6, 40, 58], outline=(41, 121, 255, 170), width=1)
    draw.line([32, 6, 32, 58], fill=(0, 229, 255, 220), width=1)

    # Nodos de red en intersecciones
    nodes = [(32, 15), (32, 23), (32, 32), (32, 41), (32, 49),
             (18, 32), (24, 32), (40, 32), (46, 32),
             (21, 20), (43, 20), (21, 44), (43, 44)]
    for nx, ny in nodes:
        draw.ellipse([nx - 2, ny - 2, nx + 2, ny + 2], fill=(0, 229, 255, 255))
        draw.ellipse([nx - 1, ny - 1, nx + 1, ny + 1], fill=(255, 255, 255, 255))

    return img


# -----------------------------------------------------------------------------
# 3. CONFIGURACIÓN DE PÁGINA STREAMLIT
# -----------------------------------------------------------------------------
planet_icon = get_blue_network_planet_icon()

st.set_page_config(
    page_title="Global Index & ETF Quant Terminal",
    page_icon=planet_icon,
    layout="wide",
    initial_sidebar_state="expanded"
)


# Inyectar Sistema de Diseño Minimalista FinTech (Obsidian Charcoal, Plus Jakarta Sans & JetBrains Mono)
render_html("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stMarkdown, .stMetric, div, span, p, label {
        font-variant-numeric: tabular-nums !important;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        letter-spacing: -0.01em;
    }
    .neo-mono {
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums !important;
    }

    .stApp {
        background-color: #20252D !important;
        background-image: 
            radial-gradient(ellipse 80% 50% at 50% -10%, rgba(56, 189, 248, 0.05), transparent),
            radial-gradient(ellipse 60% 40% at 92% 12%, rgba(0, 229, 255, 0.04), transparent),
            radial-gradient(ellipse 60% 40% at 8% 88%, rgba(0, 230, 118, 0.03), transparent) !important;
        background-attachment: fixed;
    }
    [data-testid="stHeader"], header {
        display: none !important;
    }
    #MainMenu, footer {
        visibility: hidden !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1A1F26 0%, #15181E 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    .block-container {
        padding-top: 1.0rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 96.5% !important;
    }

    .neo-card {
        background: linear-gradient(145deg, rgba(42, 49, 60, 0.96) 0%, rgba(32, 38, 48, 0.98) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 8px 24px -6px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.22s ease, box-shadow 0.22s ease;
        position: relative;
        overflow: hidden;
    }
    .neo-card:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 229, 255, 0.35);
        box-shadow: 0 12px 28px -6px rgba(0, 0, 0, 0.55), 0 0 16px rgba(0, 229, 255, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.12);
    }

    .neo-card-sm {
        background: linear-gradient(145deg, rgba(45, 53, 65, 0.94) 0%, rgba(35, 42, 53, 0.97) 100%);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 11px;
        padding: 10px 13px;
        box-shadow: 0 4px 14px -4px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        transition: all 0.2s ease;
    }
    .neo-card-sm:hover {
        transform: translateY(-1px);
        border-color: rgba(0, 229, 255, 0.30);
        background: linear-gradient(145deg, rgba(52, 61, 75, 0.96) 0%, rgba(40, 48, 60, 0.98) 100%);
    }

    .neo-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.02em;
        backdrop-filter: blur(6px);
    }
    .pulse-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: #00E676;
        box-shadow: 0 0 8px #00E676;
        display: inline-block;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 5px;
        background: rgba(28, 33, 42, 0.94);
        backdrop-filter: blur(12px);
        padding: 5px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.07);
        box-shadow: 0 4px 16px -4px rgba(0, 0, 0, 0.35);
    }
    .stTabs [data-baseweb="tab"] {
        height: 38px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 9px;
        color: #A0AEC0;
        font-size: 12.5px;
        font-weight: 700;
        padding: 0 16px;
        border: 1px solid transparent;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #FFFFFF;
        background-color: rgba(255, 255, 255, 0.05);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0, 229, 255, 0.16) 0%, rgba(59, 130, 246, 0.18) 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(0, 229, 255, 0.45) !important;
        box-shadow: 0 2px 10px rgba(0, 229, 255, 0.14), inset 0 1px 0 rgba(255, 255, 255, 0.15);
    }

    [data-testid="stPlotlyChart"] {
        background: linear-gradient(145deg, rgba(38, 45, 56, 0.94) 0%, rgba(30, 36, 45, 0.97) 100%);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 14px;
        padding: 6px;
        box-shadow: 0 6px 20px -6px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        overflow: hidden;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 6px 20px -6px rgba(0, 0, 0, 0.35);
    }

    [data-testid="stExpander"] {
        background: rgba(33, 39, 49, 0.92) !important;
        border: 1px solid rgba(255, 255, 255, 0.075) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 14px -4px rgba(0, 0, 0, 0.30);
    }

    .stTextInput>div>div>input, .stNumberInput>div>div>input {
        background-color: #262D38 !important;
        border: 1px solid rgba(255, 255, 255, 0.11) !important;
        border-radius: 9px !important;
        color: #F8FAFC !important;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .stTextInput>div>div>input:focus, .stNumberInput>div>div>input:focus {
        border-color: #00E5FF !important;
        background-color: #2C3542 !important;
        box-shadow: 0 0 0 3px rgba(0, 229, 255, 0.14) !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #262D38 !important;
        border-color: rgba(255, 255, 255, 0.10) !important;
        border-radius: 9px !important;
    }

    .stButton>button {
        background: linear-gradient(135deg, #323C4C 0%, #252D3A 100%);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.32);
        border-radius: 9px;
        font-weight: 700;
        font-size: 11.5px;
        padding: 0.32rem 0.8rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #00E5FF 0%, #2563EB 100%);
        color: #111827;
        border-color: transparent;
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(0, 229, 255, 0.30);
    }
    .stDownloadButton>button {
        background: linear-gradient(135deg, #243530 0%, #1A2824 100%);
        color: #00E676;
        border: 1px solid rgba(0, 230, 118, 0.35);
        border-radius: 9px;
        font-weight: 700;
        font-size: 11.5px;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .stDownloadButton>button:hover {
        background: linear-gradient(135deg, #00E676 0%, #059669 100%);
        color: #111827;
        border-color: transparent;
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(0, 230, 118, 0.30);
    }
    div[data-testid="stSegmentedControl"] {
        background: rgba(28, 33, 42, 0.94) !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 9px !important;
        padding: 3px !important;
    }
    div[data-testid="stSegmentedControl"] button {
        border-radius: 7px !important;
        font-size: 11px !important;
        font-weight: 700 !important;
        padding: 3px 9px !important;
    }
    div[data-testid="stPills"] button {
        background: rgba(40, 48, 60, 0.85) !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
        color: #CBD5E1 !important;
        font-size: 10.5px !important;
        font-weight: 700 !important;
        border-radius: 6px !important;
        padding: 2px 7px !important;
        transition: all 0.18s ease !important;
    }
    div[data-testid="stPills"] button:hover {
        background: rgba(0, 229, 255, 0.20) !important;
        border-color: rgba(0, 229, 255, 0.5) !important;
        color: #FFFFFF !important;
    }

</style>
""")


# -----------------------------------------------------------------------------
# COMPONENTES VISUALES SVG Y TERMÓMETROS INTERACTIVOS (NEXT-GEN GRAY UI)
# -----------------------------------------------------------------------------
def build_svg_score_ring(score: float, size: int = 50) -> str:
    """Genera un anillo de progreso circular SVG moderno con código de color dinámico."""
    sc = float(np.clip(score, 0.0, 100.0))
    if sc >= 65:
        ring_col = "#00E676"
    elif sc >= 50:
        ring_col = "#00E5FF"
    elif sc >= 38:
        ring_col = "#FFC400"
    else:
        ring_col = "#FF2A6D"

    r = (size - 8) / 2.0
    c = size / 2.0
    circumf = 2.0 * np.pi * r
    dash = (sc / 100.0) * circumf
    gap = circumf - dash
    font_sz = max(10, int(size * 0.27))

    return f"""
    <div style="position:relative; width:{size}px; height:{size}px; display:inline-flex; align-items:center; justify-content:center; flex-shrink:0;" title="Quant Conviction Score: {sc:.1f}/100">
        <svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" style="transform: rotate(-90deg);">
            <circle cx="{c}" cy="{c}" r="{r:.1f}" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="4.2"/>
            <circle cx="{c}" cy="{c}" r="{r:.1f}" fill="none" stroke="{ring_col}" stroke-width="4.2" stroke-linecap="round" stroke-dasharray="{dash:.1f} {gap:.1f}"/>
        </svg>
        <div class="neo-mono" style="position:absolute; font-size:{font_sz}px; font-weight:800; color:#FFFFFF; letter-spacing:-0.5px;">{sc:.0f}</div>
    </div>
    """



def build_unified_exec_metric_card(title: str, icon_str: str, main_val: str, main_lbl: str, sub_val: str, sub_lbl: str, accent_col: str, bar_pct: float = 75.0) -> str:
    """Construye un módulo ejecutivo moderno y minimalista de doble métrica con barra de progreso luminosa."""
    pct_clamped = float(np.clip(bar_pct, 6.0, 100.0))
    return f"""
    <div class="neo-card" style="padding: 15px 17px; height: 100%;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <span style="font-size:10.5px; color:#94A3B8; text-transform:uppercase; font-weight:700; letter-spacing:0.03em;">{title}</span>
            <span style="width:26px; height:26px; border-radius:7px; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.09); display:inline-flex; align-items:center; justify-content:center; font-size:12.5px;">{icon_str}</span>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:4px;">
            <div class="neo-mono" style="font-size:21px; font-weight:800; color:#FFFFFF; letter-spacing:-0.5px;">{main_val}</div>
            <div style="font-size:11px; font-weight:700; color:{accent_col};">{main_lbl}</div>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center; font-size:11px; color:#CBD5E1; margin-bottom:9px; padding-top:4px; border-top:1px solid rgba(255,255,255,0.06);">
            <span style="color:#94A3B8;">{sub_lbl}:</span>
            <strong class="neo-mono" style="color:#FFFFFF;">{sub_val}</strong>
        </div>
        <div style="width:100%; height:3px; background:rgba(255,255,255,0.07); border-radius:999px; overflow:hidden;">
            <div style="width:{pct_clamped:.0f}%; height:100%; background:{accent_col}; border-radius:999px; box-shadow:0 0 6px {accent_col};"></div>
        </div>
    </div>
    """


def build_neo_kpi_card(title: str, main_val: str, sub_val: str, accent_col: str, icon_str: str, bar_pct: float = 70.0) -> str:
    """Construye una tarjeta Bento minimalista con icono, métrica mono y barra de progreso sutil."""
    if not str(accent_col).startswith("#") and str(icon_str).startswith("#"):
        accent_col, icon_str = icon_str, accent_col
    pct_clamped = float(np.clip(bar_pct, 6.0, 100.0))
    return f"""
    <div class="neo-card" style="padding: 13px 15px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
            <span style="font-size:10px; color:#94A3B8; text-transform:uppercase; font-weight:700; letter-spacing:0.04em;">{title}</span>
            <span style="width:25px; height:25px; border-radius:7px; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.09); display:inline-flex; align-items:center; justify-content:center; font-size:12px;">{icon_str}</span>
        </div>
        <div class="neo-mono" style="font-size:20px; font-weight:800; color:#FFFFFF; margin-bottom:3px; line-height:1.15;">{main_val}</div>
        <div style="font-size:10.5px; color:{accent_col}; font-weight:600; margin-bottom:7px;">{sub_val}</div>
        <div style="width:100%; height:3px; background:rgba(255,255,255,0.07); border-radius:999px; overflow:hidden;">
            <div style="width:{pct_clamped:.0f}%; height:100%; background:{accent_col}; border-radius:999px; box-shadow: 0 0 6px {accent_col};"></div>
        </div>
    </div>
    """


def build_price_thermometer_html(price: float, stop: float, buy_low: float, buy_high: float, target: float, cur_sym: str) -> str:
    """Genera un termómetro visual moderno y minimalista de rango de precios."""
    low_bound = min(stop, buy_low, price) * 0.96
    high_bound = max(target, buy_high, price) * 1.04
    span = max(0.01, high_bound - low_bound)

    def to_pct(val: float) -> float:
        return float(np.clip(((val - low_bound) / span) * 100.0, 2.0, 98.0))

    p_stop = to_pct(stop)
    p_bl = to_pct(buy_low)
    p_bh = max(p_bl + 3.0, to_pct(buy_high))
    p_cur = to_pct(price)
    p_tgt = to_pct(target)

    return f"""
    <div style="background: rgba(18, 23, 31, 0.70); border: 1px solid rgba(255,255,255,0.065); border-radius: 11px; padding: 10px 15px; margin-top: 10px;">
        <div style="display:flex; justify-content:space-between; align-items:center; font-size:10.5px; color:#94A3B8; margin-bottom:6px; flex-wrap:wrap; gap:8px;">
            <span>🛑 Stop: <strong class="neo-mono" style="color:#FF2A6D;">{stop:,.2f} {cur_sym}</strong></span>
            <span>🎯 Zona Compra: <strong class="neo-mono" style="color:#00E676;">{buy_low:,.2f} - {buy_high:,.2f} {cur_sym}</strong></span>
            <span>⚡ Actual: <strong class="neo-mono" style="color:#FFFFFF;">{price:,.2f} {cur_sym}</strong></span>
            <span>🚀 Target 12M: <strong class="neo-mono" style="color:#00E5FF;">{target:,.2f} {cur_sym}</strong></span>
        </div>
        <div style="position:relative; height:7px; background:rgba(255,255,255,0.07); border-radius:999px; margin: 7px 0 3px 0;">
            <div style="position:absolute; left:{p_bl:.1f}%; width:{max(2.0, p_bh - p_bl):.1f}%; top:0; bottom:0; background:linear-gradient(90deg, rgba(0,230,118,0.4), rgba(0,230,118,0.8)); border-radius:999px;"></div>
            <div style="position:absolute; left:{p_stop:.1f}%; top:-2px; width:3px; height:11px; background:#FF2A6D; border-radius:2px;" title="Stop Loss"></div>
            <div style="position:absolute; left:{p_tgt:.1f}%; top:-2px; width:3px; height:11px; background:#00E5FF; border-radius:2px;" title="Target 12M"></div>
            <div style="position:absolute; left:calc({p_cur:.1f}% - 6px); top:-4px; width:15px; height:15px; border-radius:50%; background:#FFFFFF; border:3px solid #00E5FF; box-shadow:0 0 10px #00E5FF;" title="Precio Actual"></div>
        </div>
    </div>
    """


def build_idea_visual_card(r, cur_rate: float, cur_sym: str, mode: str = "buy") -> str:
    """Construye una tarjeta visual moderna y minimalista con cotización real del broker."""
    row_sym = str(r.get("active_cur_sym", cur_sym))
    p_loc = float(r.get("price", 100.0)) / cur_rate
    tgt_loc = float(r.get("target_price_12m", p_loc)) / cur_rate
    stop_p = float(r.get("stop_loss_level", p_loc * 0.90)) / cur_rate
    u_pct = float(r.get("upside_pct", 0.0))
    q_sc = float(r.get("quant_score", 60.0))
    dy_pct = float(r.get("dividend_yield", 0.0)) * 100.0
    tr_sym = str(r.get("trade_republic_symbol", r.get("ticker", "")))
    ucits_p = float(r.get("ucits_price_eur", p_loc))
    is_nat = bool(r.get("is_ucits_native", False))
    eu_ok = bool(r.get("eu_accessible", True))
    if is_nat:
        ucits_pill = f"<span style='background:rgba(0,230,118,0.14); color:#00E676; border:1px solid rgba(0,230,118,0.32); padding:1px 5px; border-radius:4px; font-size:9px; font-weight:700;'>🏛️ UCITS: {tr_sym} ({ucits_p:,.2f}€)</span>"
    elif eu_ok:
        ucits_pill = f"<span style='background:rgba(0,229,255,0.12); color:#00E5FF; border:1px solid rgba(0,229,255,0.28); padding:1px 5px; border-radius:4px; font-size:9px; font-weight:700;'>🇪🇺 TR {tr_sym}: {ucits_p:,.2f}€</span>"
    else:
        ucits_pill = "<span style='background:rgba(255,42,109,0.12); color:#FF2A6D; border:1px solid rgba(255,42,109,0.28); padding:1px 5px; border-radius:4px; font-size:9px; font-weight:700;'>🇺🇸 Solo US</span>"
    cur_sym = row_sym
    t_clust = str(r.get("thematic_cluster", r.get("category", "")))
    cat_short = t_clust.split(",")[0][:18]
    is_ldr = bool(r.get("is_sector_leader", False))
    ldr_pill = "<span style='background:rgba(255,215,0,0.16); color:#FFD700; border:1px solid rgba(255,215,0,0.4); padding:1px 5px; border-radius:3px; font-size:8.5px; font-weight:800;'>★ TOP SECTOR</span>" if is_ldr else ""
    cat_pill = f"<span style='background:rgba(0,229,255,0.08); color:#00E5FF; border:1px solid rgba(0,229,255,0.2); padding:1px 5px; border-radius:3px; font-size:9px; font-weight:600;'>{cat_short}</span>{ldr_pill}"

    ring_svg = build_svg_score_ring(q_sc, size=38)

    if mode == "buy":
        badge_col = "#00E676"
        main_metric = f"+{u_pct:.1f}%"
        sub_metric = f"R/B {float(r.get('risk_reward_ratio', 2.0)):.1f}x"
        bar_w = float(np.clip(u_pct * 3.0, 12.0, 100.0))
        foot_str = f"<span class='neo-mono'>{p_loc:,.2f}{cur_sym}</span> ➔ <strong class='neo-mono' style='color:#00E5FF;'>{tgt_loc:,.2f}{cur_sym}</strong> {ucits_pill}"
    elif mode == "dividend":
        badge_col = "#FFD700"
        main_metric = f"{dy_pct:.2f}%"
        sub_metric = f"Upside {u_pct:+.1f}%"
        bar_w = float(np.clip(dy_pct * 15.0, 15.0, 100.0))
        foot_str = f"<span class='neo-mono'>{p_loc:,.2f}{cur_sym}</span> &bull; Sortino: <strong class='neo-mono' style='color:#F8FAFC;'>{float(r.get('sortino_1y', 1.0)):.2f}</strong> {ucits_pill}"
    else:
        is_trp = bool(r.get("is_value_trap", False))
        badge_col = "#FF6D00" if is_trp else "#FF2A6D"
        main_metric = "TRAMPA ROE" if is_trp else f"{u_pct:.1f}%"
        sub_metric = f"P/E {float(r.get('forward_pe', 20.0)):.1f}x"
        bar_w = float(np.clip(abs(u_pct) * 3.0 + 25.0, 25.0, 100.0))
        foot_str = f"Stop: <strong class='neo-mono' style='color:#FF2A6D;'>{stop_p:,.2f}{cur_sym}</strong> &bull; 1Y: {float(r.get('ret_1y', 0.0))*100:+.1f}% {ucits_pill}"

    return f"""
    <div class="neo-card-sm" style="margin-bottom:6px; padding:9px 12px;">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <div style="display:flex; align-items:center; gap:8px; min-width:0;">
                {ring_svg}
                <div style="min-width:0;">
                    <div style="display:flex; align-items:center; gap:5px;">
                        <span class="neo-mono" style="font-size:14px; font-weight:800; color:#FFFFFF;">{r['ticker']}</span>
                        {cat_pill}
                        <span style="font-size:10.5px; color:#CBD5E1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{r['name'][:18]}</span>
                    </div>
                    <div style="font-size:10px; color:#94A3B8; margin-top:2px;">{foot_str}</div>
                </div>
            </div>
            <div style="text-align:right; flex-shrink:0;">
                <div class="neo-mono" style="font-size:13.5px; font-weight:800; color:{badge_col};">{main_metric}</div>
                <div style="font-size:9.5px; color:#94A3B8;">{sub_metric}</div>
            </div>
        </div>
        <div style="width:100%; height:2.5px; background:rgba(255,255,255,0.06); border-radius:999px; margin-top:6px; overflow:hidden;">
            <div style="width:{bar_w:.0f}%; height:100%; background:{badge_col}; border-radius:999px;"></div>
        </div>
    </div>
    """


# -----------------------------------------------------------------------------
# 4. CARGA DE DATOS, TELEMETRÍA MACRO Y MOTOR CUANTITATIVO
# -----------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_raw_dataset() -> pd.DataFrame:
    """Carga ultra rápida desde Parquet con pre-parseo de sparklines para fluidez con 1.000 ETFs."""
    df_loaded = load_dataset()
    if df_loaded is not None and not df_loaded.empty and "sparkline_1y_json" in df_loaded.columns and "sparkline_1y" not in df_loaded.columns:
        df_loaded = df_loaded.copy()
        df_loaded["sparkline_1y"] = [
            json.loads(x) if isinstance(x, str) else (x if isinstance(x, list) else [])
            for x in df_loaded["sparkline_1y_json"].tolist()
        ]
    return df_loaded


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_price_history() -> pd.DataFrame:
    """Carga tabla histórica de precios diarios."""
    return load_price_history_table()


@st.cache_data(show_spinner=False)
def compute_engine_valuation(df_raw: pd.DataFrame, rf: float, erp: float, g: float, crp_m: float, fx_hedge: bool = False) -> pd.DataFrame:
    """Ejecuta la valoración vectorial (sub-50ms) con calibración de 4 anclas."""
    engine = IndexValuationEngine(rf_rate=rf, target_erp=erp, base_terminal_growth=g, crp_multiplier=crp_m)
    return engine.calculate_valuation(df_raw, fx_hedged_eur=fx_hedge)


# Cargar telemetría macro en vivo
macro_telemetry = load_macro_telemetry()
live_rf_default = float(macro_telemetry.get("rf_rate", 0.0415))
live_eur_usd = float(macro_telemetry.get("eur_usd", 1.085))


# -----------------------------------------------------------------------------
# 5. SIDEBAR INSTITUCIONAL SIMPLIFICADA Y ORDENADA
# -----------------------------------------------------------------------------
render_sidebar_html("""
<div class="neo-card" style="padding: 14px 16px; margin-bottom: 16px; border-radius: 14px;">
    <div style="display: flex; align-items: center; gap: 12px;">
        <div style="width: 38px; height: 38px; border-radius: 10px; background: radial-gradient(circle at 30% 30%, rgba(0, 229, 255, 0.25), rgba(13, 37, 76, 0.9)); border: 1px solid rgba(0, 229, 255, 0.4); display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
            <svg width="24" height="24" viewBox="0 0 64 64" fill="none">
                <circle cx="32" cy="32" r="26" stroke="#00E5FF" stroke-width="3"/>
                <ellipse cx="32" cy="32" rx="26" ry="12" stroke="#38BDF8" stroke-width="2" stroke-dasharray="3 3"/>
                <ellipse cx="32" cy="32" rx="12" ry="26" stroke="#38BDF8" stroke-width="2" stroke-dasharray="3 3"/>
                <circle cx="32" cy="32" r="4" fill="#00E676"/>
            </svg>
        </div>
        <div>
            <div style="font-size: 13px; font-weight: 800; color: #F8FAFC; letter-spacing: 0.03em;">QUANT TERMINAL</div>
            <div style="font-size: 11px; color: #38BDF8; font-weight: 600; display:flex; align-items:center; gap:5px;">
                <span class="pulse-dot" style="width:6px; height:6px;"></span> Multi-Asset Desk
            </div>
        </div>
    </div>
</div>
""")

# 1. Controles Esenciales Siempre Visibles: Divisa, Capital y Filtro UCITS
st.sidebar.markdown("#### 💰 Configuración Operativa")
UCITS_FILTER_OPTIONS = [
    "🇪🇺 Normativa UCITS (Aptos UE · 958)",
    "🏛️ Solo UCITS Nativos (Domicilio UE · 749)",
    "🌐 Todos (Global · 1.000)",
    "🇺🇸 Solo EE.UU. No-UCITS (42)"
]
if "ucits_reg_mode" not in st.session_state or st.session_state["ucits_reg_mode"] not in UCITS_FILTER_OPTIONS:
    st.session_state["ucits_reg_mode"] = UCITS_FILTER_OPTIONS[0]

BROKER_QUOTE_OPTIONS = [
    "🏛️ Cotización Oficial del Ticker (Bolsa Origen)",
    "🇪🇺 Cotización Réplica UCITS (Trade Republic / XETRA €)",
    "💱 Conversión Divisa Base"
]
if "broker_quote_mode" not in st.session_state or st.session_state["broker_quote_mode"] not in BROKER_QUOTE_OPTIONS:
    st.session_state["broker_quote_mode"] = BROKER_QUOTE_OPTIONS[0]

col_cur_sel, col_fx_info = st.sidebar.columns([1.2, 0.8])
with col_cur_sel:
    user_currency_choice = st.radio("Divisa Base", ["EUR (€)", "USD ($)"], index=0, horizontal=True)
cur_code = "EUR" if "EUR" in user_currency_choice else "USD"
cur_sym = "€" if cur_code == "EUR" else "$"
cur_rate = 1.0

with col_fx_info:
    render_html(f"<div style='font-size:11px; color:#94A3B8; padding-top:8px;'>EUR/USD:<br><strong class='neo-mono' style='color:#00E5FF;'>{live_eur_usd:.4f}</strong></div>")

user_capital = st.sidebar.number_input(
    f"Capital de Inversión ({cur_sym})",
    min_value=1000.0,
    max_value=50000000.0,
    value=50000.0,
    step=5000.0,
    format="%.0f"
)

sb_ucits_choice = st.sidebar.selectbox(
    "🇪🇺 Normativa Europea (Filtro UCITS):",
    UCITS_FILTER_OPTIONS,
    index=UCITS_FILTER_OPTIONS.index(st.session_state["ucits_reg_mode"]),
    help="Filtra por ETFs que cumplen con la normativa europea UCITS (nativos domiciliados en la UE o accesibles mediante réplica UCITS en Trade Republic, Scalable Capital, DeGiro y MyInvestor)."
)
if sb_ucits_choice != st.session_state["ucits_reg_mode"]:
    st.session_state["ucits_reg_mode"] = sb_ucits_choice
    st.rerun()

sb_quote_choice = st.sidebar.selectbox(
    "📈 Modo Cotización de Bróker:",
    BROKER_QUOTE_OPTIONS,
    index=BROKER_QUOTE_OPTIONS.index(st.session_state["broker_quote_mode"]),
    help="Elige si deseas ver la cotización exacta del ticker en su bolsa oficial (NYSE/NASDAQ/XETRA) o la cotización en euros de su réplica UCITS en XETRA / Trade Republic."
)
if sb_quote_choice != st.session_state["broker_quote_mode"]:
    st.session_state["broker_quote_mode"] = sb_quote_choice
    st.rerun()

eu_filter_enabled = st.session_state["ucits_reg_mode"] in (UCITS_FILTER_OPTIONS[0], UCITS_FILTER_OPTIONS[1])
st.session_state["eu_filter"] = eu_filter_enabled

hide_value_traps = st.sidebar.checkbox(
    "🚫 Ocultar Trampas de Valor (ROE < ke)",
    value=True,
    help="Filtra activos con descuento aparente pero destrucción estructural de valor económico."
)

# 2. Escenario Macroeconómico (Con calibración automática o manual en desplegable)
st.sidebar.markdown("---")
st.sidebar.markdown("#### 🌍 Escenario Macroeconómico")
macro_preset = st.sidebar.selectbox(
    "Preset de Mercado en 1 Clic:",
    [
        "Condiciones Reales de Mercado Hoy",
        "Aterrizaje Suave / Recorte de Tipos",
        "Inflación Persistente / Tipos Altos",
        "Recesión / Estrés Defensivo"
    ],
    index=0
)

if macro_preset == "Aterrizaje Suave / Recorte de Tipos":
    p_rf_def, p_erp_def, p_g_def = 3.5, 4.0, 3.0
elif macro_preset == "Inflación Persistente / Tipos Altos":
    p_rf_def, p_erp_def, p_g_def = 5.2, 5.0, 2.0
elif macro_preset == "Recesión / Estrés Defensivo":
    p_rf_def, p_erp_def, p_g_def = 3.0, 6.0, 1.5
else:
    p_rf_def = round(float(np.clip(live_rf_default * 100.0, 2.0, 7.0)), 1)
    p_erp_def, p_g_def = 4.5, 2.5

with st.sidebar.expander("⚙️ Calibración Avanzada (Rf, ERP, g, FX)", expanded=False):
    param_rf = st.slider("Tasa Libre de Riesgo (Rf %)", min_value=2.0, max_value=7.0, value=float(p_rf_def), step=0.1) / 100.0
    param_erp = st.slider("Prima de Riesgo (ERP %)", min_value=2.5, max_value=7.5, value=float(p_erp_def), step=0.1) / 100.0
    param_g = st.slider("Crecimiento Terminal (g %)", min_value=1.0, max_value=4.0, value=float(p_g_def), step=0.1) / 100.0
    param_crp_mult = st.slider("Multiplicador Riesgo País (CRP)", min_value=0.0, max_value=2.5, value=1.0, step=0.1)
    fx_hedge_toggle = st.checkbox(
        "🛡️ Ajuste Cobertura Divisa (EUR Carry)",
        value=False,
        help="Ajusta el coste de capital para activos fuera de la zona euro reflejando el coste de cobertura (~120 bps)."
    )

# Inicializar estado de sesión
if "watchlist" not in st.session_state:
    st.session_state.watchlist = load_watchlist()
if "selected_ticker" not in st.session_state:
    st.session_state["selected_ticker"] = "SPY"
if "global_search_input" not in st.session_state:
    st.session_state["global_search_input"] = ""

raw_df = get_cached_raw_dataset()
price_history_df = get_cached_price_history()
val_df = compute_engine_valuation(raw_df, param_rf, param_erp, param_g, param_crp_mult, fx_hedge=fx_hedge_toggle)

# Validación de esquema institucional para evitar cachés obsoletas de Streamlit
required_cols = [
    "g_implied", "g_stage1", "expectations_gap_bps", "actionable_verdict", "is_value_trap",
    "trap_warning", "confidence_grade", "optimal_buy_zone_low", "optimal_buy_zone_high",
    "target_price_12m", "stop_loss_level", "risk_reward_ratio", "equity_duration_years",
    "intrinsic_cape", "factor_value", "factor_quality", "factor_momentum", "factor_lowvol", "factor_income",
    "expected_total_return_12m_pct", "shareholder_cash_yield_pct", "fundamental_eps_growth_pct",
    "valuation_rerating_pct", "valuation_z_score", "eu_accessible", "ucits_equivalent",
    "pillar_earnings", "pillar_cashflows", "pillar_economic_value", "thematic_cluster", "sector_relative_upside_pct", "cluster_percentile", "is_sector_leader",
    "peg_ratio", "pegy_ratio", "fcf_yield_pct", "ev_ebitda_implied", "irr_5y_expected_pct", "bayesian_prob_undervalued_pct", "valuation_std_error_pct", "valuation_snr", "market_cap_tier"
]
if len(val_df) != len(ETF_UNIVERSE) or any(col not in val_df.columns for col in required_cols):
    st.cache_data.clear()
    raw_df = load_dataset()
    price_history_df = load_price_history_table()
    val_df = IndexValuationEngine(rf_rate=param_rf, target_erp=param_erp, base_terminal_growth=param_g, crp_multiplier=param_crp_mult).calculate_valuation(raw_df, fx_hedged_eur=fx_hedge_toggle)

# Sincronización exacta de precios de cotización según modo de bróker elegido
active_quote_mode = st.session_state.get("broker_quote_mode", BROKER_QUOTE_OPTIONS[0])
val_df = val_df.copy()
if "native_price" not in val_df.columns:
    val_df["native_price"] = val_df["price"]
if "quote_currency" not in val_df.columns:
    val_df["quote_currency"] = np.where(val_df.get("is_ucits_native", False), "EUR", "USD")
if "is_ucits_native" not in val_df.columns:
    val_df["is_ucits_native"] = val_df["isin"].astype(str).str.startswith(("IE", "LU", "DE", "FR", "NL", "JE"))
if "ucits_regulatory_tier" not in val_df.columns:
    val_df["ucits_regulatory_tier"] = np.where(
        val_df["is_ucits_native"],
        "🏛️ UCITS Nativo (Domicilio UE)",
        np.where(val_df["eu_accessible"], "🇪🇺 Apto UCITS (Réplica en Bróker UE)", "🇺🇸 Solo EE.UU. (No UCITS / Sin KID)")
    )

_price_cols_to_scale = [
    "price", "intrinsic_value_composite", "intrinsic_value_dcf", "intrinsic_value_pe",
    "intrinsic_value_pb", "intrinsic_value_Rim", "intrinsic_value_ddm", "intrinsic_value_ey",
    "intrinsic_value_p20", "intrinsic_value_p80", "optimal_buy_zone_low", "optimal_buy_zone_high",
    "target_price_12m", "stop_loss_level", "sma_50", "sma_200", "high_52w", "low_52w",
    "support_level_1y", "support_1y", "chandelier_stop_long"
]

if "Réplica UCITS" in active_quote_mode:
    # Escalar todos los precios y objetivos al precio exacto en EUR del ETF UCITS en XETRA / Trade Republic
    _scale_factor = (val_df["ucits_price_eur"].astype(float) / val_df["price"].astype(float).clip(lower=0.01)).fillna(1.0)
    for _pc in _price_cols_to_scale:
        if _pc in val_df.columns:
            val_df[_pc] = (val_df[_pc].astype(float) * _scale_factor).round(2)
    val_df["active_cur_sym"] = "€"
    cur_sym = "€"
    cur_rate = 1.0
elif "Conversión Divisa Base" in active_quote_mode:
    # Convertir desde la divisa nativa del ticker (EUR o USD) a la divisa base elegida
    if cur_code == "EUR":
        _scale_factor = np.where(val_df["quote_currency"] == "USD", 1.0 / max(live_eur_usd, 0.5), 1.0)
        val_df["active_cur_sym"] = "€"
        cur_sym = "€"
    else:
        _scale_factor = np.where(val_df["quote_currency"] == "EUR", live_eur_usd, 1.0)
        val_df["active_cur_sym"] = "$"
        cur_sym = "$"
    for _pc in _price_cols_to_scale:
        if _pc in val_df.columns:
            val_df[_pc] = (val_df[_pc].astype(float) * _scale_factor).round(2)
    cur_rate = 1.0
else:
    # Cotización Oficial del Ticker en su bolsa primaria (XETRA en € para UCITS nativos, NYSE/NASDAQ en $ para US)
    val_df["active_cur_sym"] = np.where(val_df["quote_currency"] == "EUR", "€", "$")
    cur_rate = 1.0

val_df["native_quote_display"] = [
    f"€{p:,.2f}" if c == "EUR" else f"${p:,.2f}"
    for p, c in zip(val_df["native_price"].astype(float), val_df["quote_currency"].astype(str))
]

# Universo Activo transversal según filtro europeo UCITS seleccionado
active_ucits_mode = st.session_state.get("ucits_reg_mode", UCITS_FILTER_OPTIONS[0])
if "Solo UCITS Nativos" in active_ucits_mode:
    val_df_active = val_df[val_df["is_ucits_native"] == True].copy()
elif "Normativa UCITS" in active_ucits_mode:
    val_df_active = val_df[val_df["eu_accessible"] == True].copy()
elif "Solo EE.UU." in active_ucits_mode:
    val_df_active = val_df[val_df["eu_accessible"] == False].copy()
else:
    val_df_active = val_df.copy()

available_tickers = sorted(val_df_active["ticker"].unique().tolist())
all_tickers_list = sorted(val_df_active["ticker"].unique().tolist())
ticker_to_label_map = get_ticker_to_option_map(val_df_active)

# 3. Filtros de Universo y Watchlist en Desplegable Ordenado
with st.sidebar.expander("🔍 Filtros de Universo & Watchlist", expanded=False):
    filter_only_watchlist = st.checkbox("⭐ Mostrar solo mi Watchlist", value=False)
    wl_current = [t for t in st.session_state.watchlist if t in all_tickers_list]
    selected_wl = st.multiselect("Editar Watchlist:", all_tickers_list, default=wl_current)
    if set(selected_wl) != set(st.session_state.watchlist):
        st.session_state.watchlist = selected_wl
        save_watchlist(selected_wl)

    all_mcap_sb = ["Todos"] + sorted(val_df_active["market_cap_tier"].unique().tolist()) if "market_cap_tier" in val_df_active.columns else ["Todos"]
    sel_mcap_sb = st.selectbox("Tamaño / Capitalización (Market Cap)", all_mcap_sb, index=0)

    all_clusters_sb = ["Todos"] + sorted(val_df_active["thematic_cluster"].unique().tolist()) if "thematic_cluster" in val_df_active.columns else ["Todos"]
    sel_cluster_sb = st.selectbox("Cluster Sectorial / Temático", all_clusters_sb, index=0)

    all_categories = ["Todas"] + sorted(val_df_active["category"].unique().tolist())
    sel_category = st.selectbox("Categoría Macro", all_categories, index=0)

    all_regions = ["Todas"] + sorted(val_df_active["region"].unique().tolist())
    sel_region = st.selectbox("Región Geográfica", all_regions, index=0)

    all_verdicts = ["Todos"] + sorted(val_df_active["actionable_verdict"].unique().tolist())
    sel_verdict = st.selectbox("Veredicto Cuantitativo", all_verdicts, index=0)

    all_rrg = ["Todos"] + sorted([q for q in val_df_active["rrg_quadrant"].unique().tolist() if q]) if "rrg_quadrant" in val_df_active.columns else ["Todos"]
    sel_rrg = st.selectbox("Cuadrante de Rotación RRG", all_rrg, index=0)

# Aplicar filtros al universo activo
filtered_df = val_df_active.copy()
if filter_only_watchlist and st.session_state.watchlist:
    filtered_df = filtered_df[filtered_df["ticker"].isin(st.session_state.watchlist)]
if hide_value_traps and "is_value_trap" in filtered_df.columns:
    filtered_df = filtered_df[~filtered_df["is_value_trap"]]
if sel_mcap_sb != "Todos" and "market_cap_tier" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["market_cap_tier"] == sel_mcap_sb]
if sel_cluster_sb != "Todos" and "thematic_cluster" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["thematic_cluster"] == sel_cluster_sb]
if sel_category != "Todas":
    filtered_df = filtered_df[filtered_df["category"] == sel_category]
if sel_region != "Todas":
    filtered_df = filtered_df[filtered_df["region"] == sel_region]
if sel_verdict != "Todos":
    filtered_df = filtered_df[filtered_df["actionable_verdict"] == sel_verdict]
if sel_rrg != "Todos" and "rrg_quadrant" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["rrg_quadrant"] == sel_rrg]

if filtered_df.empty:
    st.sidebar.warning("⚠️ Sin coincidencias con los filtros actuales. Mostrando universo activo.")
    filtered_df = val_df_active.copy()

# Botones de actualización de datos en vivo
st.sidebar.markdown("---")
col_b1, col_b2 = st.sidebar.columns(2)
with col_b1:
    if st.button("⚡ Macro Live", use_container_width=True):
        with st.spinner("Sincronizando telemetría macro..."):
            fetch_macro_telemetry()
            st.cache_data.clear()
            st.rerun()

with col_b2:
    if st.button("🔄 Ingesta ETL", use_container_width=True):
        with st.spinner(f"Actualizando {len(ETF_UNIVERSE)} ETFs..."):
            run_etl(max_workers=10)
            st.cache_data.clear()
            st.rerun()

render_sidebar_html(f"""
<div style="font-size: 11px; color: #64748B; text-align: center; margin-top: 14px;">
    Universo: <strong>{len(val_df_active)} ETFs {'UCITS' if eu_filter_enabled else 'Globales'}</strong> &bull; localhost:8504
</div>
""")


# -----------------------------------------------------------------------------
# 6. CINTA DE COMANDO Y ESTADO DEL TERMINAL (MINIMALISTA, 32PX)
# -----------------------------------------------------------------------------
us10y_val = float(macro_telemetry.get("us10y_yield_pct", 4.15))
slope_val = float(macro_telemetry.get("yield_curve_slope_bps", -20.0))
vix_val = float(macro_telemetry.get("vix", 15.6))
cycle_reg = str(macro_telemetry.get("macro_cycle_regime", "Expansión Saludable"))
eur_val = float(macro_telemetry.get("eur_usd", 1.085))

render_html(f"""
<div style="display:flex; justify-content:space-between; align-items:center; padding:7px 16px; background:rgba(34,41,52,0.92); border:1px solid rgba(255,255,255,0.11); border-radius:10px; margin-bottom:12px; font-size:11.5px;">
    <div style="display:flex; align-items:center; gap:10px;">
        <span class="pulse-dot"></span>
        <strong style="color:#FFFFFF; letter-spacing:0.04em; font-family:'JetBrains Mono',monospace; font-size:12px;">QUANT TERMINAL</strong>
        <span style="color:#475569;">|</span>
        <span style="color:#00E676; font-weight:700;">{len(val_df_active)} ETFs {'UCITS' if eu_filter_enabled else 'Globales'}</span>
        <span style="color:#475569;">|</span>
        <span style="color:#94A3B8;">Ciclo: <strong style="color:#00E5FF;">{cycle_reg}</strong></span>
    </div>
    <div style="display:flex; align-items:center; gap:14px; font-family:'JetBrains Mono',monospace;">
        <span>10Y UST: <strong style="color:#38BDF8;">{us10y_val:.2f}%</strong></span>
        <span>VIX: <strong style="color:#FFC400;">{vix_val:.1f}</strong></span>
        <span>EUR/USD: <strong style="color:#CBD5E1;">{eur_val:.3f}</strong></span>
        <span>Capital: <strong style="color:#00E676;">{user_capital:,.0f} {cur_sym}</strong></span>
    </div>
</div>
""")

# -----------------------------------------------------------------------------
# 6B. BARRA DIRECTA DE NORMATIVA EUROPEA (UCITS) & COTIZACIÓN DE BRÓKER EN 1 CLIC
# -----------------------------------------------------------------------------
def _on_top_ucits_change():
    if st.session_state.get("top_ucits_seg"):
        st.session_state["ucits_reg_mode"] = st.session_state["top_ucits_seg"]

def _on_top_quote_change():
    if st.session_state.get("top_quote_seg"):
        st.session_state["broker_quote_mode"] = st.session_state["top_quote_seg"]

col_ucits_bar, col_quote_bar = st.columns([2.25, 1.75])
with col_ucits_bar:
    st.segmented_control(
        "🇪🇺 Filtro Normativa Europea (UCITS):",
        options=UCITS_FILTER_OPTIONS,
        default=st.session_state["ucits_reg_mode"],
        key="top_ucits_seg",
        on_change=_on_top_ucits_change,
        label_visibility="collapsed"
    )
with col_quote_bar:
    st.segmented_control(
        "📈 Modo Cotización Bróker:",
        options=BROKER_QUOTE_OPTIONS,
        default=st.session_state["broker_quote_mode"],
        key="top_quote_seg",
        on_change=_on_top_quote_change,
        label_visibility="collapsed"
    )

# -----------------------------------------------------------------------------
# 7. BUSCADOR INTELIGENTE UNIVERSAL MULTI-TOKEN (BILINGÜE Y DIFUSO)
# -----------------------------------------------------------------------------
col_srch1, col_srch2 = st.columns([3.4, 0.6])
with col_srch1:
    user_search_input = st.text_input(
        "Buscador Inteligente Universal",
        value=st.session_state.get("global_search_input", ""),
        placeholder="🔍 Buscador Inteligente: escribe ticker, temática, sector o país (ej: SMH, chips, semicondutor, espana, ibex, salud, clean energy, uranio, dax)...",
        label_visibility="collapsed",
        key="main_search_box"
    )
    if user_search_input != st.session_state.get("global_search_input", ""):
        st.session_state["global_search_input"] = user_search_input
        st.rerun()

with col_srch2:
    if st.button("🧹 Limpiar", use_container_width=True):
        st.session_state["global_search_input"] = ""
        st.session_state["main_search_box"] = ""
        st.rerun()

active_search_query = st.session_state.get("global_search_input", "").strip()
if active_search_query:
    matched_search_df = smart_search_indices(val_df_active, active_search_query)
    n_search_hits = len(matched_search_df)

    eu_filter_hint = ""
    if eu_filter_enabled:
        full_matches = smart_search_indices(val_df, active_search_query)
        us_matches = [t for t in full_matches["ticker"].tolist() if t not in val_df_active["ticker"].values]
        if us_matches:
            eu_filter_hint = f" &bull; <span style='color:#FFC400;'>({len(us_matches)} disponibles desactivando el filtro europeo)</span>"

    render_html(f"""
    <div class="neo-card-sm" style="background: rgba(0, 229, 255, 0.08); border: 1px solid rgba(0, 229, 255, 0.3); margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
        <span style="font-size: 13px; font-weight: 700; color: #00E5FF;">
            ⚡ Búsqueda Inteligente: {n_search_hits} activos {'UCITS ' if eu_filter_enabled else ''}encontrados para "{active_search_query}"{eu_filter_hint}
        </span>
        <span style="font-size: 11px; color: #94A3B8;">
            Haz clic en cualquier activo para sincronizar el análisis en Radiografía 360°
        </span>
    </div>
    """)
    if n_search_hits > 0:
        pills_show = matched_search_df.head(8)
        pill_labels = [f"{r['ticker']} ({'+' if float(r.get('upside_pct', 0))>=0 else ''}{float(r.get('upside_pct', 0)):.0f}%)" for _, r in pills_show.iterrows()]
        sel_srch_p = st.pills("Resultados de búsqueda:", pill_labels, key="pills_search_direct", label_visibility="collapsed")
        if sel_srch_p:
            jump_ticker = sel_srch_p.split()[0]
            jump_to_radiografia_360(jump_ticker, switch_tab=True)

# -----------------------------------------------------------------------------
# 8. LAS 5 PESTAÑAS INSTITUCIONALES DE DECISIÓN
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# 8. NAVEGACIÓN INSTITUCIONAL DE ALTA FLUIDEZ (ROUTING CONDICIONAL SUB-100MS)
# -----------------------------------------------------------------------------
MAIN_TABS = [
    "📊 Radar & Screener",
    "🎯 Radiografía 360°",
    "💼 Cartera & Órdenes",
    "⚖️ Comparador",
    "⚡ Stress Test"
]

if "pending_nav_tab" in st.session_state:
    st.session_state["main_nav_segmented"] = st.session_state.pop("pending_nav_tab")

if "main_nav_segmented" not in st.session_state or st.session_state["main_nav_segmented"] not in MAIN_TABS:
    st.session_state["main_nav_segmented"] = MAIN_TABS[0]

active_tab = st.segmented_control(
    "Navegación Principal",
    options=MAIN_TABS,
    key="main_nav_segmented",
    label_visibility="collapsed"
)

if not active_tab:
    active_tab = st.session_state["main_nav_segmented"]

# =============================================================================
# TAB 1: RADAR & SCREENER
# =============================================================================
if active_tab == "📊 Radar & Screener":
    # Selector Rápido de Capitalización (Large / Mid / Small / Micro Cap) en 1 Clic
    mcap_order = [
        "🌐 Todos los Tamaños",
        "🏛️ Large & Mega Cap",
        "📐 Mid Cap",
        "🔬 Small Cap",
        "🧬 Micro Cap",
        "💵 Renta Fija & Materias Primas"
    ]
    avail_mcaps = set(val_df_active["market_cap_tier"].unique().tolist()) if "market_cap_tier" in val_df_active.columns else set()
    mcap_lens_options = ["🌐 Todos los Tamaños"] + [m for m in mcap_order[1:] if m in avail_mcaps]
    if "t1_mcap_lens" not in st.session_state or st.session_state["t1_mcap_lens"] not in mcap_lens_options:
        st.session_state["t1_mcap_lens"] = "🌐 Todos los Tamaños"

    sel_mcap_lens = st.pills(
        "Capitalización (Market Cap):",
        options=mcap_lens_options,
        default=st.session_state["t1_mcap_lens"],
        key="t1_mcap_lens_pills",
        label_visibility="collapsed"
    )
    if not sel_mcap_lens:
        sel_mcap_lens = "🌐 Todos los Tamaños"
    st.session_state["t1_mcap_lens"] = sel_mcap_lens

    base_lens_df = val_df_active.copy()
    if sel_mcap_lens != "🌐 Todos los Tamaños" and "market_cap_tier" in base_lens_df.columns:
        base_lens_df = base_lens_df[base_lens_df["market_cap_tier"] == sel_mcap_lens].copy()
        filtered_df = filtered_df[filtered_df["market_cap_tier"] == sel_mcap_lens].copy()
        if filtered_df.empty:
            filtered_df = base_lens_df.copy()

    # Selector Rápido de Lente Sectorial, Temática y Geográfica en 1 Clic
    cluster_lens_options = ["🌐 Todo el Universo"] + (sorted(base_lens_df["thematic_cluster"].unique().tolist()) if "thematic_cluster" in base_lens_df.columns else [])
    if "t1_cluster_lens" not in st.session_state or st.session_state["t1_cluster_lens"] not in cluster_lens_options:
        st.session_state["t1_cluster_lens"] = "🌐 Todo el Universo"

    sel_cluster_lens = st.pills(
        "Lente Sectorial / Geográfica:",
        options=cluster_lens_options,
        default=st.session_state["t1_cluster_lens"],
        key="t1_cluster_lens_pills",
        label_visibility="collapsed"
    )
    if not sel_cluster_lens:
        sel_cluster_lens = "🌐 Todo el Universo"
    st.session_state["t1_cluster_lens"] = sel_cluster_lens

    if sel_cluster_lens != "🌐 Todo el Universo" and "thematic_cluster" in base_lens_df.columns:
        lens_df = base_lens_df[base_lens_df["thematic_cluster"] == sel_cluster_lens].copy()
        filtered_df = filtered_df[filtered_df["thematic_cluster"] == sel_cluster_lens].copy()
        if filtered_df.empty:
            filtered_df = lens_df.copy()
    else:
        lens_df = base_lens_df.copy()

    # 4 Módulos Macro Ejecutivos Reactivos al Sector / Universo Seleccionado
    n_analyzed = len(val_df)
    n_filtered = len(lens_df)
    med_upside_global = float(lens_df["upside_pct"].median()) if not lens_df.empty else 0.0
    med_fwd_pe = float(lens_df["forward_pe"].median()) if not lens_df.empty else 18.0
    med_fair_pe = float(lens_df["fair_pe"].median()) if not lens_df.empty else 18.0

    buy_zone_mask = (lens_df["actionable_verdict"].isin(["🟢 COMPRA CONVICCIÓN", "🔵 ACUMULAR EN SOPORTE"]))
    pct_buy_zone = (buy_zone_mask.sum() / max(n_filtered, 1)) * 100.0

    top_conviction_series = lens_df[~lens_df["is_value_trap"] & (lens_df["actionable_verdict"] == "🟢 COMPRA CONVICCIÓN")].sort_values("upside_pct", ascending=False)
    if top_conviction_series.empty:
        top_conviction_series = lens_df[~lens_df["is_value_trap"]].sort_values("upside_pct", ascending=False)
    top_conviction_ticker = top_conviction_series.iloc[0]["ticker"] if not top_conviction_series.empty else "RSP"
    top_conviction_upside = top_conviction_series.iloc[0]["upside_pct"] if not top_conviction_series.empty else 18.5
    traps_count = int(lens_df["is_value_trap"].sum())

    ups_col = "#00E676" if med_upside_global >= 0 else "#FF2A6D"
    ups_sgn = "+" if med_upside_global >= 0 else ""
    lens_short_lbl = sel_cluster_lens if sel_cluster_lens == "🌐 Todo el Universo" else sel_cluster_lens.split(",")[0]

    k1 = build_neo_kpi_card(f"Cobertura ({lens_short_lbl[:18]})", f"{n_filtered} ETFs", f"{pct_buy_zone:.1f}% en Zona de Compra", "#00E5FF", "🌐", (n_filtered / max(1, n_analyzed)) * 100.0)
    k2 = build_neo_kpi_card("Mediana Valoración", f"{ups_sgn}{med_upside_global:.1f}%", f"Fwd P/E {med_fwd_pe:.1f}x vs Fair {med_fair_pe:.1f}x", ups_col, "📈", 50.0 + med_upside_global * 2.5)
    k3 = build_neo_kpi_card("Top Convicción", f"{top_conviction_ticker}", f"{top_conviction_upside:+.1f}% Descuento Fundamental", "#00E676", "🏆", 88.0)
    k4 = build_neo_kpi_card("Riesgo & Trampas", f"{traps_count} Activos", "Descartados por ROE < Coste Capital", "#FF6D00", "⚠️", min(100.0, traps_count * 10.0))

    render_html(f"""
    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px;">
        {k1}{k2}{k3}{k4}
    </div>
    """)

    # Sub-vistas optimizadas en Tab 1
    t1_sub_options = [
        "🎯 Ideas Clave & Screener",
        "🏛️ Matriz Sectorial & Países",
        "🏅 Cualidades & Moat",
        "🗺️ Mapas RRG",
        "🧭 Cockpit Dividido"
    ]
    if "t1_sub_view_seg" not in st.session_state or st.session_state["t1_sub_view_seg"] not in t1_sub_options:
        st.session_state["t1_sub_view_seg"] = t1_sub_options[0]

    t1_active_view = st.segmented_control(
        "Sub-Vista Mercado",
        options=t1_sub_options,
        key="t1_sub_view_seg",
        label_visibility="collapsed"
    )
    if not t1_active_view:
        t1_active_view = st.session_state["t1_sub_view_seg"]

    # Definición transversal de screener_df para todas las sub-vistas de Tab 1
    screener_df = filtered_df.copy()
    if active_search_query:
        screener_df = smart_search_indices(screener_df, active_search_query)

    if t1_active_view == "🎯 Ideas Clave & Screener":
        # Módulo Visual Directo: Showcase de Oportunidades Clave
        r_ctrl1, r_ctrl2 = st.columns([2.6, 1.4])
        with r_ctrl1:
            all_cats_hl = ["Todas las Regiones / Categorías"] + sorted(lens_df["region"].unique().tolist()) + [f"Cat: {c}" for c in sorted(lens_df["category"].unique().tolist())]
            sel_hl_cat = st.selectbox("📂 Sub-Filtro Regional / Categoría:", all_cats_hl, index=0, key="hl_cat_filter", label_visibility="collapsed")
        with r_ctrl2:
            top_n_hl = st.segmented_control("Activos por Columna:", options=[6, 8, 10, 12], default=8, key="hl_top_n_seg", label_visibility="collapsed")
            if not top_n_hl:
                top_n_hl = 8

        if sel_hl_cat.startswith("Cat: "):
            df_hl = lens_df[lens_df["category"] == sel_hl_cat.replace("Cat: ", "")].copy()
        elif sel_hl_cat != "Todas las Regiones / Categorías":
            df_hl = lens_df[lens_df["region"] == sel_hl_cat].copy()
        else:
            df_hl = lens_df.copy()

        col_act1, col_act2, col_act3 = st.columns(3)

        with col_act1:
            st.markdown(f"<div style='font-size:12.5px; font-weight:800; color:#FFFFFF; margin-bottom:5px; display:flex; justify-content:space-between; align-items:center;'><span>🟢 Top {top_n_hl} Compras Convicción</span><span style='font-size:10px; color:#00E676; font-weight:700;'>DESCUENTO + CALIDAD</span></div>", unsafe_allow_html=True)
            top_discount = df_hl[~df_hl["is_value_trap"] & (df_hl["actionable_verdict"] == "🟢 COMPRA CONVICCIÓN")].sort_values("upside_pct", ascending=False).head(top_n_hl)
            if top_discount.empty:
                top_discount = df_hl[~df_hl["is_value_trap"]].sort_values("upside_pct", ascending=False).head(top_n_hl)
            p_sel1 = st.pills("Acceso C1", top_discount["ticker"].tolist(), key="pills_act_c1", label_visibility="collapsed")
            if p_sel1:
                jump_to_radiografia_360(p_sel1, switch_tab=True)
            for _, r in top_discount.iterrows():
                c_card, c_act = st.columns([0.84, 0.16])
                with c_card:
                    render_html(build_idea_visual_card(r, cur_rate, cur_sym, mode="buy"))
                with c_act:
                    st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
                    if st.button("➔", key=f"btn_jump_c1_{r['ticker']}", help=f"Abrir {r['ticker']} en Radiografía 360°", use_container_width=True):
                        jump_to_radiografia_360(r["ticker"], switch_tab=True)

        with col_act2:
            st.markdown(f"<div style='font-size:12.5px; font-weight:800; color:#FFFFFF; margin-bottom:5px; display:flex; justify-content:space-between; align-items:center;'><span>💰 Top {top_n_hl} Dividendos Seguros</span><span style='font-size:10px; color:#FFD700; font-weight:700;'>ARISTÓCRATAS CASH</span></div>", unsafe_allow_html=True)
            top_div = df_hl[~df_hl["is_value_trap"] & (df_hl["upside_pct"] >= 0.0)].sort_values("dividend_yield", ascending=False).head(top_n_hl)
            if top_div.empty:
                top_div = df_hl[~df_hl["is_value_trap"]].sort_values("dividend_yield", ascending=False).head(top_n_hl)
            p_sel2 = st.pills("Acceso C2", top_div["ticker"].tolist(), key="pills_act_c2", label_visibility="collapsed")
            if p_sel2:
                jump_to_radiografia_360(p_sel2, switch_tab=True)
            for _, r in top_div.iterrows():
                c_card, c_act = st.columns([0.84, 0.16])
                with c_card:
                    render_html(build_idea_visual_card(r, cur_rate, cur_sym, mode="dividend"))
                with c_act:
                    st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
                    if st.button("➔", key=f"btn_jump_c2_{r['ticker']}", help=f"Abrir {r['ticker']} en Radiografía 360°", use_container_width=True):
                        jump_to_radiografia_360(r["ticker"], switch_tab=True)

        with col_act3:
            st.markdown(f"<div style='font-size:12.5px; font-weight:800; color:#FFFFFF; margin-bottom:5px; display:flex; justify-content:space-between; align-items:center;'><span>⚠️ Top {top_n_hl} Sobrevalorados</span><span style='font-size:10px; color:#FF2A6D; font-weight:700;'>RIESGO / TRAMPAS</span></div>", unsafe_allow_html=True)
            hl_traps = df_hl[df_hl["is_value_trap"]]
            if len(hl_traps) > 0:
                top_avoid = hl_traps.head(top_n_hl)
            else:
                top_avoid = df_hl.sort_values("upside_pct", ascending=True).head(top_n_hl)
            p_sel3 = st.pills("Acceso C3", top_avoid["ticker"].tolist(), key="pills_act_c3", label_visibility="collapsed")
            if p_sel3:
                jump_to_radiografia_360(p_sel3, switch_tab=True)
            for _, r in top_avoid.iterrows():
                c_card, c_act = st.columns([0.84, 0.16])
                with c_card:
                    render_html(build_idea_visual_card(r, cur_rate, cur_sym, mode="trap"))
                with c_act:
                    st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
                    if st.button("➔", key=f"btn_jump_c3_{r['ticker']}", help=f"Abrir {r['ticker']} en Radiografía 360°", use_container_width=True):
                        jump_to_radiografia_360(r["ticker"], switch_tab=True)

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:13.5px; font-weight:800; color:#FFFFFF; margin-bottom:8px;'>🔍 Screener Cuantitativo & Filtros Directos</div>", unsafe_allow_html=True)

        sc_ctrl1, sc_ctrl2 = st.columns([2.5, 1.3])
        with sc_ctrl1:
            preset_choice = st.segmented_control(
                "Estrategia Rápida:",
                options=[
                    "Todos los Activos",
                    "🟢 Compra Convicción",
                    "💎 Alta Precisión (PEGY & FCF)",
                    "🔬 Mid / Small / Micro Caps",
                    "🔵 Acumular en Soporte",
                    "🛡️ Aristócratas Dividendo",
                    "🚀 Secular Tech & Growth",
                    "🏛️ Bonos & Renta Fija",
                    "⚠️ Trampas de Valor"
                ],
                default="Todos los Activos",
                key="screener_seg_strategy"
            )
            if not preset_choice:
                preset_choice = "Todos los Activos"
        with sc_ctrl2:
            table_view_mode = st.segmented_control(
                "Nivel de Detalle:",
                options=["Vista Simplificada (12 Cols)", "Vista Auditoría Completa (26 Cols)"],
                default="Vista Simplificada (12 Cols)",
                key="screener_seg_view"
            )
            if not table_view_mode:
                table_view_mode = "Vista Simplificada (12 Cols)"

        # Filtrar según preset
        screener_df = filtered_df.copy()
        if active_search_query:
            screener_df = smart_search_indices(screener_df, active_search_query)

        if "Compra Convicción" in preset_choice:
            screener_df = screener_df[screener_df["actionable_verdict"] == "🟢 COMPRA CONVICCIÓN"]
        elif "Alta Precisión" in preset_choice:
            screener_df = screener_df[(~screener_df["is_value_trap"]) & (screener_df["pegy_ratio"] <= 1.45) & (screener_df["fcf_yield_pct"] >= 4.2) & (screener_df["bayesian_prob_undervalued_pct"] >= 55.0)]
        elif "Mid / Small / Micro" in preset_choice and "market_cap_tier" in screener_df.columns:
            screener_df = screener_df[screener_df["market_cap_tier"].isin(["📐 Mid Cap", "🔬 Small Cap", "🧬 Micro Cap"])]
        elif "Acumular" in preset_choice:
            screener_df = screener_df[screener_df["actionable_verdict"] == "🔵 ACUMULAR EN SOPORTE"]
        elif "Dividend" in preset_choice:
            screener_df = screener_df[screener_df["dividend_yield"] >= 0.025]
        elif "Bonos" in preset_choice:
            screener_df = screener_df[screener_df["category"] == "Fixed Income & Bonds"]
        elif "Secular Growth" in preset_choice:
            screener_df = screener_df[screener_df["category"] == "Tech & Thematic"]
        elif "Trampas" in preset_choice:
            screener_df = val_df_active[val_df_active["is_value_trap"]]

        show_table_df = screener_df.copy()
        if "sparkline_1y" not in show_table_df.columns:
            if "sparkline_1y_json" in show_table_df.columns:
                show_table_df["sparkline_1y"] = [
                    json.loads(x) if isinstance(x, str) else (x if isinstance(x, list) else [])
                    for x in show_table_df["sparkline_1y_json"].tolist()
                ]
            else:
                show_table_df["sparkline_1y"] = [[] for _ in range(len(show_table_df))]

        if "is_ucits_native" in show_table_df.columns and "eu_accessible" in show_table_df.columns:
            show_table_df["eu_badge"] = [
                "🏛️ UCITS Nativo" if nat else ("🇪🇺 Réplica UCITS" if eu else "🇺🇸 No UCITS")
                for nat, eu in zip(show_table_df["is_ucits_native"], show_table_df["eu_accessible"])
            ]
        elif "eu_accessible" in show_table_df.columns:
            show_table_df["eu_badge"] = show_table_df["eu_accessible"].apply(lambda x: "🇪🇺 UCITS" if x else "🇺🇸 US")
        else:
            show_table_df["eu_badge"] = "🇪🇺 UCITS"

        if "ucits_equivalent" not in show_table_df.columns:
            show_table_df["ucits_equivalent"] = ""
        if "trade_republic_symbol" not in show_table_df.columns:
            show_table_df["trade_republic_symbol"] = show_table_df["ticker"]

        for p_col in ["price", "intrinsic_value_composite", "optimal_buy_zone_low", "optimal_buy_zone_high", "target_price_12m", "stop_loss_level"]:
            if p_col in show_table_df.columns:
                show_table_df[p_col] = show_table_df[p_col] / cur_rate
        if "dividend_yield" in show_table_df.columns:
            show_table_df["dividend_yield"] = show_table_df["dividend_yield"] * 100.0

        if "Simplificada" in table_view_mode:
            display_cols = [
                "ticker", "trade_republic_symbol", "isin", "name", "market_cap_tier", "thematic_cluster", "eu_badge",
                "native_quote_display", "ucits_price_eur", "price", "sparkline_1y",
                "intrinsic_value_composite", "upside_pct", "bayesian_prob_undervalued_pct",
                "forward_pe", "fair_pe", "pegy_ratio", "fcf_yield_pct", "irr_5y_expected_pct",
                "actionable_verdict", "quant_score"
            ]
        else:
            display_cols = [
                "ticker", "trade_republic_symbol", "isin", "name", "market_cap_tier", "thematic_cluster", "eu_badge", "ucits_equivalent", "category",
                "native_quote_display", "ucits_price_eur", "price", "sparkline_1y", "intrinsic_value_composite",
                "upside_pct", "bayesian_prob_undervalued_pct", "valuation_std_error_pct", "valuation_snr",
                "forward_pe", "fair_pe", "peg_ratio", "pegy_ratio", "fcf_yield_pct", "ev_ebitda_implied", "fair_ev_ebitda",
                "total_shareholder_yield_pct", "irr_5y_expected_pct", "expected_total_return_12m_pct",
                "sector_relative_upside_pct", "eva_spread_pct", "earnings_yield_spread_bps", "valuation_z_score",
                "effective_n_holdings", "sloan_quality_grade", "pricing_power_score",
                "timing_trigger", "portfolio_role", "actionable_verdict", "rrg_quadrant",
                "optimal_buy_zone_low", "target_price_12m", "stop_loss_level",
                "risk_reward_ratio", "dividend_yield", "quant_score", "alpha_tier"
            ]
        valid_cols = [c for c in display_cols if c in show_table_df.columns]

        grid_selection = st.dataframe(
            show_table_df[valid_cols],
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "trade_republic_symbol": st.column_config.TextColumn("Ticker Bróker UE", width="small", help="Símbolo de cotización en XETRA / Trade Republic / Scalable / DeGiro"),
                "isin": st.column_config.TextColumn("Código ISIN (UCITS)", width="medium", help="ISIN exacto para buscar en Trade Republic, Scalable, MyInvestor, DeGiro o IBKR"),
                "native_quote_display": st.column_config.TextColumn("Cotización Bolsa Origen", width="small", help="Precio exacto de cotización del ticker en su bolsa primaria (NYSE/NASDAQ en $ o XETRA/Euronext en €)"),
                "ucits_price_eur": st.column_config.NumberColumn("Precio Bróker UE (€)", format="€%.2f", help="Precio exacto de cotización en euros del ETF UCITS o réplica en XETRA / Trade Republic"),
                "name": st.column_config.TextColumn("Nombre del Activo", width="medium"),
                "eu_badge": st.column_config.TextColumn("Acceso UE", width="small", help="Normativa UCITS / PRIIPs (Trade Republic, Scalable, Degiro)"),
                "ucits_equivalent": st.column_config.TextColumn("Réplica Bróker UE", width="medium", help="Ticker réplica negociable en brókeres europeos"),
                "market_cap_tier": st.column_config.TextColumn("Tamaño / Cap", width="small", help="Segmento de capitalización: Mega/Large, Mid Cap, Small Cap o Micro Cap"),
                "thematic_cluster": st.column_config.TextColumn("Cluster Sectorial / Temático", width="medium"),
                "sector_relative_upside_pct": st.column_config.NumberColumn("Alfa vs Sector (%)", format="%+.1f%%", help="Diferencial de valoración frente a la mediana de sus pares del mismo sector"),
                "category": st.column_config.TextColumn("Categoría", width="small"),
                "price": st.column_config.NumberColumn(f"Precio ({cur_sym})", format=f"{cur_sym}%.2f"),
                "sparkline_1y": st.column_config.LineChartColumn("Tendencia 1Y", width="small"),
                "intrinsic_value_composite": st.column_config.NumberColumn(f"Valor Justo ({cur_sym})", format=f"{cur_sym}%.2f"),
                "upside_pct": st.column_config.ProgressColumn("Upside (%)", min_value=-35.0, max_value=35.0, format="%.1f%%"),
                "expected_total_return_12m_pct": st.column_config.ProgressColumn("Retorno 12M (%)", min_value=-25.0, max_value=40.0, format="%.1f%%"),
                "effective_n_holdings": st.column_config.NumberColumn("N-Eff Holdings", format="%.0f", help="Número efectivo de activos sin distorsión por concentración"),
                "sloan_quality_grade": st.column_config.TextColumn("Calidad Sloan", width="small", help="Grado de devengo contable y flujos reales (ALTA/MEDIA/BAJA)"),
                "pricing_power_score": st.column_config.NumberColumn("Pricing Power", format="%.0f", help="Puntuación de poder de fijación de precios (0-100)"),
                "eva_spread_pct": st.column_config.NumberColumn("Spread EVA (%)", format="%+.2f%%", help="Spread de creación de valor económico (ROIC - ke)"),
                "timing_trigger": st.column_config.TextColumn("Disparador Técnico", width="medium"),
                "portfolio_role": st.column_config.TextColumn("Rol en Cartera", width="medium", help="Misión asignada en la arquitectura de cartera"),
                "valuation_z_score": st.column_config.NumberColumn("Z-Score", format="%+.2fσ"),
                "forward_pe": st.column_config.NumberColumn("Fwd P/E", format="%.1fx", help="Múltiplo Precio / Beneficio estimado a 12 meses"),
                "fair_pe": st.column_config.NumberColumn("Fair P/E", format="%.1fx", help="Múltiplo P/E Justo Fundamental (Gordon-Damodaran + SOTP Look-Through)"),
                "peg_ratio": st.column_config.NumberColumn("PEG", format="%.2fx", help="Forward P/E dividido por el crecimiento consenso 3-5Y de EPS"),
                "pegy_ratio": st.column_config.NumberColumn("PEGY (Lynch)", format="%.2fx", help="Ratio PEGY de Peter Lynch: P/E dividido por (Crecimiento EPS + Shareholder Yield %). <1.3x indica alta eficiencia"),
                "fcf_yield_pct": st.column_config.NumberColumn("FCF Yield", format="%.2f%%", help="Rendimiento de Flujo de Caja Libre real ajustado por calidad contable Sloan"),
                "ev_ebitda_implied": st.column_config.NumberColumn("EV/EBITDA", format="%.1fx", help="Múltiplo EV/EBITDA implícito"),
                "fair_ev_ebitda": st.column_config.NumberColumn("Fair EV/EBITDA", format="%.1fx", help="Múltiplo EV/EBITDA justo fundamental según ROIC y WACC"),
                "total_shareholder_yield_pct": st.column_config.NumberColumn("Total Yield", format="%.2f%%", help="Dividend Yield + Buyback Yield neto"),
                "irr_5y_expected_pct": st.column_config.NumberColumn("TIR 5Y (%)", format="%+.1f%%", help="Tasa Interna de Retorno anualizada esperada a 5 años (CAGR fundamental + convergencia de múltiplo)"),
                "bayesian_prob_undervalued_pct": st.column_config.ProgressColumn("Prob. Infraval.", min_value=0.0, max_value=100.0, format="%.1f%%", help="Probabilidad analítica bayesiana P(Valor Intrínseco > Precio) bajo distribución t-Student"),
                "valuation_std_error_pct": st.column_config.NumberColumn("Error Est. (±%)", format="±%.1f%%", help="Error estándar inter-modelo sobre los 7 pilares de valoración"),
                "valuation_snr": st.column_config.NumberColumn("Ratio SNR", format="%.2fx", help="Ratio Señal/Ruido de valoración (|Upside| / Error Estándar). >=2.0x es estadísticamente significativo"),
                "earnings_yield_spread_bps": st.column_config.NumberColumn("Spread Fed (bps)", format="%+.0f bps", help="Diferencial de Earnings Yield sobre el bono soberano a 10 años"),
                "actionable_verdict": st.column_config.TextColumn("Veredicto Mesa", width="medium"),
                "rrg_quadrant": st.column_config.TextColumn("Rotación RRG", width="medium"),
                "optimal_buy_zone_low": st.column_config.NumberColumn(f"Soporte Compra", format=f"{cur_sym}%.2f"),
                "target_price_12m": st.column_config.NumberColumn(f"Target 12M", format=f"{cur_sym}%.2f"),
                "stop_loss_level": st.column_config.NumberColumn(f"Stop Loss", format=f"{cur_sym}%.2f"),
                "risk_reward_ratio": st.column_config.NumberColumn("Ratio R/B", format="%.2fx"),
                "dividend_yield": st.column_config.NumberColumn("Div. Yield", format="%.2f%%"),
                "quant_score": st.column_config.ProgressColumn("Quant Score", min_value=0.0, max_value=100.0, format="%.1f"),
                "alpha_tier": st.column_config.TextColumn("Tier", width="small")
            }
        )

        if grid_selection and grid_selection.get("selection") and grid_selection["selection"].get("rows"):
            clicked_idx = grid_selection["selection"]["rows"][0]
            if clicked_idx < len(show_table_df):
                picked_ticker = show_table_df.iloc[clicked_idx]["ticker"]
                st.session_state["selected_ticker"] = picked_ticker
                st.session_state["tab2_smart_selector"] = picked_ticker
                col_sel_msg, col_sel_btn = st.columns([2.6, 1.4])
                with col_sel_msg:
                    render_html(f"""
                    <div class="neo-card-sm" style="border-left: 3px solid #00E676; display: flex; align-items: center; justify-content: space-between;">
                        <span style="color: #FFFFFF; font-size: 13px;">
                            🎯 Activo seleccionado en la tabla: <strong class="neo-mono" style="color: #00E676; font-size: 14px;">{picked_ticker}</strong>
                        </span>
                    </div>
                    """)
                with col_sel_btn:
                    if st.button(f"🔍 Inspeccionar {picked_ticker} en Radiografía 360°", key=f"btn_grid_jump_{picked_ticker}", use_container_width=True):
                        jump_to_radiografia_360(picked_ticker, switch_tab=True)

        # Botones de Exportación para Plataformas y CSV
        col_exp_a, col_exp_b, col_exp_c = st.columns(3)
        with col_exp_a:
            csv_bytes = show_table_df[valid_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Exportar Screener a CSV",
                data=csv_bytes,
                file_name=f"screener_desk_{cur_code}_{datetime.datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_exp_b:
            tv_export_str = export_tickers_for_platforms(show_table_df["ticker"].tolist(), format_type="tradingview")
            st.download_button(
                label="📥 Watchlist TradingView (.txt)",
                data=tv_export_str.encode("utf-8"),
                file_name=f"watchlist_tradingview_{datetime.datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        with col_exp_c:
            ibkr_export_str = export_tickers_for_platforms(show_table_df["ticker"].tolist(), format_type="ibkr")
            st.download_button(
                label="📥 Cesta Interactive Brokers (.csv)",
                data=ibkr_export_str.encode("utf-8"),
                file_name=f"basket_ibkr_{datetime.datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True
            )

    # -------------------------------------------------------------------------
    # SUB-TAB 1.2: EXPLORADOR DE ÍNDICES POR CUALIDADES (MARGEN, SEGURIDAD, CALIDAD)
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # SUB-VISTA: MATRIZ SECTORIAL, TEMÁTICA Y DE PAÍSES (ASIGNACIÓN TÁCTICA OW/MW/UW)
    # -------------------------------------------------------------------------
    elif t1_active_view == "🏛️ Matriz Sectorial & Países":
        st.markdown("#### 🏛️ Matriz de Inteligencia Sectorial, Temática y Geográfica (13 Clusters Institucionales)")
        st.caption("Radiografía comparativa de múltiplos, creación de valor (ROE vs Coste de Capital), descuento fundamental y selección automática del Top Pick #1 de cada sector y región.")

        engine_sec = IndexValuationEngine(rf_rate=param_rf, target_erp=param_erp, base_terminal_growth=param_g, crp_multiplier=param_crp_mult)
        sec_matrix_df = engine_sec.compute_sector_intelligence_matrix(val_df_active)

        if not sec_matrix_df.empty:
            # Grid de 3 columnas con Tarjetas Tácticas para cada uno de los 13 Clusters Sectoriales
            sec_cols = st.columns(3)
            for idx_s, s_row in sec_matrix_df.iterrows():
                c_slot = sec_cols[idx_s % 3]
                s_name = s_row["thematic_cluster"]
                s_verdict = s_row["sector_verdict"]
                s_up = s_row["median_upside_pct"]
                s_fpe = s_row["median_fwd_pe"]
                s_fair = s_row["median_fair_pe"]
                s_roe = s_row["median_roe_pct"]
                s_eva = s_row["median_eva_spread_pct"]
                s_div = s_row["median_div_yield_pct"]
                s_top_t = s_row["top_pick_ticker"]
                s_top_n = s_row["top_pick_name"][:24]
                s_top_up = s_row["top_pick_upside"]
                s_top_qs = s_row["top_pick_quant_score"]
                s_score = s_row["sector_alloc_score"]

                if "SOBREPONDERAR" in s_verdict:
                    v_col = "#00E676"
                    v_bg = "rgba(0, 230, 118, 0.12)"
                elif "INFRAPONDERAR" in s_verdict:
                    v_col = "#FF2A6D"
                    v_bg = "rgba(255, 42, 109, 0.12)"
                else:
                    v_col = "#00E5FF"
                    v_bg = "rgba(0, 229, 255, 0.12)"

                up_col = "#00E676" if s_up >= 0 else "#FF2A6D"
                eva_col = "#00E676" if s_eva >= 0 else "#FFC400"

                with c_slot:
                    render_html(f"""
                    <div class="neo-card-sm" style="padding: 13px 15px; margin-bottom: 6px; border-left: 3px solid {v_col};">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px;">
                            <span style="font-size:13px; font-weight:800; color:#FFFFFF;">{s_name}</span>
                            <span style="background:{v_bg}; color:{v_col}; border:1px solid {v_col}; padding:2px 6px; border-radius:5px; font-size:9.5px; font-weight:800;">{s_verdict.split('(')[0].strip()}</span>
                        </div>
                        <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:6px; background:rgba(15,20,28,0.55); padding:7px 9px; border-radius:7px; margin-bottom:8px; font-size:10.5px;">
                            <div>
                                <div style="color:#94A3B8; font-size:9.5px;">Upside Mediano</div>
                                <div class="neo-mono" style="color:{up_col}; font-weight:800; font-size:13px;">{s_up:+.1f}%</div>
                            </div>
                            <div>
                                <div style="color:#94A3B8; font-size:9.5px;">Fwd vs Fair P/E</div>
                                <div class="neo-mono" style="color:#E2E8F0; font-weight:700;">{s_fpe:.1f}x <span style="color:#64748B;">/ {s_fair:.1f}x</span></div>
                            </div>
                            <div>
                                <div style="color:#94A3B8; font-size:9.5px;">ROE / Div Yield</div>
                                <div class="neo-mono" style="color:{eva_col}; font-weight:700;">{s_roe:.1f}% <span style="color:#FFD700;">· {s_div:.1f}%</span></div>
                            </div>
                        </div>
                        <div style="display:flex; justify-content:space-between; align-items:center; font-size:11px; color:#CBD5E1;">
                            <span>🏆 Top Pick: <strong class="neo-mono" style="color:#00E5FF;">{s_top_t}</strong> ({s_top_n})</span>
                            <span class="neo-mono" style="color:#00E676; font-weight:800;">{s_top_up:+.1f}% · QS {s_top_qs:.0f}</span>
                        </div>
                    </div>
                    """)
                    b_c1, b_c2 = st.columns(2)
                    with b_c1:
                        if st.button(f"🔍 Filtrar {s_name.split()[0]}", key=f"btn_lens_sec_{idx_s}", use_container_width=True):
                            st.session_state["t1_cluster_lens"] = s_name
                            st.session_state["t1_sub_view_seg"] = "🎯 Ideas Clave & Screener"
                            st.rerun()
                    with b_c2:
                        if st.button(f"🎯 Abrir {s_top_t} en 360°", key=f"btn_top_sec_{idx_s}_{s_top_t}", use_container_width=True):
                            jump_to_radiografia_360(s_top_t, switch_tab=True)

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            col_sm_chart, col_sm_tbl = st.columns([1.2, 1.3])
            with col_sm_chart:
                st.markdown("##### 📊 Mapa de Valoración vs Creación de Valor (EVA Spread) por Sector")
                sec_fig = px.scatter(
                    sec_matrix_df,
                    x="median_eva_spread_pct",
                    y="median_upside_pct",
                    size="n_assets",
                    color="sector_alloc_score",
                    text="thematic_cluster",
                    color_continuous_scale=[[0.0, "#FF2A6D"], [0.5, "#FFC400"], [1.0, "#00E676"]],
                    labels={
                        "median_eva_spread_pct": "Spread de Creación de Valor Mediano: ROE - Ke (%)",
                        "median_upside_pct": "Potencial Fundamental Mediano: Upside (%)",
                        "sector_alloc_score": "Convicción"
                    }
                )
                sec_fig.add_hline(y=0.0, line_dash="dash", line_color="rgba(255,255,255,0.28)")
                sec_fig.add_vline(x=0.0, line_dash="dash", line_color="rgba(255,255,255,0.28)")
                sec_fig.update_traces(textposition="top center", textfont=dict(size=10, color="#FFFFFF"))
                sec_fig.update_layout(
                    height=430,
                    margin=dict(t=20, l=15, r=15, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(34,39,48,0.55)",
                    font=dict(color="#FFFFFF"),
                    coloraxis_showscale=False
                )
                render_plotly_chart(sec_fig, use_container_width=True)

            with col_sm_tbl:
                st.markdown("##### 📋 Tabla Institucional de Asignación Sectorial")
                st.dataframe(
                    sec_matrix_df[[
                        "thematic_cluster", "n_assets", "sector_verdict", "median_upside_pct",
                        "median_fwd_pe", "median_fair_pe", "median_roe_pct", "median_div_yield_pct",
                        "top_pick_ticker", "top_pick_upside", "mean_quant_score"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                    height=430,
                    column_config={
                        "thematic_cluster": st.column_config.TextColumn("Cluster Sectorial / Geográfico", width="medium"),
                        "n_assets": st.column_config.NumberColumn("Nº ETFs", format="%d"),
                        "sector_verdict": st.column_config.TextColumn("Recomendación Táctica", width="medium"),
                        "median_upside_pct": st.column_config.NumberColumn("Upside Med (%)", format="%+.1f%%"),
                        "median_fwd_pe": st.column_config.NumberColumn("Fwd P/E", format="%.1fx"),
                        "median_fair_pe": st.column_config.NumberColumn("Fair P/E", format="%.1fx"),
                        "median_roe_pct": st.column_config.NumberColumn("ROE (%)", format="%.1f%%"),
                        "median_div_yield_pct": st.column_config.NumberColumn("Yield (%)", format="%.2f%%"),
                        "top_pick_ticker": st.column_config.TextColumn("Top Pick #1"),
                        "top_pick_upside": st.column_config.NumberColumn("Upside Pick", format="%+.1f%%"),
                        "mean_quant_score": st.column_config.NumberColumn("Quant Score", format="%.1f")
                    }
                )

    elif t1_active_view == "🏅 Cualidades & Moat":
        render_html("""
        <div class="neo-card-sm" style="margin-bottom: 14px; border-left: 3px solid #00E5FF; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
            <div>
                <div style="font-size: 14px; font-weight: 800; color: #FFFFFF;">🏅 Explorador & Ranking Multi-Cualidad de Todos los Índices</div>
                <div style="font-size: 12px; color: #CBD5E1;">Filtra y ordena la totalidad del universo activo combinando <strong style="color:#00E676;">Margen de Seguridad</strong>, <strong style="color:#00E5FF;">Seguridad / Baja Volatilidad</strong>, <strong style="color:#B388FF;">Calidad de Beneficios</strong>, <strong style="color:#FFC400;">Pricing Power</strong> y <strong style="color:#FFD700;">Dividendos</strong>.</div>
            </div>
        </div>
        """)

        # 1. Controles Superiores: Perfil Rápido de Cualidades + Criterio de Ordenación + Sentido
        col_q_prof, col_q_sort, col_q_dir = st.columns([1.45, 1.45, 0.8])
        with col_q_prof:
            quality_profile_preset = st.selectbox(
                "⚡ Perfil Rápido de Cualidades:",
                [
                    "Todos los Índices (Personalizado con Deslizadores)",
                    "🛡️ Máxima Seguridad + Margen Positivo (Upside > 0% & Seguridad >= 55)",
                    "🎯 Alto Margen de Seguridad / Descuento Profundo (Upside >= 10% & R/B >= 1.8x)",
                    "💎 Élite de Calidad & Creación de Valor (Calidad >= 60 & Spread EVA > 0%)",
                    "🏰 Fortaleza Anti-Inflación (Pricing Power >= 65 & Calidad Sloan Alta/Media)",
                    "💰 Rentas Seguras por Dividendo (Dividendo >= 2.5% & Sin Trampas de Valor)",
                    "🌐 Máxima Diversificación Estructural (Holdings Efectivos N-Eff >= 35)"
                ],
                index=0,
                key="qual_explorer_profile"
            )

        sort_criteria_map = {
            "🛡️ Margen de Seguridad / Descuento (Upside %)": "upside_pct",
            "🔒 Nivel de Seguridad & Baja Volatilidad (0-100)": "factor_lowvol",
            "💎 Calidad Fundamental del Negocio (0-100)": "factor_quality",
            "🏰 Poder de Fijación de Precios / Moat (0-100)": "pricing_power_score",
            "📈 Creación de Valor Económico (Spread EVA %)": "eva_spread_pct",
            "⚖️ Asimetría Riesgo / Beneficio (Ratio R/B)": "risk_reward_ratio",
            "🛡️ Ratio Sortino (Retorno Ajustado a Caídas)": "sortino_1y",
            "💰 Rentabilidad por Dividendo Anual (%)": "dividend_yield",
            "🌐 Diversificación Real (Holdings Efectivos N-Eff)": "effective_n_holdings",
            "🏆 Puntuación Cuantitativa Global (Quant Score 0-100)": "quant_score",
            "🚀 Retorno Total Esperado a 12M (%)": "expected_total_return_12m_pct"
        }

        with col_q_sort:
            selected_sort_label = st.selectbox(
                "📊 Ordenar lista de índices por cualidad:",
                list(sort_criteria_map.keys()),
                index=0,
                key="qual_explorer_sort_col"
            )
            sort_col_name = sort_criteria_map[selected_sort_label]

        with col_q_dir:
            sort_dir_choice = st.radio(
                "Sentido de ordenación:",
                ["Mayor a Menor", "Menor a Mayor"],
                index=0,
                horizontal=True,
                key="qual_explorer_sort_dir"
            )
            is_ascending = (sort_dir_choice == "Menor a Mayor")

        # 2. Panel de Deslizadores de Umbrales Mínimos por Cualidad
        with st.expander("🎛️ Ajustar Umbrales Mínimos de Cualidades (Margen, Seguridad, Calidad, Pricing Power, R/B y Diversificación)", expanded=True):
            q_sl1, q_sl2, q_sl3, q_sl4, q_sl5, q_sl6 = st.columns(6)
            with q_sl1:
                min_margin_upside = st.slider(
                    "🛡️ Margen Mín. (%)",
                    min_value=-45.0,
                    max_value=25.0,
                    value=-45.0,
                    step=2.5,
                    help="Filtra índices con un Margen de Seguridad / Upside Intrínseco igual o superior a este umbral.",
                    key="sl_q_margin"
                )
            with q_sl2:
                min_safety_score = st.slider(
                    "🔒 Seguridad Mín. (0-100)",
                    min_value=0,
                    max_value=85,
                    value=0,
                    step=5,
                    help="Puntuación de Seguridad y Baja Volatilidad (0-100).",
                    key="sl_q_safety"
                )
            with q_sl3:
                min_quality_score = st.slider(
                    "💎 Calidad Mín. (0-100)",
                    min_value=0,
                    max_value=85,
                    value=0,
                    step=5,
                    help="Puntuación de Calidad de Beneficios, ROE y Solvencia (0-100).",
                    key="sl_q_quality"
                )
            with q_sl4:
                min_pp_score = st.slider(
                    "🏰 Pricing Power Mín.",
                    min_value=0,
                    max_value=85,
                    value=0,
                    step=5,
                    help="Capacidad de trasladar inflación a precios y proteger márgenes (0-100).",
                    key="sl_q_pp"
                )
            with q_sl5:
                min_rb_ratio = st.slider(
                    "⚖️ Ratio R/B Mín.",
                    min_value=0.0,
                    max_value=3.5,
                    value=0.0,
                    step=0.25,
                    help="Relación entre potencial alcista hacia valor justo y distancia al Stop-Loss.",
                    key="sl_q_rb"
                )
            with q_sl6:
                min_neff_holdings = st.slider(
                    "🌐 N-Eff Mín. (Empresas)",
                    min_value=1,
                    max_value=80,
                    value=1,
                    step=5,
                    help="Número efectivo de compañías subyacentes reales (evita concentración extrema en megacaps).",
                    key="sl_q_neff"
                )

        # Aplicar filtros de cualidades sobre el universo activo (y búsqueda global si existe)
        q_df = filtered_df.copy()
        if active_search_query:
            q_df = smart_search_indices(q_df, active_search_query)

        # Filtros por perfil rápido
        if "Máxima Seguridad" in quality_profile_preset:
            q_df = q_df[(q_df["upside_pct"] > 0.0) & (q_df["factor_lowvol"] >= 55.0)]
        elif "Alto Margen" in quality_profile_preset:
            q_df = q_df[(q_df["upside_pct"] >= 10.0) & (q_df["risk_reward_ratio"] >= 1.8)]
        elif "Élite de Calidad" in quality_profile_preset:
            q_df = q_df[(q_df["factor_quality"] >= 60.0) & (q_df["eva_spread_pct"] > 0.0)]
        elif "Fortaleza Anti-Inflación" in quality_profile_preset:
            q_df = q_df[(q_df["pricing_power_score"] >= 65.0) & (~q_df["is_value_trap"])]
        elif "Rentas Seguras" in quality_profile_preset:
            q_df = q_df[(q_df["dividend_yield"] >= 0.025) & (~q_df["is_value_trap"])]
        elif "Máxima Diversificación" in quality_profile_preset:
            q_df = q_df[q_df["effective_n_holdings"] >= 35.0]

        # Filtros de los deslizadores interactivos
        q_df = q_df[
            (q_df["upside_pct"] >= min_margin_upside) &
            (q_df["factor_lowvol"] >= float(min_safety_score)) &
            (q_df["factor_quality"] >= float(min_quality_score)) &
            (q_df["pricing_power_score"] >= float(min_pp_score)) &
            (q_df["risk_reward_ratio"] >= float(min_rb_ratio)) &
            (q_df["effective_n_holdings"] >= float(min_neff_holdings))
        ].copy()

        if q_df.empty:
            st.warning("⚠️ Ningún índice cumple simultáneamente todos los umbrales seleccionados. Relaja algún deslizador para ampliar la lista.")
            q_df = filtered_df.copy()

        # Ordenar según el criterio elegido
        if sort_col_name in q_df.columns:
            q_df = q_df.sort_values(sort_col_name, ascending=is_ascending).reset_index(drop=True)

        # 3. 4 Tarjetas KPI Dinámicas del Subconjunto Filtrado
        q_cnt = len(q_df)
        q_avg_ups = float(q_df["upside_pct"].mean()) if q_cnt > 0 else 0.0
        q_avg_safe = float(q_df["factor_lowvol"].mean()) if q_cnt > 0 else 50.0
        q_avg_vol = float(q_df["volatility_1y"].mean()) * 100.0 if q_cnt > 0 else 15.0
        q_avg_qual = float(q_df["factor_quality"].mean()) if q_cnt > 0 else 50.0
        q_avg_eva = float(q_df["eva_spread_pct"].mean()) if q_cnt > 0 else 0.0

        qk1, qk2, qk3, qk4 = st.columns(4)
        with qk1:
            render_html(build_neo_kpi_card("Índices que Cumplen", f"{q_cnt} de {len(filtered_df)}", f"Ordenado por: {selected_sort_label.split('(')[0].strip()}", "#00E5FF", "🏅", (q_cnt / max(1, len(filtered_df))) * 100.0))
        with qk2:
            render_html(build_neo_kpi_card("Margen Seguridad Medio", f"{q_avg_ups:+.1f}%", "Descuento Intrínseco Promedio", "#00E676" if q_avg_ups >= 0 else "#FF2A6D", "🛡️", min(100, max(15, 50 + q_avg_ups * 2.5))))
        with qk3:
            render_html(build_neo_kpi_card("Seguridad & Riesgo Medio", f"{q_avg_safe:.0f} / 100", f"Volatilidad Media 1Y: {q_avg_vol:.1f}%", "#38BDF8", "🔒", q_avg_safe))
        with qk4:
            render_html(build_neo_kpi_card("Calidad & Creación Valor", f"{q_avg_qual:.0f} / 100", f"Spread EVA Medio: {q_avg_eva:+.2f}%", "#B388FF", "💎", q_avg_qual))

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        # 4. Tabla Interactiva Completa de Todos los Índices con sus Cualidades
        q_table_df = q_df.copy()
        q_table_df["price_loc"] = q_table_df["price"] / cur_rate
        q_table_df["intrinsic_loc"] = q_table_df["intrinsic_value_composite"] / cur_rate
        q_table_df["div_pct"] = q_table_df["dividend_yield"] * 100.0
        q_table_df["vol_pct"] = q_table_df["volatility_1y"] * 100.0

        qual_cols = [
            "ticker", "isin", "trade_republic_symbol", "ucits_price_eur", "name", "category", "region",
            "price_loc", "intrinsic_loc",
            "upside_pct", "factor_lowvol", "factor_quality", "pricing_power_score",
            "eva_spread_pct", "risk_reward_ratio", "effective_n_holdings",
            "div_pct", "vol_pct", "quant_score", "actionable_verdict"
        ]
        qual_cols_valid = [c for c in qual_cols if c in q_table_df.columns]

        st.markdown("##### 📋 Lista Completa de Índices Filtrada y Ordenada por Cualidades (Haz clic en una fila para inspeccionar)")
        qual_grid_sel = st.dataframe(
            q_table_df[qual_cols_valid],
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "isin": st.column_config.TextColumn("Código ISIN (Bróker)", width="medium", help="ISIN exacto para buscar en Trade Republic, Scalable, MyInvestor, DeGiro o IBKR"),
                "trade_republic_symbol": st.column_config.TextColumn("Ticker TR", width="small", help="Ticker en Trade Republic / XETRA"),
                "ucits_price_eur": st.column_config.NumberColumn("Precio TR (€)", format="€%.2f", help="Cotización real del ETF en Trade Republic"),
                "name": st.column_config.TextColumn("Nombre del Índice / ETF", width="medium"),
                "category": st.column_config.TextColumn("Categoría", width="small"),
                "region": st.column_config.TextColumn("Región", width="small"),
                "price_loc": st.column_config.NumberColumn(f"Precio ({cur_sym})", format=f"{cur_sym}%.2f"),
                "intrinsic_loc": st.column_config.NumberColumn(f"Valor Justo ({cur_sym})", format=f"{cur_sym}%.2f"),
                "upside_pct": st.column_config.ProgressColumn("🛡️ Margen Seguridad (%)", min_value=-35.0, max_value=35.0, format="%+.1f%%", help="Descuento o prima respecto al Valor Intrínseco Compuesto"),
                "factor_lowvol": st.column_config.ProgressColumn("🔒 Seguridad (0-100)", min_value=0.0, max_value=100.0, format="%.0f", help="Puntuación de Seguridad, Baja Volatilidad y Protección en Caídas"),
                "factor_quality": st.column_config.ProgressColumn("💎 Calidad (0-100)", min_value=0.0, max_value=100.0, format="%.0f", help="Calidad de Beneficios, ROE Implícito y Solvencia"),
                "pricing_power_score": st.column_config.ProgressColumn("🏰 Pricing Power", min_value=0.0, max_value=100.0, format="%.0f", help="Poder de fijación de precios y resiliencia inflacionaria"),
                "eva_spread_pct": st.column_config.NumberColumn("📈 Spread EVA", format="%+.2f%%", help="Creación de valor económico real (ROIC - Coste de Capital ke)"),
                "risk_reward_ratio": st.column_config.NumberColumn("⚖️ Ratio R/B", format="%.2fx", help="Asimetría Riesgo / Beneficio hacia Target vs Stop-Loss"),
                "effective_n_holdings": st.column_config.NumberColumn("🌐 N-Eff Emp.", format="%.0f", help="Número efectivo de compañías subyacentes"),
                "div_pct": st.column_config.NumberColumn("💰 Dividendo", format="%.2f%%"),
                "vol_pct": st.column_config.NumberColumn("📊 Volatilidad 1Y", format="%.1f%%"),
                "quant_score": st.column_config.ProgressColumn("🏆 Quant Score", min_value=0.0, max_value=100.0, format="%.1f"),
                "actionable_verdict": st.column_config.TextColumn("Veredicto Operativo", width="medium")
            }
        )

        if qual_grid_sel and qual_grid_sel.get("selection") and qual_grid_sel["selection"].get("rows"):
            q_row_idx = qual_grid_sel["selection"]["rows"][0]
            if q_row_idx < len(q_table_df):
                q_picked = q_table_df.iloc[q_row_idx]["ticker"]
                jump_to_radiografia_360(q_picked, switch_tab=True)

        # 5. Vista de Tarjetas Comparativas de Cualidades (Top 9 del Ranking Actual)
        col_q_title, col_q_limit = st.columns([2.5, 1.5])
        with col_q_title:
            st.markdown("##### 🃏 Tarjetas Comparativas de Cualidades")
        with col_q_limit:
            num_cards_q = st.selectbox("Cantidad de tarjetas a mostrar:", [9, 15, 21, 30, 45, "Todos"], index=1, key="q_cards_limit")
        limit_val = min(45, len(q_df)) if num_cards_q == "Todos" else int(num_cards_q)
        top9_q = q_df.head(limit_val)
        q_card_cols = st.columns(3)
        for idx_q, (_, rq) in enumerate(top9_q.iterrows()):
            with q_card_cols[idx_q % 3]:
                t_q = rq["ticker"]
                p_q = float(rq.get("price", 100.0)) / cur_rate
                iv_q = float(rq.get("intrinsic_value_composite", p_q)) / cur_rate
                u_q = float(rq.get("upside_pct", 0.0))
                u_col_q = "#00E676" if u_q >= 0 else "#FF2A6D"
                safe_q = float(rq.get("factor_lowvol", 50.0))
                qual_q = float(rq.get("factor_quality", 50.0))
                pp_q = float(rq.get("pricing_power_score", 50.0))
                rb_q = float(rq.get("risk_reward_ratio", 1.5))
                neff_q = float(rq.get("effective_n_holdings", 40.0))
                ring_q = build_svg_score_ring(float(rq.get("quant_score", 65.0)), size=44)
                marg_bar_w = float(np.clip(50.0 + u_q * 2.0, 8.0, 100.0))

                render_html(f"""
                <div class="neo-card-sm" style="margin-bottom: 6px; padding: 13px 15px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <div style="display:flex; align-items:center; gap:10px; min-width:0;">
                            {ring_q}
                            <div style="min-width:0;">
                                <div style="display:flex; align-items:center; gap:6px;">
                                    <span class="neo-mono" style="font-size:15px; font-weight:800; color:#FFFFFF;">{t_q}</span>
                                    <span class="neo-pill" style="background:rgba(0,229,255,0.12); color:#00E5FF; padding:1px 7px; font-size:9.5px;">{rq['category'][:14]}</span>
                                </div>
                                <div style="font-size:11px; color:#CBD5E1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{rq['name'][:26]}</div>
                            </div>
                        </div>
                        <div style="text-align:right; flex-shrink:0;">
                            <div class="neo-mono" style="font-size:14px; font-weight:800; color:{u_col_q};">{u_q:+.1f}%</div>
                            <div class="neo-mono" style="font-size:10px; color:#94A3B8;">{p_q:,.1f} ➔ {iv_q:,.1f}{cur_sym}</div>
                        </div>
                    </div>
                    <div style="display:grid; grid-template-columns:repeat(2, 1fr); gap:6px; font-size:10px; color:#CBD5E1; margin-bottom:6px;">
                        <div>
                            <div style="display:flex; justify-content:space-between;"><span>🛡️ Margen:</span><strong class="neo-mono" style="color:{u_col_q};">{u_q:+.1f}%</strong></div>
                            <div style="width:100%; height:3px; background:rgba(255,255,255,0.10); border-radius:2px; margin-top:2px;"><div style="width:{marg_bar_w:.0f}%; height:100%; background:{u_col_q}; border-radius:2px;"></div></div>
                        </div>
                        <div>
                            <div style="display:flex; justify-content:space-between;"><span>🔒 Seguridad:</span><strong class="neo-mono" style="color:#38BDF8;">{safe_q:.0f}/100</strong></div>
                            <div style="width:100%; height:3px; background:rgba(255,255,255,0.10); border-radius:2px; margin-top:2px;"><div style="width:{safe_q:.0f}%; height:100%; background:#38BDF8; border-radius:2px;"></div></div>
                        </div>
                        <div>
                            <div style="display:flex; justify-content:space-between;"><span>💎 Calidad:</span><strong class="neo-mono" style="color:#B388FF;">{qual_q:.0f}/100</strong></div>
                            <div style="width:100%; height:3px; background:rgba(255,255,255,0.10); border-radius:2px; margin-top:2px;"><div style="width:{qual_q:.0f}%; height:100%; background:#B388FF; border-radius:2px;"></div></div>
                        </div>
                        <div>
                            <div style="display:flex; justify-content:space-between;"><span>🏰 Pricing Pwr:</span><strong class="neo-mono" style="color:#FFC400;">{pp_q:.0f}/100</strong></div>
                            <div style="width:100%; height:3px; background:rgba(255,255,255,0.10); border-radius:2px; margin-top:2px;"><div style="width:{pp_q:.0f}%; height:100%; background:#FFC400; border-radius:2px;"></div></div>
                        </div>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:10px; color:#94A3B8; padding-top:4px; border-top:1px solid rgba(255,255,255,0.08);">
                        <span>⚖️ R/B: <strong class="neo-mono" style="color:#FFF;">{rb_q:.2f}x</strong> &bull; N-Eff: <strong class="neo-mono" style="color:#FFF;">{neff_q:.0f}</strong></span>
                        <span style="color:#00E5FF; font-weight:700;">{rq['actionable_verdict']}</span>
                    </div>
                </div>
                """)
                if st.button(f"🔍 Inspeccionar {t_q}", key=f"btn_qual_card_{t_q}", use_container_width=True):
                    jump_to_radiografia_360(t_q, switch_tab=True)

    # -------------------------------------------------------------------------
    # SUB-TAB 1.3: MAPAS VISUALES, ROTACIÓN RRG & DESCOMPOSICIÓN DE RETORNO 12M
    # -------------------------------------------------------------------------
    elif t1_active_view == "🗺️ Mapas RRG":
        vis_mode = st.radio(
            "Seleccionar Mapa Cuantitativo:",
            [
                "🗺️ Treemap Global",
                "🔄 Rotación Relativa (RRG vs SPY)",
                "🎯 Mapa Valor vs Calidad",
                "📊 Style Box Morningstar 3x3",
                "🌐 Mapa de Flujos de Capital"
            ],
            horizontal=True
        )

        color_scale_custom = [[0.0, "#FF2A6D"], [0.5, "#FFC400"], [1.0, "#00E676"]]

        if vis_mode == "🗺️ Treemap Global":
            map_fig = px.treemap(
                screener_df,
                path=[px.Constant("Global Universe"), "region", "thematic_cluster", "ticker"] if "thematic_cluster" in screener_df.columns else [px.Constant("Global Universe"), "region", "category", "ticker"],
                values="aum_billions",
                color="upside_pct",
                color_continuous_scale=color_scale_custom,
                range_color=[-25.0, 25.0],
                hover_data={"price": ":.2f", "intrinsic_value_composite": ":.2f", "quant_score": ":.1f", "aum_billions": ":.1f"}
            )
            map_fig.update_layout(
                margin=dict(t=20, l=10, r=10, b=10),
                height=450,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(38,42,49,0.55)",
                font=dict(color="#FFFFFF"),
                coloraxis_colorbar=dict(title="Upside %", thickness=14, len=0.8, x=1.01)
            )
            render_plotly_chart(map_fig, use_container_width=True)

        elif vis_mode == "🔄 Rotación Relativa (RRG vs SPY)":
            rrg_fig = go.Figure()

            rrg_fig.add_shape(type="rect", x0=100, y0=100, x1=125, y1=125, fillcolor="rgba(0, 230, 118, 0.09)", line_width=0, layer="below")
            rrg_fig.add_shape(type="rect", x0=100, y0=75, x1=125, y1=100, fillcolor="rgba(255, 196, 0, 0.09)", line_width=0, layer="below")
            rrg_fig.add_shape(type="rect", x0=75, y0=75, x1=100, y1=100, fillcolor="rgba(255, 42, 109, 0.09)", line_width=0, layer="below")
            rrg_fig.add_shape(type="rect", x0=75, y0=100, x1=100, y1=125, fillcolor="rgba(0, 229, 255, 0.09)", line_width=0, layer="below")

            rrg_fig.add_annotation(x=120, y=121, text="🟢 LIDERANDO (Leading)", showarrow=False, font=dict(color="#00E676", size=12, weight="bold"))
            rrg_fig.add_annotation(x=120, y=79, text="🟡 DEBILITÁNDOSE (Weakening)", showarrow=False, font=dict(color="#FFC400", size=12, weight="bold"))
            rrg_fig.add_annotation(x=80, y=79, text="🔴 REZAGADO (Lagging)", showarrow=False, font=dict(color="#FF2A6D", size=12, weight="bold"))
            rrg_fig.add_annotation(x=80, y=121, text="🔵 MEJORANDO (Improving)", showarrow=False, font=dict(color="#00E5FF", size=12, weight="bold"))

            rrg_fig.add_vline(x=100.0, line=dict(color="#546E7A", width=1.5, dash="dash"))
            rrg_fig.add_hline(y=100.0, line=dict(color="#546E7A", width=1.5, dash="dash"))

            rs_rat_arr = screener_df["rs_ratio"].fillna(100.0) if "rs_ratio" in screener_df.columns else np.full(len(screener_df), 100.0)
            rs_mom_arr = screener_df["rs_momentum"].fillna(100.0) if "rs_momentum" in screener_df.columns else np.full(len(screener_df), 100.0)
            q_sizes = np.clip(screener_df["quant_score"].fillna(50.0) / 4.0, 7.0, 20.0)

            custom_rrg = np.stack((
                screener_df["name"],
                screener_df["rrg_quadrant"] if "rrg_quadrant" in screener_df.columns else ["—"] * len(screener_df),
                screener_df["upside_pct"],
                screener_df["quant_score"]
            ), axis=-1)

            rrg_fig.add_trace(go.Scatter(
                x=rs_rat_arr,
                y=rs_mom_arr,
                mode="markers+text",
                text=screener_df["ticker"],
                textposition="top center",
                textfont=dict(size=9, color="#CFD8DC"),
                marker=dict(
                    size=q_sizes,
                    color=screener_df["upside_pct"],
                    colorscale=color_scale_custom,
                    cmin=-25.0,
                    cmax=25.0,
                    showscale=True,
                    colorbar=dict(title="Upside %", thickness=14, len=0.8, x=1.01),
                    line=dict(width=1, color="#FFFFFF")
                ),
                customdata=custom_rrg,
                hovertemplate="<b>%{text}</b>: %{customdata[0]}<br>Cuadrante: %{customdata[1]}<br>RS-Ratio: %{x:.2f} | RS-Momentum: %{y:.2f}<br>Upside: %{customdata[2]:+.1f}% | Quant Score: %{customdata[3]:.1f}<extra></extra>"
            ))

            rrg_fig.update_layout(
                height=460,
                margin=dict(t=25, l=15, r=15, b=25),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#222730",
                xaxis=dict(title="JdK RS-Ratio (Fuerza Relativa vs SPY / ACWI)", gridcolor="#2E3644", color="#8C9BAE", range=[75, 125]),
                yaxis=dict(title="JdK RS-Momentum (Aceleración de Fuerza Relativa)", gridcolor="#2E3644", color="#8C9BAE", range=[75, 125]),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(rrg_fig, use_container_width=True)

        elif vis_mode == "🎯 Mapa Valor vs Calidad":
            quad_fig = px.scatter(
                screener_df,
                x="quant_score",
                y="upside_pct",
                size="aum_billions",
                color="actionable_verdict",
                hover_name="ticker",
                hover_data={"price": ":.2f", "quant_score": ":.1f", "name": True},
                color_discrete_map={
                    "🟢 COMPRA CONVICCIÓN": "#00E676",
                    "🔵 ACUMULAR EN SOPORTE": "#00E5FF",
                    "🟠 TRAMPA DE VALOR": "#FF6D00",
                    "🟡 MANTENER": "#FFC400",
                    "🔴 SOBREVALORADO": "#FF2A6D"
                }
            )
            quad_fig.add_vline(x=60.0, line=dict(color="#455A64", dash="dash"))
            quad_fig.add_hline(y=10.0, line=dict(color="#455A64", dash="dash"))
            quad_fig.add_annotation(x=80, y=20, text="🚀 COMPRA CONVICCIÓN", showarrow=False, font=dict(color="#00E676", size=13))
            quad_fig.add_annotation(x=35, y=20, text="⚠️ VALOR PROFUNDO / REVISAR", showarrow=False, font=dict(color="#FFC400", size=13))
            quad_fig.add_annotation(x=80, y=-15, text="💎 CALIDAD CARA", showarrow=False, font=dict(color="#00E5FF", size=13))
            quad_fig.add_annotation(x=35, y=-15, text="🔴 SOBREVALORADO", showarrow=False, font=dict(color="#FF2A6D", size=13))
            quad_fig.update_layout(
                height=440,
                margin=dict(t=20, l=10, r=10, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(34,39,48,0.65)",
                xaxis=dict(title="Quant Conviction Score (0-100)", gridcolor="#2E3542", color="#8C9BAE"),
                yaxis=dict(title="Fundamental Upside (%)", gridcolor="#2E3542", color="#8C9BAE"),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(quad_fig, use_container_width=True)

        elif vis_mode == "📊 Style Box Morningstar 3x3":
            sb_df = screener_df.copy()
            def calc_style(row):
                pe = float(row.get("forward_pe", 18.0))
                cat = str(row.get("category", ""))
                if pe < 15.0 or cat in ["Utilities & Real Assets", "Energy", "Financials"]:
                    return 0
                elif pe > 21.0 or cat in ["Tech & Thematic"]:
                    return 2
                return 1

            def calc_size(row):
                aum = float(row.get("aum_billions", 10.0))
                cat = str(row.get("category", ""))
                name = str(row.get("name", "")).lower()
                if "small" in name or cat in ["Small Cap"] or aum < 3.0:
                    return 0
                elif "mid" in name or cat in ["Mid Cap"] or (aum >= 3.0 and aum < 15.0):
                    return 1
                return 2

            sb_df["style_idx"] = sb_df.apply(calc_style, axis=1)
            sb_df["size_idx"] = sb_df.apply(calc_size, axis=1)

            np.random.seed(42)
            n_pts = len(sb_df)
            jitter_x = (np.random.rand(n_pts) - 0.5) * 0.60
            jitter_y = (np.random.rand(n_pts) - 0.5) * 0.60
            sb_df["plot_x"] = sb_df["style_idx"] + jitter_x
            sb_df["plot_y"] = sb_df["size_idx"] + jitter_y

            sb_fig = go.Figure()
            box_labels = [
                ("Valor / Gran Cap", 0, 2), ("Blend / Gran Cap", 1, 2), ("Crecimiento / Gran Cap", 2, 2),
                ("Valor / Mid Cap", 0, 1), ("Blend / Mid Cap", 1, 1), ("Crecimiento / Mid Cap", 2, 1),
                ("Valor / Small Cap", 0, 0), ("Blend / Small Cap", 1, 0), ("Crecimiento / Small Cap", 2, 0),
            ]
            for lbl, bx, by in box_labels:
                sb_fig.add_shape(
                    type="rect",
                    x0=bx - 0.45, y0=by - 0.45, x1=bx + 0.45, y1=by + 0.45,
                    fillcolor="rgba(34, 39, 48, 0.5)",
                    line=dict(color="#2E3644", width=1.5),
                    layer="below"
                )
                sb_fig.add_annotation(
                    x=bx, y=by + 0.38,
                    text=lbl,
                    showarrow=False,
                    font=dict(color="#8C9BAE", size=10, weight="bold")
                )

            custom_sb = np.stack((
                sb_df["name"],
                sb_df["forward_pe"],
                sb_df["aum_billions"],
                sb_df["effective_n_holdings"] if "effective_n_holdings" in sb_df.columns else [50]*n_pts,
                sb_df["actionable_verdict"]
            ), axis=-1)

            sb_fig.add_trace(go.Scatter(
                x=sb_df["plot_x"],
                y=sb_df["plot_y"],
                mode="markers+text",
                text=sb_df["ticker"],
                textposition="top center",
                textfont=dict(size=9, color="#CFD8DC"),
                marker=dict(
                    size=np.clip(sb_df["aum_billions"] / 3.0, 8.0, 24.0),
                    color=sb_df["upside_pct"],
                    colorscale=color_scale_custom,
                    cmin=-25.0,
                    cmax=25.0,
                    showscale=True,
                    colorbar=dict(title="Upside %", thickness=14, len=0.8, x=1.01),
                    line=dict(width=1, color="#FFFFFF")
                ),
                customdata=custom_sb,
                hovertemplate="<b>%{text}</b>: %{customdata[0]}<br>Forward P/E: %{customdata[1]:.1f}x | AUM: $%{customdata[2]:.1f}B<br>N-Eff: %{customdata[3]:.0f} | Veredicto: %{customdata[4]}<extra></extra>"
            ))

            sb_fig.update_layout(
                height=460,
                margin=dict(t=25, l=15, r=15, b=25),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(38,42,49,0.55)",
                xaxis=dict(
                    tickvals=[0, 1, 2],
                    ticktext=["VALOR (Value)", "CORE (Blend)", "CRECIMIENTO (Growth)"],
                    range=[-0.5, 2.5],
                    gridcolor="#2E3644",
                    color="#FFFFFF"
                ),
                yaxis=dict(
                    tickvals=[0, 1, 2],
                    ticktext=["SMALL CAP", "MID CAP", "LARGE CAP"],
                    range=[-0.5, 2.5],
                    gridcolor="#2E3644",
                    color="#FFFFFF"
                ),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(sb_fig, use_container_width=True)

        else:
            st.markdown("##### 🌐 Mapa Coroplético de Flujos de Capital y Rotación Global (ISO-3)")
            country_stats = {}
            for _, r in screener_df.iterrows():
                c_json = r.get("country_weights_json", "{}")
                try:
                    c_map = json.loads(c_json) if isinstance(c_json, str) else (c_json or {})
                except Exception:
                    c_map = {}
                for c_name, c_wt in c_map.items():
                    w_frac = float(c_wt) / 100.0
                    if w_frac <= 0.01: continue
                    iso = get_country_iso3(c_name)
                    if not iso: continue
                    if iso not in country_stats:
                        country_stats[iso] = {
                            "name": c_name,
                            "iso3": iso,
                            "capital_weight": 0.0,
                            "upside_sum": 0.0,
                            "count": 0,
                            "tickers": []
                        }
                    country_stats[iso]["capital_weight"] += float(r.get("aum_billions", 5.0)) * w_frac
                    country_stats[iso]["upside_sum"] += float(r.get("upside_pct", 0.0)) * w_frac
                    country_stats[iso]["count"] += 1
                    if r["ticker"] not in country_stats[iso]["tickers"] and len(country_stats[iso]["tickers"]) < 5:
                        country_stats[iso]["tickers"].append(r["ticker"])

            if country_stats:
                c_rows = []
                for iso, d in country_stats.items():
                    avg_u = (d["upside_sum"] / max(0.01, d["capital_weight"])) if d["capital_weight"] > 0 else 0.0
                    c_rows.append({
                        "iso3": iso,
                        "name": d["name"],
                        "aum_billions": round(d["capital_weight"], 1),
                        "upside_pct": round(avg_u, 2),
                        "etfs": ", ".join(d["tickers"])
                    })
                flow_df = pd.DataFrame(c_rows)

                flow_map_fig = go.Figure(data=go.Choropleth(
                    locations=flow_df["iso3"],
                    z=flow_df["upside_pct"],
                    text=flow_df["name"],
                    colorscale=[
                        [0.0, "#FF2A6D"],
                        [0.35, "#FF6D00"],
                        [0.5, "#FFC400"],
                        [0.7, "#00E5FF"],
                        [1.0, "#00E676"]
                    ],
                    autocolorscale=False,
                    reversescale=False,
                    marker_line_color="#181B20",
                    marker_line_width=0.8,
                    colorbar=dict(title="Upside % Ponderado", thickness=12, len=0.75, tickfont=dict(color="#FFFFFF", size=9)),
                    customdata=np.stack((flow_df["aum_billions"], flow_df["etfs"]), axis=-1),
                    hovertemplate="<b>%{text} (%{locations})</b><br>Upside Ponderado: %{z:+.1f}%<br>Capital Asignado: $%{customdata[0]:,.1f}B<br>ETFs Cobertura: %{customdata[1]}<extra></extra>"
                ))
                flow_map_fig.update_layout(
                    geo=dict(
                        showframe=False,
                        showcoastlines=True,
                        coastlinecolor="#2E3644",
                        projection_type="natural earth",
                        bgcolor="#181B20",
                        landcolor="#1E232B",
                        lakecolor="#181B20"
                    ),
                    margin=dict(t=5, l=5, r=5, b=5),
                    height=420,
                    paper_bgcolor="rgba(0,0,0,0)"
                )
                render_plotly_chart(flow_map_fig, use_container_width=True)

                top_countries_bar = flow_df.sort_values("aum_billions", ascending=False).head(10)
                col_fbar, col_ftbl = st.columns([1.5, 1.5])
                with col_fbar:
                    st.markdown("##### 📊 Top 10 Países por Capital Representado ($B)")
                    c_bar_fig = px.bar(
                        top_countries_bar,
                        x="aum_billions",
                        y="name",
                        orientation="h",
                        color="upside_pct",
                        color_continuous_scale=color_scale_custom,
                        text=[f"${v:.1f}B" for v in top_countries_bar["aum_billions"]],
                        labels={"aum_billions": "Capital Asignado ($B)", "name": "País"}
                    )
                    c_bar_fig.update_layout(
                        height=280,
                        margin=dict(t=10, l=10, r=20, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(34,39,48,0.65)",
                        yaxis=dict(autorange="reversed", color="#FFFFFF"),
                        xaxis=dict(gridcolor="#2E3644", color="#8C9BAE")
                    )
                    render_plotly_chart(c_bar_fig, use_container_width=True)
                with col_ftbl:
                    st.markdown("##### 📋 Telemetría de Países")
                    st.dataframe(flow_df.sort_values("aum_billions", ascending=False), hide_index=True, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 📊 Descomposición del Retorno Esperado Total a 12 Meses (Top 20 Índices)")
        render_html("""
        <div style="font-size:12px; color:#8C9BAE; margin-bottom:10px;">
            Descomposición cuantitativa de 3 motores: <span style="color:#FFC400; font-weight:700;">■ Rendimiento al Accionista (Cash Yield + Recompras)</span> + 
            <span style="color:#00E5FF; font-weight:700;">■ Crecimiento Fundamental EPS</span> + 
            <span style="color:#00E676; font-weight:700;">■ Re-rating de Múltiplo P/E hacia Valor Justo</span>.
        </div>
        """)
        top20_ret = val_df_active.sort_values("expected_total_return_12m_pct", ascending=False).head(20).copy()

        decomp_fig = go.Figure()
        decomp_fig.add_trace(go.Bar(
            x=top20_ret["ticker"],
            y=top20_ret["shareholder_cash_yield_pct"],
            name="Cash Yield + Recompras (%)",
            marker=dict(color="#FFC400", line=dict(color="#FFA000", width=1)),
            text=[f"{v:.1f}%" for v in top20_ret["shareholder_cash_yield_pct"]],
            textposition="inside"
        ))
        decomp_fig.add_trace(go.Bar(
            x=top20_ret["ticker"],
            y=top20_ret["fundamental_eps_growth_pct"],
            name="Crecimiento Fundamental EPS (%)",
            marker=dict(color="#00E5FF", line=dict(color="#00B0FF", width=1)),
            text=[f"{v:.1f}%" for v in top20_ret["fundamental_eps_growth_pct"]],
            textposition="inside"
        ))
        decomp_fig.add_trace(go.Bar(
            x=top20_ret["ticker"],
            y=top20_ret["valuation_rerating_pct"],
            name="Re-rating P/E hacia Fair Value (%)",
            marker=dict(color="#00E676", line=dict(color="#00C853", width=1)),
            text=[f"{v:+.1f}%" for v in top20_ret["valuation_rerating_pct"]],
            textposition="inside"
        ))

        decomp_fig.update_layout(
            barmode="relative",
            height=360,
            margin=dict(t=25, l=10, r=10, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(34,39,48,0.65)",
            xaxis=dict(gridcolor="#2E3644", color="#FFFFFF", tickfont=dict(weight="bold")),
            yaxis=dict(title="Retorno Esperado 12M (%)", gridcolor="#2E3644", color="#8C9BAE"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF")),
            font=dict(color="#FFFFFF")
        )
        render_plotly_chart(decomp_fig, use_container_width=True)

    # -------------------------------------------------------------------------
    # SUB-TAB 1.3: MODO COCKPIT (PANTALLA DIVIDIDA INTERACTIVA)
    # -------------------------------------------------------------------------
    elif t1_active_view == "🧭 Cockpit Dividido":
        col_cockpit_list, col_cockpit_sheet = st.columns([1.45, 2.55])

        with col_cockpit_list:
            st.markdown("##### 🧭 Navegador Rápido de Activos")
            cockpit_query = st.text_input(
                "Filtrar lista rápida:",
                placeholder="Ticker, sector, temática...",
                key="cockpit_search_input"
            )
            cp_df = val_df_active.copy()
            if cockpit_query.strip():
                cp_df = smart_search_indices(cp_df, cockpit_query.strip())

            st.caption(f"Mostrando {min(len(cp_df), 25)} de {len(cp_df)} activos")
            for _, cp_row in cp_df.head(25).iterrows():
                cp_sym = cp_row["ticker"]
                cp_u = float(cp_row.get("upside_pct", 0.0))
                cp_col = "#00E676" if cp_u >= 0 else "#FF2A6D"
                cp_sgn = "+" if cp_u >= 0 else ""
                cp_p = float(cp_row.get("price", 100.0)) / cur_rate
                cp_q = float(cp_row.get("quant_score", 70.0))
                cp_badge = "🇪🇺" if cp_row.get("eu_accessible", True) else "🇺🇸"
                cp_verdict = str(cp_row.get("actionable_verdict", "MANTENER"))

                is_curr_selected = (cp_sym == st.session_state.get("selected_ticker", "SPY"))
                border_style = "1px solid #00E5FF" if is_curr_selected else "1px solid rgba(255,255,255,0.08)"
                bg_style = "linear-gradient(135deg, rgba(0, 229, 255, 0.14) 0%, rgba(17, 23, 38, 0.85) 100%)" if is_curr_selected else "rgba(17, 23, 38, 0.65)"

                render_html(f"""
                <div style="background:{bg_style}; border:{border_style}; border-radius:10px; padding:9px 12px; margin-bottom:5px; transition:all 0.2s;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <strong class="neo-mono" style="color:#00E5FF; font-size:13px;">{cp_sym}</strong> <span style="font-size:10px; color:#94A3B8;">{cp_badge}</span>
                            <span style="font-size:11px; color:#E2E8F0; margin-left:4px; font-weight:600;">{cp_row['name'][:18]}</span>
                        </div>
                        <div style="text-align:right;">
                            <span class="neo-mono" style="color:{cp_col}; font-weight:800; font-size:12px;">{cp_sgn}{cp_u:.1f}%</span>
                        </div>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:10px; color:#94A3B8; margin-top:3px;">
                        <span class="neo-mono">{cp_p:,.2f} {cur_sym} &bull; {cp_verdict}</span>
                        <span>Score: <b class="neo-mono" style="color:#00E5FF;">{cp_q:.0f}/100</b></span>
                    </div>
                </div>
                """)
                if st.button(f"🎯 Inspeccionar {cp_sym}", key=f"btn_cp_pick_{cp_sym}", use_container_width=True):
                    jump_to_radiografia_360(cp_sym, switch_tab=False)

        with col_cockpit_sheet:
            active_cp_ticker = st.session_state.get("selected_ticker", "SPY")
            match_cp = val_df[val_df["ticker"] == active_cp_ticker]
            cp_asset = match_cp.iloc[0] if not match_cp.empty else val_df_active.iloc[0]

            cp_price = float(cp_asset.get("price", 100.0)) / cur_rate
            cp_target = float(cp_asset.get("target_price_12m", 100.0)) / cur_rate
            cp_stop = float(cp_asset.get("stop_loss_level", cp_price * 0.90)) / cur_rate
            cp_buy_l = float(cp_asset.get("optimal_buy_zone_low", cp_price * 0.92)) / cur_rate
            cp_buy_h = float(cp_asset.get("optimal_buy_zone_high", cp_price * 0.97)) / cur_rate
            cp_upside = float(cp_asset.get("upside_pct", 0.0))
            cp_col_u = "#00E676" if cp_upside >= 0 else "#FF2A6D"
            cp_sgn_u = "+" if cp_upside >= 0 else ""
            cp_ring_svg = build_svg_score_ring(float(cp_asset.get("quant_score", 70.0)), size=54)
            cp_therm_html = build_price_thermometer_html(cp_price, cp_stop, cp_buy_l, cp_buy_h, cp_target, cur_sym)

            render_html(f"""
            <div class="neo-card" style="padding:18px 22px; margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                    <div>
                        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                            <span class="neo-mono" style="font-size:26px; font-weight:800; color:#FFFFFF;">{cp_asset['ticker']}</span>
                            <span class="neo-pill" style="background:rgba(0,229,255,0.12); color:#00E5FF; border:1px solid rgba(0,229,255,0.35);">{cp_asset['category']}</span>
                            <span class="neo-pill" style="background:rgba(255,255,255,0.08); color:#FFFFFF; border:1px solid rgba(255,255,255,0.18);">{cp_asset['actionable_verdict']}</span>
                            {'<span class="neo-pill" style="background:rgba(0,230,118,0.12); color:#00E676; border:1px solid rgba(0,230,118,0.35);">🇪🇺 UCITS</span>' if cp_asset.get('eu_accessible', True) else '<span class="neo-pill" style="background:rgba(255,42,109,0.12); color:#FF2A6D; border:1px solid rgba(255,42,109,0.35);">🇺🇸 US</span>'}
                        </div>
                        <div style="font-size:12px; color:#94A3B8; margin-top:4px;">{cp_asset['name']} &bull; Región: <strong style="color:#FFF;">{cp_asset['region']}</strong></div>
                    </div>
                    <div style="display:flex; align-items:center; gap:14px;">
                        <div style="text-align:right;">
                            <span class="neo-mono" style="font-size:21px; font-weight:800; color:#FFFFFF;">{cp_price:,.2f} {cur_sym}</span>
                            <span class="neo-mono" style="font-size:15px; font-weight:800; color:{cp_col_u}; margin-left:6px;">({cp_sgn_u}{cp_upside:.1f}%)</span>
                            <div style="font-size:11px; color:#94A3B8;">Target 12M: <strong class="neo-mono" style="color:#00E5FF;">{cp_target:,.2f} {cur_sym}</strong></div>
                        </div>
                        {cp_ring_svg}
                    </div>
                </div>
                {cp_therm_html}
            </div>
            """)

            if cp_asset.get("megacap_warning", False):
                render_html(f"""
                <div style="background:rgba(255,109,0,0.15); border:1px solid #FF6D00; border-radius:10px; padding:10px 14px; margin-bottom:12px;">
                    <strong style="color:#FF6D00;">⚠️ ALERTA DE CONCENTRACIÓN CRÍTICA:</strong>
                    <span style="color:#E2E8F0; font-size:12px;">El número efectivo de posiciones (N-Eff = {cp_asset.get('effective_n_holdings', 0):.0f}) o la concentración en las 3 mayores compañías supera el 40%, amplificando el riesgo idiosincrático.</span>
                </div>
                """)

            cp_neff_val = float(cp_asset.get("effective_n_holdings", 50.0))
            cp_hhi_val = float(cp_asset.get("hhi", 200.0))
            cp_sloan_grade = str(cp_asset.get("sloan_quality_grade", "MEDIA"))
            cp_sloan_rat = float(cp_asset.get("sloan_accrual_ratio", 0.0))
            cp_pp = float(cp_asset.get("pricing_power_score", 50.0))
            cp_eva = float(cp_asset.get("eva_spread_pct", 0.0))
            cp_trigger = str(cp_asset.get("timing_trigger", "🟡 Neutral"))
            cp_role = str(cp_asset.get("portfolio_role", "Núcleo"))
            cp_fxd = float(cp_asset.get("currency_drag_annual_pct", 0.0))

            render_html(f"""
            <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; margin-bottom:14px;">
                <div class="neo-card-sm" style="border-top:2px solid #00E5FF;">
                    <div style="font-size:9px; color:#94A3B8; text-transform:uppercase; font-weight:700;">N-Eff / Concentración</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#FFFFFF; margin-top:2px;">{cp_neff_val:.0f} Holdings <span style="font-size:10px; color:#94A3B8;">(HHI: {cp_hhi_val:.0f})</span></div>
                    <div style="font-size:10px; color:{'#FF6D00' if cp_neff_val<15 else '#00E676'};">{'Alta Concentración' if cp_neff_val<15 else 'Diversificación Sólida'}</div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid #00E676;">
                    <div style="font-size:9px; color:#94A3B8; text-transform:uppercase; font-weight:700;">Calidad Sloan (Devengo)</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#00E676; margin-top:2px;">{cp_sloan_grade} <span style="font-size:10px; color:#94A3B8;">({cp_sloan_rat:.3f})</span></div>
                    <div style="font-size:10px; color:#94A3B8;">Flujos de Caja Reales</div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid #FFC400;">
                    <div style="font-size:9px; color:#94A3B8; text-transform:uppercase; font-weight:700;">Pricing Power Score</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#FFC400; margin-top:2px;">{cp_pp:.0f} / 100</div>
                    <div style="font-size:10px; color:#94A3B8;">Poder de Fijación Precios</div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid {'#00E676' if cp_eva>=0 else '#FF2A6D'};">
                    <div style="font-size:9px; color:#94A3B8; text-transform:uppercase; font-weight:700;">Spread EVA (ROIC - ke)</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:{'#00E676' if cp_eva>=0 else '#FF2A6D'}; margin-top:2px;">{cp_eva:+.2f}%</div>
                    <div style="font-size:10px; color:#94A3B8;">Creación de Valor Económico</div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid #2979FF;">
                    <div style="font-size:9px; color:#94A3B8; text-transform:uppercase; font-weight:700;">Disparador Técnico</div>
                    <div style="font-size:13px; font-weight:800; color:#FFFFFF; margin-top:2px;">{cp_trigger}</div>
                    <div style="font-size:10px; color:#94A3B8;">RSI / Medias Móviles</div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid #B388FF;">
                    <div style="font-size:9px; color:#94A3B8; text-transform:uppercase; font-weight:700;">Rol en Cartera</div>
                    <div style="font-size:12px; font-weight:800; color:#B388FF; margin-top:2px;">{cp_role}</div>
                    <div class="neo-mono" style="font-size:10px; color:#94A3B8;">Arrastre FX: {cp_fxd:+.2f}%/a</div>
                </div>
            </div>
            """)

            engine_cockpit = IndexValuationEngine(rf_rate=param_rf, target_erp=param_erp, base_terminal_growth=param_g, crp_multiplier=param_crp_mult)
            cp_ff_data = engine_cockpit.get_football_field_data(cp_asset)
            cp_bands = cp_ff_data["bands"]

            cp_ff_fig = go.Figure()
            for b in cp_bands:
                b_name = b.get("method", b.get("model", "Banda"))
                b_low = float(b.get("min", b.get("low", 0.0))) / cur_rate
                b_high = float(b.get("max", b.get("high", 0.0))) / cur_rate
                b_base = float(b.get("base", 0.0)) / cur_rate
                b_col = b.get("color", "#00E5FF")
                r_int = int(b_col[1:3], 16) if len(b_col) >= 7 else 0
                g_int = int(b_col[3:5], 16) if len(b_col) >= 7 else 229
                b_int = int(b_col[5:7], 16) if len(b_col) >= 7 else 255
                cp_ff_fig.add_trace(go.Bar(
                    y=[b_name],
                    x=[max(0.1, b_high - b_low)],
                    base=[b_low],
                    orientation='h',
                    marker=dict(color=f"rgba({r_int},{g_int},{b_int},0.35)", line=dict(color=b_col, width=1.5)),
                    showlegend=False,
                    hoverinfo="text",
                    text=f"{b_name}: {b_low:,.1f} - {b_high:,.1f} {cur_sym}"
                ))
                cp_ff_fig.add_trace(go.Scatter(
                    y=[b_name],
                    x=[b_base],
                    mode="markers",
                    marker=dict(color=b_col, size=7, symbol="diamond"),
                    showlegend=False,
                    hoverinfo="skip"
                ))

            cp_ff_fig.add_vline(x=cp_price, line=dict(color="#FF2A6D", width=2, dash="dash"), annotation_text="Precio", annotation_font=dict(color="#FF2A6D", size=9))
            cp_ff_fig.add_vline(x=float(cp_asset.get("intrinsic_value_composite", cp_price * cur_rate)) / cur_rate, line=dict(color="#00E676", width=2), annotation_text="Compuesto", annotation_font=dict(color="#00E676", size=9))

            cp_ff_fig.update_layout(
                height=260,
                margin=dict(t=15, l=10, r=15, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(34,39,48,0.65)",
                xaxis=dict(title=f"Valor ({cur_sym})", gridcolor="#2E3644", color="#8C9BAE"),
                yaxis=dict(color="#FFFFFF", autorange="reversed", tickfont=dict(size=9))
            )
            render_plotly_chart(cp_ff_fig, use_container_width=True)

            col_b1, col_b2 = st.columns(2)
            with col_b1:
                cp_mc_res = engine_cockpit.run_monte_carlo_index(cp_asset, num_sims=3000)
                factsheet_html = generate_one_page_factsheet_html(cp_asset, cp_mc_res)
                st.download_button(
                    label="📄 Descargar One-Page Factsheet (HTML)",
                    data=factsheet_html,
                    file_name=f"Factsheet_{active_cp_ticker}_{datetime.datetime.now().strftime('%Y%m%d')}.html",
                    mime="text/html",
                    use_container_width=True
                )
            with col_b2:
                if st.button("🔍 Abrir Radiografía 360° Completa", key="btn_goto_tab2_from_cockpit", use_container_width=True):
                    jump_to_radiografia_360(active_cp_ticker, switch_tab=True)



# =============================================================================
# TAB 2: 🔍 RADIOGRAFÍA 360°, SIMULADOR WHAT-IF Y PLAN DCA
# =============================================================================
elif active_tab == "🎯 Radiografía 360°":
    st.markdown("### 🔍 Radiografía Fundamental 360°, Simulador What-If & Plan DCA")
    # Buscador Inteligente Bilingüe y Rápido de Activos
    col_t2_srch, col_t2_clr = st.columns([3.4, 0.6])
    with col_t2_srch:
        t2_search_kw = st.text_input(
            "🔍 Búsqueda Inteligente de Activo (por fragmento, país, sector, temática o ticker):",
            value=st.session_state.get("tab2_search_query", ""),
            placeholder="Escribe 'semic', 'salud', 'brasil', 'div', 'ibex', 'tech', 'clean energy'...",
            key="tab2_search_box"
        )
        if t2_search_kw != st.session_state.get("tab2_search_query", ""):
            st.session_state["tab2_search_query"] = t2_search_kw
            st.rerun()
    with col_t2_clr:
        st.write("")
        if st.button("Limpiar Búsqueda", key="btn_clear_t2_srch", use_container_width=True):
            st.session_state["tab2_search_query"] = ""
            st.session_state["tab2_search_box"] = ""
            st.rerun()

    active_t2_kw = st.session_state.get("tab2_search_query", "").strip()
    if active_t2_kw:
        matched_t2_df = smart_search_indices(val_df_active, active_t2_kw)
        if not matched_t2_df.empty:
            t2_candidate_tickers = matched_t2_df["ticker"].tolist()
            pills_show_t2 = matched_t2_df.head(6)
            p_cols_t2 = st.columns(len(pills_show_t2))
            for p_i, (_, p_r) in enumerate(pills_show_t2.iterrows()):
                s_t = p_r["ticker"]
                u_t = float(p_r.get("upside_pct", 0.0))
                sgn_t = "+" if u_t >= 0 else ""
                with p_cols_t2[p_i]:
                    if st.button(f"🎯 {s_t} ({sgn_t}{u_t:.0f}%)", key=f"btn_p_t2_{s_t}", use_container_width=True):
                        jump_to_radiografia_360(s_t, switch_tab=False)
        else:
            st.info(f"Sin coincidencias para '{active_t2_kw}'. Mostrando universo activo.")
            t2_candidate_tickers = available_tickers
    else:
        t2_candidate_tickers = available_tickers

    cur_sel_t = st.session_state.get("selected_ticker", "SPY")
    if cur_sel_t not in t2_candidate_tickers:
        if cur_sel_t in available_tickers:
            t2_candidate_tickers = [cur_sel_t] + [t for t in t2_candidate_tickers if t != cur_sel_t]
        else:
            cur_sel_t = t2_candidate_tickers[0] if t2_candidate_tickers else "SPY"
            st.session_state["selected_ticker"] = cur_sel_t

    def_idx = t2_candidate_tickers.index(cur_sel_t) if cur_sel_t in t2_candidate_tickers else 0
    if st.session_state.get("tab2_smart_selector") != cur_sel_t:
        st.session_state["tab2_smart_selector"] = cur_sel_t

    def _sync_tab2_selector():
        st.session_state["selected_ticker"] = st.session_state["tab2_smart_selector"]

    col_sel_asset, col_wl_btn, col_tearsheet_btn, col_factsheet_btn = st.columns([2.4, 0.8, 1.1, 1.1])
    with col_sel_asset:
        chosen_ticker = st.selectbox(
            "Seleccionar Índice / ETF a Analizar (Autocompletado Inteligente):",
            t2_candidate_tickers,
            index=def_idx,
            format_func=lambda t: ticker_to_label_map.get(t, t),
            key="tab2_smart_selector",
            on_change=_sync_tab2_selector
        )
        sel_ticker = chosen_ticker

    is_in_wl = sel_ticker in st.session_state.watchlist
    with col_wl_btn:
        st.write("")
        st.write("")
        wl_label = "⭐ En Watchlist" if is_in_wl else "☆ Añadir a Watchlist"
        if st.button(wl_label, key=f"btn_wl_toggle_{sel_ticker}", use_container_width=True):
            if is_in_wl:
                st.session_state.watchlist = [t for t in st.session_state.watchlist if t != sel_ticker]
            else:
                st.session_state.watchlist = list(dict.fromkeys(st.session_state.watchlist + [sel_ticker]))
            save_watchlist(st.session_state.watchlist)
            st.rerun()

    match_rows = val_df[val_df["ticker"] == sel_ticker]
    asset_row = match_rows.iloc[0] if not match_rows.empty else val_df_active.iloc[0]
    engine = IndexValuationEngine(rf_rate=param_rf, target_erp=param_erp, base_terminal_growth=param_g, crp_multiplier=param_crp_mult)
    
    # Calcular Monte Carlo y Descomposición
    mc_results = engine.run_monte_carlo_index(asset_row, num_sims=5000)
    dcf_bridge = engine.compute_dcf_waterfall(asset_row)
    ff_data = engine.get_football_field_data(asset_row)

    # Botones Descargar Tear Sheet y Factsheet Institucional
    with col_tearsheet_btn:
        st.write("")
        st.write("")
        tearsheet_html = generate_index_tearsheet_html(asset_row, mc_results)
        st.download_button(
            label="📄 Tear Sheet (HTML)",
            data=tearsheet_html,
            file_name=f"TearSheet_{sel_ticker}_{datetime.datetime.now().strftime('%Y%m%d')}.html",
            mime="text/html",
            use_container_width=True
        )

    with col_factsheet_btn:
        st.write("")
        st.write("")
        factsheet_html_t2 = generate_one_page_factsheet_html(asset_row, mc_results)
        st.download_button(
            label="📄 Factsheet (1 Pág)",
            data=factsheet_html_t2,
            file_name=f"Factsheet_{sel_ticker}_{datetime.datetime.now().strftime('%Y%m%d')}.html",
            mime="text/html",
            use_container_width=True
        )

    # Ficha de Cabecera Next-Gen con Anillo SVG, Píldoras Luminosas y Termómetro de Precios
    p_cur = float(asset_row.get("price", 100.0))
    p_intr = float(asset_row.get("intrinsic_value_composite", p_cur))
    p_cur_loc = p_cur / cur_rate
    p_intr_loc = p_intr / cur_rate
    buy_low_loc = float(asset_row.get("optimal_buy_zone_low", p_cur * 0.90)) / cur_rate
    buy_high_loc = float(asset_row.get("optimal_buy_zone_high", p_cur * 0.96)) / cur_rate
    stop_loc = float(asset_row.get("stop_loss_level", p_cur * 0.90)) / cur_rate
    tgt_loc = float(asset_row.get("target_price_12m", p_intr)) / cur_rate
    rr_ratio = float(asset_row.get("risk_reward_ratio", 2.5))
    rr_col = "#00E676" if rr_ratio >= 2.0 else ("#FFC400" if rr_ratio >= 1.2 else "#FF2A6D")

    u_val = float(asset_row.get("upside_pct", 0.0))
    u_col = "#00E676" if u_val >= 0 else "#FF2A6D"
    u_sgn = "+" if u_val >= 0 else ""
    verdict = str(asset_row.get("actionable_verdict", "🟡 MANTENER"))
    conf_grade = str(asset_row.get("confidence_grade", "A"))
    is_trap = bool(asset_row.get("is_value_trap", False))
    regime = str(asset_row.get("market_regime", "Tendencia Alcista"))
    eu_acc = bool(asset_row.get("eu_accessible", True))
    ucits_eq = str(asset_row.get("ucits_equivalent", ""))
    q_score_t2 = float(asset_row.get("quant_score", 70.0))

    p20_loc = float(asset_row.get("intrinsic_value_p20", p_intr * 0.88)) / cur_rate
    p80_loc = float(asset_row.get("intrinsic_value_p80", p_intr * 1.12)) / cur_rate
    mos_pct = float(asset_row.get("margin_of_safety_pct", u_val))
    moat_score = float(asset_row.get("quality_moat_score", 65.0))
    ci_spread = float(asset_row.get("confidence_interval_spread_pct", 24.0))
    dom_driver = str(asset_row.get("dominant_valuation_driver", "Múltiplo Justo Fundamental (P/E & ROIC)"))
    f_res = float(asset_row.get("factor_resilience", 60.0))
    f_gro = float(asset_row.get("factor_growth", 55.0))
    isin_val = str(asset_row.get("isin", ""))
    isin_ucits_val = str(asset_row.get("isin_ucits", ""))
    isin_us_val = str(asset_row.get("isin_us", ""))
    wkn_val = str(asset_row.get("wkn", ""))
    tr_ticker_val = str(asset_row.get("trade_republic_symbol", sel_ticker))
    ucits_p_raw = float(asset_row.get("ucits_price_eur", 0.0))
    conv_ratio = float(asset_row.get("parity_ratio", 1.0))

    cur_sym = str(asset_row.get("active_cur_sym", cur_sym))
    is_nat_t2 = bool(asset_row.get("is_ucits_native", False))
    nat_p_t2 = float(asset_row.get("native_price", p_cur))
    nat_cur_t2 = str(asset_row.get("quote_currency", "EUR" if is_nat_t2 else "USD"))
    nat_sym_t2 = "€" if nat_cur_t2 == "EUR" else "$"
    yf_sym_t2 = str(asset_row.get("yf_symbol", sel_ticker))
    if is_nat_t2:
        eu_badge = f'<span class="neo-pill" style="background:rgba(0, 230, 118, 0.18); color:#00E676; border:1px solid rgba(0,230,118,0.5);">🏛️ ETF UCITS NATIVO (DOMICILIO UE · {tr_ticker_val})</span>'
    elif eu_acc:
        eu_badge = f'<span class="neo-pill" style="background:rgba(0, 229, 255, 0.14); color:#00E5FF; border:1px solid rgba(0,229,255,0.4);">🇪🇺 APTO NORMATIVA UCITS · Réplica UE: {tr_ticker_val} ({ucits_p_raw:,.2f} €)</span>'
    else:
        eu_badge = '<span class="neo-pill" style="background:rgba(255, 42, 109, 0.14); color:#FF2A6D; border:1px solid rgba(255,42,109,0.4);">🇺🇸 DOMICILIO EE.UU. (NO UCITS / SIN KID)</span>'

    trap_badge = '<span class="neo-pill" style="background:rgba(255,109,0,0.2); color:#FF6D00; border:1px solid #FF6D00;">⚠️ ALERTA: TRAMPA DE VALOR (ROE &lt; ke)</span>' if is_trap else ''

    t2_ring_svg = build_svg_score_ring(q_score_t2, size=62)
    t2_therm_html = build_price_thermometer_html(p_cur_loc, stop_loc, buy_low_loc, buy_high_loc, tgt_loc, cur_sym)

    render_html(f"""
    <div class="neo-card" style="padding: 18px 22px; margin-bottom: 14px; background: linear-gradient(135deg, rgba(38,45,56,0.97) 0%, rgba(29,35,44,0.99) 100%);">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 14px; margin-bottom: 4px;">
            <div style="flex: 1; min-width: 300px;">
                <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 5px;">
                    <span class="neo-mono" style="font-size: 28px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.5px;">{asset_row['ticker']}</span>
                    <span class="neo-pill" style="background: rgba(179, 136, 255, 0.15); color: #B388FF; border: 1px solid rgba(179, 136, 255, 0.4); font-size: 11px;">{asset_row.get('market_cap_tier', '🏛️ Large & Mega Cap')}</span>
                    <span class="neo-pill" style="background: rgba(0, 229, 255, 0.12); color: #00E5FF; border: 1px solid rgba(0, 229, 255, 0.35); font-size: 11px;">{asset_row.get('thematic_cluster', asset_row['category'])}</span>
                    <span class="neo-pill" style="background: rgba(255, 215, 0, 0.12); color: #FFD700; border: 1px solid rgba(255, 215, 0, 0.35); font-size: 11px;">Rank #{int(asset_row.get('cluster_rank', 1))} Sector (Alfa {float(asset_row.get('sector_relative_upside_pct', 0.0)):+.1f}%)</span>
                    <span class="neo-pill" style="background: rgba(255, 255, 255, 0.05); color: #FFFFFF; border: 1px solid rgba(255, 255, 255, 0.15); font-size: 11px;">{verdict}</span>
                    <span class="neo-pill" style="background: rgba(0, 230, 118, 0.10); color: #00E676; border: 1px solid rgba(0, 230, 118, 0.28); font-size: 11px;">Convicción {conf_grade}</span>
                    {eu_badge}
                    {trap_badge}
                </div>
                <div style="font-size: 13.5px; font-weight: 600; color: #E2E8F0; margin-bottom: 6px;">
                    {asset_row['name']} <span style="font-size: 12px; font-weight: 400; color: #94A3B8;">&bull; {asset_row['region']} &bull; Beta {float(asset_row.get('beta', 1.0)):.2f} &bull; AUM ${float(asset_row.get('aum_billions', 10.0)):.1f}B</span>
                </div>
                <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 11.5px; color: #94A3B8;">
                    <span>Cotización Bolsa ({yf_sym_t2}): <strong class="neo-mono" style="color: #FFFFFF;">{nat_p_t2:,.2f} {nat_sym_t2}</strong></span>
                    <span>&bull;</span>
                    <span>Cotización Bróker UE ({tr_ticker_val} · XETRA): <strong class="neo-mono" style="color: #00E676;">{ucits_p_raw:,.2f} €</strong></span>
                    {f'<span>&bull; WKN: <strong class="neo-mono" style="color: #CBD5E1;">{wkn_val}</strong></span>' if wkn_val else ''}
                    <span>&bull; ISIN UCITS: <code style="background: rgba(0,0,0,0.3); color: #00E676; padding: 2px 7px; border-radius: 4px; border: 1px solid rgba(0,230,118,0.3); font-size: 11.5px;">{isin_val}</code></span>
                    <span>&bull; Moat: <strong style="color: #FFC400;">{moat_score:.0f}/100</strong></span>
                </div>
            </div>
            <div style="display: flex; align-items: center; gap: 16px; text-align: right;">
                <div>
                    <div style="display: flex; align-items: baseline; justify-content: flex-end; gap: 6px;">
                        <span class="neo-mono" style="font-size: 26px; font-weight: 800; color: #FFFFFF;">{p_cur_loc:,.2f} {cur_sym}</span>
                        <span class="neo-mono" style="font-size: 16px; font-weight: 800; color: {u_col};">({u_sgn}{u_val:.1f}%)</span>
                    </div>
                    <div style="font-size: 11.5px; color: #94A3B8; margin-top: 1px;">
                        Valor Intrínseco: <strong class="neo-mono" style="color: #00E5FF;">{p_intr_loc:,.2f} {cur_sym}</strong>
                    </div>
                </div>
                {t2_ring_svg}
            </div>
        </div>
        {t2_therm_html}
    </div>
    """)

    # Datos estructurados de los 3 Macro-Pilares y Diagnóstico Ejecutivo
    pillars_bundle = engine.get_simplified_pillars_data(asset_row)
    macro_pillars = pillars_bundle["pillars"]
    diag_dict = pillars_bundle["diagnosis"]

    # Sub-vistas de Radiografía 360° optimizadas
    t2_sub_options = [
        "📋 Ficha Ejecutiva",
        "🎯 Plan DCA & Niveles",
        "🔬 Modelos Cuantitativos"
    ]
    if "t2_sub_view_seg" not in st.session_state or st.session_state["t2_sub_view_seg"] not in t2_sub_options:
        st.session_state["t2_sub_view_seg"] = t2_sub_options[0]

    t2_active_view = st.segmented_control(
        "Sub-Vista Activo",
        options=t2_sub_options,
        key="t2_sub_view_seg",
        label_visibility="collapsed"
    )
    if not t2_active_view:
        t2_active_view = st.session_state["t2_sub_view_seg"]

    # =========================================================================
    # SUBTAB 1: FICHA EJECUTIVA & 3 PILARES SIMPLIFICADOS
    # =========================================================================
    if t2_active_view == "📋 Ficha Ejecutiva":
        # 4 Módulos Ejecutivos Unificados de Alta Densidad (Simplificación y Claridad Visual)
        ex_c1, ex_c2, ex_c3, ex_c4 = st.columns(4)
        with ex_c1:
            render_html(build_unified_exec_metric_card(
                "Objetivo & Margen",
                "🎯",
                f"{tgt_loc:,.2f} {cur_sym}",
                f"{u_sgn}{u_val:.1f}% Potencial",
                f"{mos_pct:+.1f}% (vs {p_intr_loc:,.1f}{cur_sym})",
                "Margen Seguridad",
                u_col,
                min(100, max(20, 50 + u_val * 2))
            ))
        with ex_c2:
            render_html(build_unified_exec_metric_card(
                "Rango Óptimo de Compra",
                "📥",
                f"{buy_low_loc:,.1f} - {buy_high_loc:,.1f} {cur_sym}",
                "Zona Entrada",
                f"{p20_loc:,.1f} {cur_sym}",
                "Suelo P20 (Soporte)",
                "#00E676",
                75.0
            ))
        with ex_c3:
            render_html(build_unified_exec_metric_card(
                "Gestión de Riesgo & Stop",
                "🛑",
                f"{stop_loc:,.2f} {cur_sym}",
                f"R/B {rr_ratio:.2f}x",
                "Asimétrico (Favorable)" if rr_ratio >= 1.8 else "Ajustado",
                "Perfil Riesgo",
                rr_col,
                min(100.0, rr_ratio * 30.0)
            ))
        with ex_c4:
            render_html(build_unified_exec_metric_card(
                "Foso & Creación Valor",
                "🛡️",
                f"{moat_score:.0f}/100",
                "Moat Calidad",
                f"Sloan {t2_sloan_str} · EVA {t2_eva_val:+.1f}%",
                "Auditoría",
                "#00E5FF",
                moat_score
            ))

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        # 2.1. Checklist Crítico del Comité Institucional (5 Filtros de Selección Rigurosa)
        t2_eva_val = float(asset_row.get("eva_spread_pct", 0.0))
        t2_sloan_str = str(asset_row.get("sloan_quality_grade", "MEDIA"))
        chk_margin = (u_val >= 12.0)
        chk_eva = (t2_eva_val >= 0.0)
        chk_moat = (moat_score >= 60.0)
        chk_rr = (rr_ratio >= 1.8)
        chk_sloan = ("BAJA" not in t2_sloan_str.upper())

        filters_passed = sum([chk_margin, chk_eva, chk_moat, chk_rr, chk_sloan])
        
        if filters_passed >= 4:
            comm_badge = f'<span class="neo-pill" style="background:rgba(0, 230, 118, 0.22); color:#00E676; border:1px solid #00E676; font-weight:800;">🟢 DICTAMEN: APROBADO CONVICCIÓN ALTA ({filters_passed}/5 Filtros)</span>'
            comm_desc = "Supera los filtros de margen de seguridad, foso económico, creación de valor y asimetría riesgo/beneficio."
        elif filters_passed >= 3:
            comm_badge = f'<span class="neo-pill" style="background:rgba(0, 229, 255, 0.22); color:#00E5FF; border:1px solid #00E5FF; font-weight:800;">🔵 DICTAMEN: APTO PARA ACUMULACIÓN DCA ({filters_passed}/5 Filtros)</span>'
            comm_desc = "Perfil de inversión favorable pero requiere compras periódicas escalonadas en soporte."
        else:
            comm_badge = f'<span class="neo-pill" style="background:rgba(255, 42, 109, 0.22); color:#FF2A6D; border:1px solid #FF2A6D; font-weight:800;">🔴 DICTAMEN: RECHAZADO POR RIESGO ({filters_passed}/5 Filtros)</span>'
            comm_desc = "No alcanza los umbrales mínimos de margen o calidad exigidos por el comité institucional."

        render_html(f"""
        <div class="neo-card" style="padding: 16px 20px; margin-bottom: 14px; border: 1px solid rgba(255,255,255,0.12);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid rgba(255,255,255,0.08); padding-bottom: 8px; flex-wrap: wrap; gap: 8px;">
                <div>
                    <span style="font-size: 13px; font-weight: 800; color: #FFFFFF;">🛡️ Filtro Crítico de Selección Institucional (Comité de Riesgos)</span>
                    <div style="font-size: 11px; color: #94A3B8; margin-top: 2px;">{comm_desc}</div>
                </div>
                <div>
                    {comm_badge}
                </div>
            </div>
            <div style="display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; font-size: 11px;">
                <div style="background: rgba(0,0,0,0.25); padding: 8px 10px; border-radius: 6px; border-left: 2px solid {'#00E676' if chk_margin else '#FF2A6D'};">
                    <div style="color: #94A3B8; font-size: 10px;">1. Margen (>=12%)</div>
                    <strong style="color: {'#00E676' if chk_margin else '#FF2A6D'}; font-size: 12px;">{u_val:+.1f}%</strong>
                    <div style="font-size: 9.5px; color: {'#00E676' if chk_margin else '#FF2A6D'};">{'✅ Cumplido' if chk_margin else '❌ Insuficiente'}</div>
                </div>
                <div style="background: rgba(0,0,0,0.25); padding: 8px 10px; border-radius: 6px; border-left: 2px solid {'#00E676' if chk_eva else '#FF2A6D'};">
                    <div style="color: #94A3B8; font-size: 10px;">2. Spread EVA (>0%)</div>
                    <strong style="color: {'#00E676' if chk_eva else '#FF2A6D'}; font-size: 12px;">{t2_eva_val:+.2f}%</strong>
                    <div style="font-size: 9.5px; color: {'#00E676' if chk_eva else '#FF2A6D'};">{'✅ Crea Valor' if chk_eva else '⚠️ Quema Capital'}</div>
                </div>
                <div style="background: rgba(0,0,0,0.25); padding: 8px 10px; border-radius: 6px; border-left: 2px solid {'#00E676' if chk_moat else '#FF2A6D'};">
                    <div style="color: #94A3B8; font-size: 10px;">3. Foso Moat (>=60)</div>
                    <strong style="color: {'#00E676' if chk_moat else '#FF2A6D'}; font-size: 12px;">{moat_score:.0f}/100</strong>
                    <div style="font-size: 9.5px; color: {'#00E676' if chk_moat else '#FF2A6D'};">{'✅ Foso Sólido' if chk_moat else '❌ Vulnerable'}</div>
                </div>
                <div style="background: rgba(0,0,0,0.25); padding: 8px 10px; border-radius: 6px; border-left: 2px solid {'#00E676' if chk_rr else '#FF2A6D'};">
                    <div style="color: #94A3B8; font-size: 10px;">4. Ratio R/B (>=1.8x)</div>
                    <strong style="color: {'#00E676' if chk_rr else '#FF2A6D'}; font-size: 12px;">{rr_ratio:.2f}x</strong>
                    <div style="font-size: 9.5px; color: {'#00E676' if chk_rr else '#FF2A6D'};">{'✅ Asimétrico' if chk_rr else '⚠️ Ajustado'}</div>
                </div>
                <div style="background: rgba(0,0,0,0.25); padding: 8px 10px; border-radius: 6px; border-left: 2px solid {'#00E676' if chk_sloan else '#FF2A6D'};">
                    <div style="color: #94A3B8; font-size: 10px;">5. Calidad Sloan</div>
                    <strong style="color: {'#00E676' if chk_sloan else '#FF2A6D'}; font-size: 12px;">{t2_sloan_str}</strong>
                    <div style="font-size: 9.5px; color: {'#00E676' if chk_sloan else '#FF2A6D'};">{'✅ Fiable' if chk_sloan else '⚠️ Devengo Alto'}</div>
                </div>
            </div>
        </div>
        """)

                # Ficha de Contratación & Búsqueda Directa en Bróker (Trade Republic, Scalable, MyInvestor, IBKR)
        col_tr_code, col_tr_meta = st.columns([1.5, 2.5])
        with col_tr_code:
            st.markdown("###### 📋 Código ISIN para Buscar en Bróker")
            tr_search_code = isin_ucits_val if (eu_acc and not isin_ucits_val.startswith("No")) else isin_us_val
            st.code(tr_search_code, language=None)
            st.caption("👆 Pulsa el icono de la derecha para copiar el ISIN al portapapeles.")
        with col_tr_meta:
            render_html(f"""
            <div class="neo-card-sm" style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; padding: 12px 14px; margin-top: 10px;">
                <div>
                    <div style="font-size: 10px; color: #94A3B8; text-transform: uppercase; font-weight: 700;">Ticker Trade Republic</div>
                    <div class="neo-mono" style="font-size: 15px; font-weight: 800; color: #00E676; margin-top: 2px;">{tr_ticker_val}</div>
                    <div style="font-size: 9.5px; color: #8C9BAE;">Bolsa Tradegate / XETRA</div>
                </div>
                <div>
                    <div style="font-size: 10px; color: #94A3B8; text-transform: uppercase; font-weight: 700;">Código WKN Alemán</div>
                    <div class="neo-mono" style="font-size: 15px; font-weight: 800; color: #00E5FF; margin-top: 2px;">{wkn_val}</div>
                    <div style="font-size: 9.5px; color: #8C9BAE;">Identificador Scalable / TR</div>
                </div>
                <div>
                    <div style="font-size: 10px; color: #94A3B8; text-transform: uppercase; font-weight: 700;">Estado Normativo UE</div>
                    <div class="neo-mono" style="font-size: 13px; font-weight: 800; color: {'#00E676' if eu_acc else '#FF2A6D'}; margin-top: 2px;">{'UCITS Apto Minoristas' if eu_acc else 'Solo Clientes Pro EE.UU.'}</div>
                    <div style="font-size: 9.5px; color: #8C9BAE;">{'Trade Republic / Scalable / IBKR' if eu_acc else 'Bróker EE.UU. / IBKR Pro'}</div>
                </div>
            </div>
            """)

        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

        # 2. Tarjetas de los 3 Macro-Pilares de Valoración
        col_p1, col_p2, col_p3 = st.columns(3)
        p_cards = [
            (col_p1, macro_pillars[0]),
            (col_p2, macro_pillars[1]),
            (col_p3, macro_pillars[2])
        ]
        for col_t, pil in p_cards:
            with col_t:
                pv_loc = pil["value"] / cur_rate
                pu_val = pil["upside"]
                pu_col = "#00E676" if pu_val >= 0 else "#FF2A6D"
                pu_sgn = "+" if pu_val >= 0 else ""
                pil_prog = max(12.0, min(100.0, 50.0 + pu_val * 2.0))
                render_html(f"""
                <div class="neo-card" style="padding: 16px 18px; border-top: 2px solid {pil['color']}; margin-bottom: 14px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <span style="font-size: 13px; font-weight: 800; color: #FFFFFF;">{pil['icon']} {pil['name']}</span>
                        <span class="neo-pill neo-mono" style="background: rgba(255,255,255,0.06); color: {pu_col}; border: 1px solid {pu_col};">{pu_sgn}{pu_val:.1f}%</span>
                    </div>
                    <div class="neo-mono" style="font-size: 24px; font-weight: 800; color: {pil['color']}; margin-bottom: 6px;">
                        {pv_loc:,.2f} {cur_sym}
                    </div>
                    <div style="font-size: 11px; color: #94A3B8; line-height: 1.4; margin-bottom: 10px;">
                        {pil['concept']}
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; font-size: 10px; color: #E2E8F0; background: rgba(9, 13, 22, 0.65); border: 1px solid rgba(255,255,255,0.06); border-radius: 6px; padding: 5px 10px;">
                        <span style="color:#94A3B8;">Banda Seguridad:</span>
                        <strong class="neo-mono" style="color:#FFFFFF;">{pil['min']/cur_rate:,.1f} – {pil['max']/cur_rate:,.1f} {cur_sym}</strong>
                    </div>
                    <div style="width:100%; height:3px; background:rgba(255,255,255,0.06); border-radius:2px; margin-top:10px; overflow:hidden;">
                        <div style="width:{pil_prog:.0f}%; height:100%; background:{pil['color']}; border-radius:2px;"></div>
                    </div>
                </div>
                """)

        # 2.5. Matriz de Precisión Fundamental & Múltiplos Institucionales (8 Métricas de Auditoría)
        t2_fpe = float(asset_row.get("forward_pe", 18.0))
        t2_fair_pe = float(asset_row.get("fair_pe", 18.0))
        t2_z = float(asset_row.get("valuation_z_score", 0.0))
        t2_peg = float(asset_row.get("peg_ratio", 1.8))
        t2_pegy = float(asset_row.get("pegy_ratio", 1.5))
        t2_cagr5 = float(asset_row.get("consensus_eps_cagr_5y_pct", 10.0))
        t2_fcfy = float(asset_row.get("fcf_yield_pct", 4.5))
        t2_fcfc = float(asset_row.get("fcf_ratio_pct", 85.0))
        t2_eveb = float(asset_row.get("ev_ebitda_implied", 12.5))
        t2_feveb = float(asset_row.get("fair_ev_ebitda", 13.0))
        t2_eveb_d = float(asset_row.get("ev_ebitda_discount_pct", 0.0))
        t2_tsy = float(asset_row.get("total_shareholder_yield_pct", 3.5))
        t2_div_p = float(asset_row.get("dividend_yield", 0.02)) * 100.0
        t2_bby = float(asset_row.get("buyback_yield_pct", 1.5))
        t2_irr5 = float(asset_row.get("irr_5y_expected_pct", 8.5))
        t2_ret12 = float(asset_row.get("expected_total_return_12m_pct", 8.0))
        t2_fed_bps = float(asset_row.get("earnings_yield_spread_bps", 120.0))
        t2_ierp = float(asset_row.get("implied_erp", 4.5))
        t2_bprob = float(asset_row.get("bayesian_prob_undervalued_pct", 50.0))
        t2_se = float(asset_row.get("valuation_std_error_pct", 4.0))
        t2_snr = float(asset_row.get("valuation_snr", 1.5))
        t2_pb = float(asset_row.get("price_to_book", 2.5))
        t2_jpb = float(asset_row.get("justified_pb", 2.5))

        render_html(f"""
        <div class="neo-card" style="padding: 15px 18px; margin-bottom: 14px; border: 1px solid rgba(0, 229, 255, 0.22);">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; border-bottom:1px solid rgba(255,255,255,0.07); padding-bottom:7px; flex-wrap:wrap; gap:8px;">
                <span style="font-size:12.5px; font-weight:800; color:#FFFFFF; letter-spacing:0.02em;">🎯 Matriz de Precisión Fundamental & Múltiplos Institucionales (Look-Through)</span>
                <span style="font-size:11px; color:#94A3B8;">Prob. Bayesiana Infravaloración: <strong class="neo-mono" style="color:{'#00E676' if t2_bprob>=55 else ('#FFC400' if t2_bprob>=40 else '#FF2A6D')};">{t2_bprob:.1f}%</strong> &bull; Error Estándar: <strong class="neo-mono" style="color:#00E5FF;">±{t2_se:.1f}%</strong> &bull; Ratio Señal/Ruido: <strong class="neo-mono" style="color:#FFFFFF;">{t2_snr:.2f}x</strong></span>
            </div>
            <div style="display:grid; grid-template-columns:repeat(4, 1fr); gap:10px;">
                <div class="neo-card-sm" style="border-top:2px solid {'#00E676' if t2_fair_pe>=t2_fpe else '#FF2A6D'};">
                    <div style="font-size:9.5px; color:#94A3B8; text-transform:uppercase; font-weight:700;">1. Forward P/E vs Fair P/E</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#FFFFFF; margin-top:2px;">{t2_fpe:.1f}x <span style="font-size:11px; color:#94A3B8;">vs</span> <span style="color:#00E5FF;">{t2_fair_pe:.1f}x</span></div>
                    <div style="font-size:10px; color:{'#00E676' if t2_z>=0 else '#FF2A6D'};">Z-Score Múltiplo: <strong class="neo-mono">{t2_z:+.2f}σ</strong></div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid {'#00E676' if t2_pegy<=1.5 else ('#FFC400' if t2_pegy<=2.2 else '#FF2A6D')};">
                    <div style="font-size:9.5px; color:#94A3B8; text-transform:uppercase; font-weight:700;">2. Ratio PEGY (Lynch) & PEG</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:{'#00E676' if t2_pegy<=1.5 else '#FFFFFF'}; margin-top:2px;">PEGY {t2_pegy:.2f}x <span style="font-size:10.5px; color:#94A3B8;">(PEG {t2_peg:.2f}x)</span></div>
                    <div style="font-size:10px; color:#94A3B8;">CAGR EPS 3-5Y: <strong class="neo-mono" style="color:#00E5FF;">{t2_cagr5:.1f}%/a</strong></div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid {'#00E676' if t2_fcfy>=4.5 else '#00E5FF'};">
                    <div style="font-size:9.5px; color:#94A3B8; text-transform:uppercase; font-weight:700;">3. FCF Yield Real & Conversión</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#00E676; margin-top:2px;">{t2_fcfy:.2f}% <span style="font-size:10.5px; color:#94A3B8;">({t2_fcfc:.0f}% FCF/EPS)</span></div>
                    <div style="font-size:10px; color:#94A3B8;">Flujo libre ajustado por Sloan</div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid {'#00E676' if t2_eveb_d>=0 else '#FFC400'};">
                    <div style="font-size:9.5px; color:#94A3B8; text-transform:uppercase; font-weight:700;">4. EV/EBITDA vs Fair EV/EBITDA</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#FFFFFF; margin-top:2px;">{t2_eveb:.1f}x <span style="font-size:11px; color:#94A3B8;">vs</span> <span style="color:#00E5FF;">{t2_feveb:.1f}x</span></div>
                    <div style="font-size:10px; color:{'#00E676' if t2_eveb_d>=0 else '#FF2A6D'};">Diferencial: <strong class="neo-mono">{t2_eveb_d:+.1f}%</strong></div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid #FFD700;">
                    <div style="font-size:9.5px; color:#94A3B8; text-transform:uppercase; font-weight:700;">5. Total Shareholder Yield</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#FFD700; margin-top:2px;">{t2_tsy:.2f}% / año</div>
                    <div style="font-size:10px; color:#94A3B8;">Div: <strong class="neo-mono" style="color:#FFF;">{t2_div_p:.2f}%</strong> + Buyback: <strong class="neo-mono" style="color:#FFF;">{t2_bby:.2f}%</strong></div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid {'#00E676' if t2_jpb>=t2_pb else '#B388FF'};">
                    <div style="font-size:9.5px; color:#94A3B8; text-transform:uppercase; font-weight:700;">6. P/B Actual vs Justified P/B</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#FFFFFF; margin-top:2px;">{t2_pb:.2f}x <span style="font-size:11px; color:#94A3B8;">vs</span> <span style="color:#B388FF;">{t2_jpb:.2f}x</span></div>
                    <div style="font-size:10px; color:#94A3B8;">Modelo Residual Edwards-Bell-Ohlson</div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid {'#00E676' if t2_irr5>=8.5 else '#00E5FF'};">
                    <div style="font-size:9.5px; color:#94A3B8; text-transform:uppercase; font-weight:700;">7. TIR Fundamental 5Y & Ret. 12M</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#00E676; margin-top:2px;">{t2_irr5:+.1f}% <span style="font-size:10.5px; color:#94A3B8;">CAGR 5Y</span></div>
                    <div style="font-size:10px; color:#94A3B8;">Retorno Total 12M: <strong class="neo-mono" style="color:#00E5FF;">{t2_ret12:+.1f}%</strong></div>
                </div>
                <div class="neo-card-sm" style="border-top:2px solid {'#00E676' if t2_fed_bps>=100 else '#FFC400'};">
                    <div style="font-size:9.5px; color:#94A3B8; text-transform:uppercase; font-weight:700;">8. Spread Fed Model (EY vs 10Y)</div>
                    <div class="neo-mono" style="font-size:15px; font-weight:800; color:#FFFFFF; margin-top:2px;">{t2_fed_bps:+.0f} bps</div>
                    <div style="font-size:10px; color:#94A3B8;">ERP Implícito: <strong class="neo-mono" style="color:#00E5FF;">{t2_ierp:.2f}%</strong></div>
                </div>
            </div>
        </div>
        """)

        # 3. Gráfico Horizontal de Comparación: Precio vs 3 Pilares vs Compuesto
        col_chart_pil, col_diag_box = st.columns([1.6, 1.4])
        with col_chart_pil:
            st.markdown("##### 📊 Comparación Directa de Valoración Intrínseca")
            y_pil_labels = [
                "Precio Actual",
                "1. Beneficios & Múltiplos",
                "2. Flujos Libres de Caja",
                "3. Creación de Valor",
                "🏆 VALOR COMPUESTO"
            ]
            x_pil_vals = [
                p_cur_loc,
                macro_pillars[0]["value"] / cur_rate,
                macro_pillars[1]["value"] / cur_rate,
                macro_pillars[2]["value"] / cur_rate,
                p_intr_loc
            ]
            colors_pil = ["#8C9BAE", "#00E5FF", "#00E676", "#FFC400", "#B388FF"]

            fig_pillars_bar = go.Figure()
            fig_pillars_bar.add_trace(go.Bar(
                y=y_pil_labels,
                x=x_pil_vals,
                orientation='h',
                marker=dict(color=colors_pil),
                text=[f"{v:,.2f} {cur_sym}" for v in x_pil_vals],
                textposition="outside",
                cliponaxis=False
            ))
            fig_pillars_bar.add_vline(x=p_cur_loc, line=dict(color="#FF2A6D", dash="dash", width=1.8), annotation_text="Precio Actual", annotation_position="top right", annotation_font=dict(color="#FF2A6D"))
            fig_pillars_bar.update_layout(
                height=260,
                margin=dict(t=15, l=10, r=40, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(34,39,48,0.65)",
                yaxis=dict(autorange="reversed", color="#FFFFFF", tickfont=dict(size=11)),
                xaxis=dict(title=f"Nivel en {cur_sym}", gridcolor="#2E3644", color="#8C9BAE")
            )
            render_plotly_chart(fig_pillars_bar, use_container_width=True)

        with col_diag_box:
            st.markdown("##### 📝 Diagnóstico Ejecutivo en Lenguaje Claro")
            render_html(f"""
            <div class="neo-card" style="padding: 16px 20px; margin-bottom: 12px;">
                <div style="margin-bottom: 12px; padding-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.06);">
                    <div style="font-size: 10px; color: #00E5FF; text-transform: uppercase; font-weight: 800; letter-spacing: 0.6px;">1. Diagnóstico de Valoración</div>
                    <div style="font-size: 12.5px; font-weight: 600; color: #F8FAFC; line-height: 1.45; margin-top: 2px;">{diag_dict['valuation']}</div>
                </div>
                <div style="margin-bottom: 12px; padding-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.06);">
                    <div style="font-size: 10px; color: #B388FF; text-transform: uppercase; font-weight: 800; letter-spacing: 0.6px;">2. Solvencia & Creación de Riqueza</div>
                    <div style="font-size: 12.5px; font-weight: 600; color: #F8FAFC; line-height: 1.45; margin-top: 2px;">{diag_dict['quality']}</div>
                </div>
                <div>
                    <div style="font-size: 10px; color: #00E676; text-transform: uppercase; font-weight: 800; letter-spacing: 0.6px;">3. Recomendación Operativa</div>
                    <div style="font-size: 13px; font-weight: 700; color: #00E676; line-height: 1.45; margin-top: 2px;">{diag_dict['action']}</div>
                </div>
            </div>
            """)

        # 4. Semáforo Rápido de Calidad y Seguridad (4 Verificaciones Clave)
        t2_eva_spread = float(asset_row.get("eva_spread_pct", 0.0))
        t2_sloan_grade = str(asset_row.get("sloan_quality_grade", "MEDIA"))
        t2_neff_val = float(asset_row.get("effective_n_holdings", 50.0))
        t2_timing = str(asset_row.get("timing_trigger", "🟡 Neutral"))

        col_chk1, col_chk2, col_chk3, col_chk4 = st.columns(4)
        with col_chk1:
            render_html(f"""
            <div class="neo-card-sm" style="border-left: 3px solid {'#00E676' if t2_eva_spread >= 0 else '#FF2A6D'};">
                <div style="font-size: 10px; color: #94A3B8; text-transform: uppercase; font-weight: 700;">Rentabilidad / Capital (ROIC vs ke)</div>
                <div class="neo-mono" style="font-size: 15px; font-weight: 800; color: {'#00E676' if t2_eva_spread >= 0 else '#FF2A6D'}; margin-top:2px;">Spread EVA: {t2_eva_spread:+.2f}%</div>
                <div style="font-size: 10px; color: #94A3B8;">{'Crea valor económico real' if t2_eva_spread >= 0 else 'Destruye valor o spread negativo'}</div>
            </div>
            """)
        with col_chk2:
            render_html(f"""
            <div class="neo-card-sm" style="border-left: 3px solid {'#00E676' if 'ALTA' in t2_sloan_grade else ('#FFC400' if 'MEDIA' in t2_sloan_grade else '#FF2A6D')};">
                <div style="font-size: 10px; color: #94A3B8; text-transform: uppercase; font-weight: 700;">Calidad Contable Sloan</div>
                <div class="neo-mono" style="font-size: 15px; font-weight: 800; color: #FFFFFF; margin-top:2px;">{t2_sloan_grade}</div>
                <div style="font-size: 10px; color: #94A3B8;">Devengo vs flujo de caja real</div>
            </div>
            """)
        with col_chk3:
            render_html(f"""
            <div class="neo-card-sm" style="border-left: 3px solid {'#00E676' if t2_neff_val >= 20 else '#FF6D00'};">
                <div style="font-size: 10px; color: #94A3B8; text-transform: uppercase; font-weight: 700;">Diversificación (N-Eff)</div>
                <div class="neo-mono" style="font-size: 15px; font-weight: 800; color: #FFFFFF; margin-top:2px;">{t2_neff_val:.0f} Holdings Efectivos</div>
                <div style="font-size: 10px; color: {'#00E676' if t2_neff_val >= 20 else '#FF6D00'};">{'Riesgo diversificado' if t2_neff_val >= 20 else 'Alerta concentración megacaps'}</div>
            </div>
            """)
        with col_chk4:
            render_html(f"""
            <div class="neo-card-sm" style="border-left: 3px solid #2979FF;">
                <div style="font-size: 10px; color: #94A3B8; text-transform: uppercase; font-weight: 700;">Momento Técnico de Entrada</div>
                <div class="neo-mono" style="font-size: 13px; font-weight: 800; color: #FFFFFF; margin-top:2px;">{t2_timing}</div>
                <div style="font-size: 10px; color: #94A3B8;">RSI & Medias Móviles 50/200D</div>
            </div>
            """)

        # 5. Desglose Estructural del Índice (Holdings, Sectores y Países)
        st.markdown("---")
        st.markdown("##### 🔬 Composición Real del Índice Subyacente")
        col_c1, col_c2, col_c3 = st.columns(3)

        with col_c1:
            st.markdown("###### 🏢 Principales Holdings (Top 10)")
            try:
                raw_h = asset_row.get("top_holdings_json", "[]")
                h_list = json.loads(raw_h) if isinstance(raw_h, str) else (raw_h or [])
            except Exception:
                h_list = []
            if h_list:
                h_df = pd.DataFrame(h_list).head(10)
                h_bar_fig = px.bar(
                    h_df,
                    x="weight_pct",
                    y="symbol",
                    orientation='h',
                    color_discrete_sequence=["#00E5FF"],
                    text=h_df["weight_pct"].apply(lambda x: f"{x:.1f}%")
                )
                h_bar_fig.update_layout(
                    height=250,
                    margin=dict(t=10, l=10, r=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(34,39,48,0.65)",
                    xaxis=dict(title="Peso (%)", gridcolor="#2E3644", color="#8C9BAE"),
                    yaxis=dict(autorange="reversed", color="#FFFFFF")
                )
                render_plotly_chart(h_bar_fig, use_container_width=True)
                st.dataframe(h_df[["symbol", "name", "weight_pct"]], hide_index=True, use_container_width=True)

        with col_c2:
            st.markdown("###### 🏭 Ponderación Sectorial")
            try:
                raw_sec = asset_row.get("sector_weights_json", "{}")
                sec_dict = json.loads(raw_sec) if isinstance(raw_sec, str) else (raw_sec or {})
            except Exception:
                sec_dict = {}
            if sec_dict:
                sec_df = pd.DataFrame([{"Sector": k.replace("_", " ").title(), "Peso (%)": float(v)} for k, v in sec_dict.items() if float(v) > 0.5])
                sec_fig = px.pie(sec_df, names="Sector", values="Peso (%)", hole=0.45, color_discrete_sequence=px.colors.qualitative.Dark24)
                sec_fig.update_layout(
                    height=250,
                    margin=dict(t=10, l=10, r=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#FFFFFF", size=10)
                )
                render_plotly_chart(sec_fig, use_container_width=True)
                st.dataframe(sec_df.sort_values("Peso (%)", ascending=False), hide_index=True, use_container_width=True)

        with col_c3:
            st.markdown("###### 🌍 Exposición Geográfica")
            try:
                raw_geo = asset_row.get("country_weights_json", "{}")
                geo_dict = json.loads(raw_geo) if isinstance(raw_geo, str) else (raw_geo or {})
            except Exception:
                geo_dict = {}

            if geo_dict:
                geo_rows = []
                for k, v in geo_dict.items():
                    w_f = float(v)
                    if w_f > 0.1:
                        iso = get_country_iso3(k)
                        geo_rows.append({"País": k, "ISO-3": iso or "—", "Peso (%)": round(w_f, 1)})
                geo_df = pd.DataFrame(geo_rows).sort_values("Peso (%)", ascending=False)

                top_countries = geo_df.head(8)
                bar_geo_fig = go.Figure(go.Bar(
                    x=top_countries["Peso (%)"],
                    y=top_countries["País"],
                    orientation="h",
                    marker=dict(color="#00E5FF", line=dict(color="#00B0FF", width=1)),
                    text=[f"{v:.1f}%" for v in top_countries["Peso (%)"]],
                    textposition="outside",
                    cliponaxis=False
                ))
                bar_geo_fig.update_layout(
                    height=250,
                    margin=dict(t=10, l=10, r=25, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(34,39,48,0.65)",
                    yaxis=dict(autorange="reversed", color="#FFFFFF", tickfont=dict(size=10)),
                    xaxis=dict(title="Peso (%)", gridcolor="#2E3644", color="#8C9BAE")
                )
                render_plotly_chart(bar_geo_fig, use_container_width=True)
                st.dataframe(geo_df, hide_index=True, use_container_width=True)

        # Módulo de Comparativa Instantánea contra Pares Directos de su mismo Sector / Cluster
        cur_cluster_t2 = str(asset_row.get("thematic_cluster", ""))
        if cur_cluster_t2 and "thematic_cluster" in val_df_active.columns:
            st.markdown("---")
            st.markdown(f"##### 🏆 Comparativa Directa contra Pares del Sector: **{cur_cluster_t2}**")
            peers_df = val_df_active[val_df_active["thematic_cluster"] == cur_cluster_t2].copy()
            peers_df["_sort_p"] = peers_df["quant_score"] * 0.55 + np.clip(peers_df["upside_pct"], -30.0, 50.0) * 0.45
            peers_df = peers_df.sort_values("_sort_p", ascending=False)

            top_peers_pills = peers_df.head(8)
            peer_btn_cols = st.columns(len(top_peers_pills))
            for idx_p, (_, pr) in enumerate(top_peers_pills.iterrows()):
                ptk = pr["ticker"]
                pup = float(pr["upside_pct"])
                is_cur_p = (ptk == sel_ticker)
                lbl_p = f"{'★ ' if is_cur_p else ''}{ptk} ({pup:+.1f}%)"
                with peer_btn_cols[idx_p]:
                    if st.button(lbl_p, key=f"btn_t2_peer_{ptk}", use_container_width=True, type="primary" if is_cur_p else "secondary"):
                        if not is_cur_p:
                            jump_to_radiografia_360(ptk, switch_tab=False)

            peers_disp = peers_df.head(10).copy()
            peers_disp["price_loc"] = peers_disp["price"] / cur_rate
            peers_disp["iv_loc"] = peers_disp["intrinsic_value_composite"] / cur_rate
            peers_disp["roe_pct"] = peers_disp["implied_roe"] * 100.0
            peers_disp["div_pct"] = peers_disp["dividend_yield"] * 100.0

            st.dataframe(
                peers_disp[[
                    "cluster_rank", "ticker", "isin", "name", "price_loc", "iv_loc",
                    "upside_pct", "sector_relative_upside_pct", "forward_pe", "fair_pe",
                    "roe_pct", "div_pct", "quant_score", "actionable_verdict"
                ]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "cluster_rank": st.column_config.NumberColumn("Rank #", format="#%d", width="small"),
                    "ticker": st.column_config.TextColumn("Ticker", width="small"),
                    "isin": st.column_config.TextColumn("ISIN", width="medium"),
                    "name": st.column_config.TextColumn("Nombre del Índice / ETF", width="medium"),
                    "price_loc": st.column_config.NumberColumn(f"Precio ({cur_sym})", format=f"{cur_sym}%.2f"),
                    "iv_loc": st.column_config.NumberColumn(f"Valor Justo ({cur_sym})", format=f"{cur_sym}%.2f"),
                    "upside_pct": st.column_config.ProgressColumn("Upside (%)", min_value=-35.0, max_value=45.0, format="%+.1f%%"),
                    "sector_relative_upside_pct": st.column_config.NumberColumn("Alfa vs Sector", format="%+.1f%%"),
                    "forward_pe": st.column_config.NumberColumn("Fwd P/E", format="%.1fx"),
                    "fair_pe": st.column_config.NumberColumn("Fair P/E", format="%.1fx"),
                    "roe_pct": st.column_config.NumberColumn("ROE (%)", format="%.1f%%"),
                    "div_pct": st.column_config.NumberColumn("Yield (%)", format="%.2f%%"),
                    "quant_score": st.column_config.ProgressColumn("Quant Score", min_value=0.0, max_value=100.0, format="%.1f"),
                    "actionable_verdict": st.column_config.TextColumn("Veredicto Mesa", width="medium")
                }
            )

    # =========================================================================
    # SUBTAB 2: PLAN PRÁCTICO DE COMPRA (DCA & NIVELES OPERATIVOS)
    # =========================================================================
    elif t2_active_view == "🎯 Plan DCA & Niveles":
        col_p_left, col_p_right = st.columns([1.1, 1.1])

        with col_p_left:
            st.markdown("#### 🎯 Plan DCA en 3 Tramos con Gestión de Liquidez")
            st.caption(f"Calcula las órdenes escalonadas de compra según el capital disponible ({cur_code}).")
            pos_capital = st.number_input(
                f"Capital destinado a esta Posición ({cur_sym})",
                min_value=500.0,
                max_value=float(user_capital),
                value=min(10000.0, float(user_capital)),
                step=1000.0,
                key=f"num_pos_cap_{sel_ticker}"
            )
            
            plan_res = engine.calculate_3_tranche_plan(asset_row, capital=pos_capital, currency_rate=cur_rate, currency_sym=cur_sym)
            tranches_df = plan_res["tranches_df"]
            p_summ = plan_res["summary"]

            st.dataframe(tranches_df, hide_index=True, use_container_width=True)

            render_html(f"""
            <div class="neo-card" style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; padding: 14px 16px; margin-top: 8px; margin-bottom: 12px;">
                <div>
                    <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Inversión / Reserva Efectivo</div>
                    <div class="neo-mono" style="font-size: 16px; font-weight: 800; color: #FFFFFF;">{p_summ['total_invested']:,.0f} {cur_sym}</div>
                    <div style="font-size: 11px; color: #FFC400;">Reserva Liquidez: <strong class="neo-mono">{p_summ['cash_reserve']:,.0f} {cur_sym}</strong></div>
                </div>
                <div>
                    <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Nivel Stop Loss</div>
                    <div class="neo-mono" style="font-size: 16px; font-weight: 800; color: #FF2A6D;">{p_summ['stop_loss_level']:,.2f} {cur_sym}</div>
                    <div style="font-size: 11px; color: #FF2A6D;">Riesgo Máximo: <strong class="neo-mono">-{p_summ['max_stop_risk']:,.0f} {cur_sym}</strong></div>
                </div>
                <div>
                    <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Precio Objetivo 12M</div>
                    <div class="neo-mono" style="font-size: 16px; font-weight: 800; color: #00E676;">{p_summ['target_price_12m']:,.2f} {cur_sym}</div>
                    <div style="font-size: 11px; color: #00E676;">Ganancia Esperada: <strong class="neo-mono">+{p_summ['target_gain']:,.0f} {cur_sym}</strong></div>
                </div>
                <div>
                    <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Asimetría R/B & Dividendos</div>
                    <div class="neo-mono" style="font-size: 16px; font-weight: 800; color: #00E5FF;">{p_summ['risk_reward_ratio']:.2f}x</div>
                    <div style="font-size: 11px; color: #FFD700;">Flujo Dividendo: <strong class="neo-mono">{p_summ['annual_div_cash']:,.0f} {cur_sym}/año</strong></div>
                </div>
            </div>
            """)

            # Ficha de Ejecución de Orden para Trade Republic / Scalable
            st.markdown("##### 📋 Ficha de Orden Lista para Ejecutar en Bróker (Trade Republic / Scalable / IBKR)")
            tr1_alloc = pos_capital * 0.40
            tr2_alloc = pos_capital * 0.35
            tr3_alloc = pos_capital * 0.25
            tr1_shares = max(1, int(tr1_alloc / max(0.01, p_cur_loc)))
            tr2_shares = max(1, int(tr2_alloc / max(0.01, buy_low_loc)))
            tr3_shares = max(1, int(tr3_alloc / max(0.01, stop_loc)))

            render_html(f"""
            <div class="neo-card" style="padding: 16px 20px; border: 1px solid rgba(0, 230, 118, 0.35); background: linear-gradient(135deg, rgba(30,35,43,0.92) 0%, rgba(20,24,30,0.95) 100%); margin-bottom: 12px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; border-bottom:1px solid rgba(255,255,255,0.08); padding-bottom:8px;">
                    <div>
                        <span style="font-size:11px; color:#94A3B8; text-transform:uppercase; font-weight:700;">Ticket de Ejecución:</span>
                        <strong class="neo-mono" style="color:#00E676; font-size:15px; margin-left:6px;">{sel_ticker} ({tr_ticker_val})</strong>
                    </div>
                    <div>
                        <span style="font-size:11px; color:#CBD5E1;">Bolsa: <strong style="color:#FFFFFF;">XETRA / Tradegate</strong> &bull; Tipo: <strong style="color:#00E5FF;">Orden Limitada</strong></span>
                    </div>
                </div>
                <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; font-size:11px;">
                    <div style="background:rgba(0,0,0,0.3); padding:9px 12px; border-radius:6px; border:1px solid rgba(0,230,118,0.25);">
                        <div style="color:#00E676; font-weight:700;">Tramo 1 (Entrada Inmediata)</div>
                        <div class="neo-mono" style="color:#FFFFFF; font-size:14px; font-weight:800; margin-top:2px;">{tr1_shares} acc. @ {p_cur_loc:,.2f} {cur_sym}</div>
                        <div style="color:#94A3B8; font-size:10px;">Total: {tr1_shares * p_cur_loc:,.0f} {cur_sym} (40% pos.)</div>
                    </div>
                    <div style="background:rgba(0,0,0,0.3); padding:9px 12px; border-radius:6px; border:1px solid rgba(0,229,255,0.25);">
                        <div style="color:#00E5FF; font-weight:700;">Tramo 2 (Suelo P20)</div>
                        <div class="neo-mono" style="color:#FFFFFF; font-size:14px; font-weight:800; margin-top:2px;">{tr2_shares} acc. @ {buy_low_loc:,.2f} {cur_sym}</div>
                        <div style="color:#94A3B8; font-size:10px;">Total: {tr2_shares * buy_low_loc:,.0f} {cur_sym} (35% pos.)</div>
                    </div>
                    <div style="background:rgba(0,0,0,0.3); padding:9px 12px; border-radius:6px; border:1px solid rgba(255,196,0,0.25);">
                        <div style="color:#FFC400; font-weight:700;">Tramo 3 (Margen P10)</div>
                        <div class="neo-mono" style="color:#FFFFFF; font-size:14px; font-weight:800; margin-top:2px;">{tr3_shares} acc. @ {stop_loc:,.2f} {cur_sym}</div>
                        <div style="color:#94A3B8; font-size:10px;">Total: {tr3_shares * stop_loc:,.0f} {cur_sym} (25% pos.)</div>
                    </div>
                </div>
            </div>
            """)

            order_ticket_text = f"""--- TICKET DE ORDEN TRADE REPUBLIC / SCALABLE ---
Activo: {asset_row['name']}
Ticker TR: {tr_ticker_val} | ISIN: {isin_val} | WKN: {wkn_val}
Bolsa: XETRA / Tradegate
Cotización Bróker Actual: {p_cur_loc:,.2f} {cur_sym}
Tramo 1 (Entrada Actual): Comprar {tr1_shares} títulos a límite {p_cur_loc:,.2f} {cur_sym} (Inversión: {tr1_shares * p_cur_loc:,.0f} {cur_sym})
Tramo 2 (Suelo P20): Comprar {tr2_shares} títulos a límite {buy_low_loc:,.2f} {cur_sym} (Inversión: {tr2_shares * buy_low_loc:,.0f} {cur_sym})
Tramo 3 (Margen Extremo): Comprar {tr3_shares} títulos a límite {stop_loc:,.2f} {cur_sym} (Inversión: {tr3_shares * stop_loc:,.0f} {cur_sym})
Nivel de Stop Loss: {stop_loc:,.2f} {cur_sym}
Precio Objetivo Fundamental 12M: {tgt_loc:,.2f} {cur_sym} (+{u_val:.1f}%)"""
            st.code(order_ticket_text, language=None)
            st.caption("👆 Pulsa el icono de la derecha para copiar los parámetros completos de la orden.")

            # Características Estructurales (TER, Réplica y Dividendos)
            st.markdown("##### 🏛️ Ficha de Costes y Réplica del ETF")
            div_data = engine.compute_dividend_impact_breakdown(asset_row)
            repl_type = get_etf_replication_type(sel_ticker)
            ter_ratio = get_expense_ratio(sel_ticker, str(asset_row.get("category", "")))

            col_cf1, col_cf2 = st.columns(2)
            with col_cf1:
                render_html(f"""
                <div class="neo-card-sm" style="margin-bottom: 8px; border-left: 3px solid #00E5FF;">
                    <div style="font-size: 10px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Modalidad de Réplica</div>
                    <div style="font-size: 14px; font-weight: 800; color: #00E5FF; margin-top: 2px;">{repl_type}</div>
                    <div style="font-size: 10px; color: #94A3B8;">{'Separación de activos con depositario' if 'Física' in repl_type else 'Contrato de permuta financiera (Swap)'}</div>
                </div>
                """)
            with col_cf2:
                render_html(f"""
                <div class="neo-card-sm" style="margin-bottom: 8px; border-left: 3px solid #B388FF;">
                    <div style="font-size: 10px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Comisión de Gestión (TER)</div>
                    <div class="neo-mono" style="font-size: 14px; font-weight: 800; color: #B388FF; margin-top: 2px;">{ter_ratio*100:.2f}% / año</div>
                    <div style="font-size: 10px; color: #94A3B8;">Impacto ex-dividendo: +{div_data['gross_dividend_points']:.2f} pts</div>
                </div>
                """)

        with col_p_right:
            st.markdown("#### 🎛️ Simulador What-If Interactivo")
            st.caption("Modifica las hipótesis macro clave y observa el impacto directo en el valor intrínseco.")
            col_w1, col_w2, col_w3 = st.columns(3)
            with col_w1:
                w_growth = st.slider("Crec. EPS (%)", min_value=-5.0, max_value=25.0, value=float(asset_row.get("g_stage1", 0.035)*100.0), step=0.5, key=f"sl_g_{sel_ticker}") / 100.0
            with col_w2:
                w_pe = st.slider("Fair P/E", min_value=8.0, max_value=35.0, value=float(asset_row.get("fair_pe", 18.0)), step=0.5, key=f"sl_pe_{sel_ticker}")
            with col_w3:
                w_ke = st.slider("Coste ke (%)", min_value=5.0, max_value=15.0, value=float(asset_row.get("cost_of_equity", 0.08)*100.0), step=0.2, key=f"sl_ke_{sel_ticker}") / 100.0

            whatif_res = engine.compute_custom_what_if(asset_row, custom_eps_growth=w_growth, custom_target_pe=w_pe, custom_ke=w_ke)
            w_intr_loc = whatif_res["custom_intrinsic"] / cur_rate
            w_ups = whatif_res["custom_upside_pct"]
            w_col = "#00E676" if w_ups >= 0 else "#FF2A6D"
            w_sgn = "+" if w_ups >= 0 else ""
            d_val_loc = whatif_res["delta_vs_base"] / cur_rate
            d_pct = whatif_res["delta_pct"]
            d_sgn = "+" if d_val_loc >= 0 else ""

            render_html(f"""
            <div class="neo-card" style="padding: 15px 18px; margin-bottom: 14px;">
                <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255,255,255,0.10); padding-bottom: 8px; margin-bottom: 8px;">
                    <div>
                        <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Valor Intrínseco What-If</div>
                        <div class="neo-mono" style="font-size: 22px; font-weight: 800; color: #00E5FF;">{w_intr_loc:,.2f} {cur_sym}</div>
                    </div>
                    <div style="text-align: right;">
                        <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Upside What-If</div>
                        <div class="neo-mono" style="font-size: 20px; font-weight: 800; color: {w_col};">{w_sgn}{w_ups:.1f}%</div>
                    </div>
                </div>
                <div style="font-size: 12px; color: #E2E8F0; margin-bottom: 10px;">
                    Sensibilidad vs Caso Base: <strong class="neo-mono" style="color: {'#00E676' if d_val_loc>=0 else '#FF2A6D'};">{d_sgn}{d_val_loc:,.2f} {cur_sym} ({d_sgn}{d_pct:.1f}%)</strong>
                </div>
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 11px; color: #CBD5E1;">
                    <div class="neo-card-sm" style="padding:6px 8px; text-align:center;">P/E Justo: <strong class="neo-mono" style="color:#FFF;">{whatif_res['custom_pe_val']/cur_rate:,.1f}</strong></div>
                    <div class="neo-card-sm" style="padding:6px 8px; text-align:center;">DCF Flujos: <strong class="neo-mono" style="color:#FFF;">{whatif_res['custom_dcf_val']/cur_rate:,.1f}</strong></div>
                    <div class="neo-card-sm" style="padding:6px 8px; text-align:center;">Residual Inc.: <strong class="neo-mono" style="color:#FFF;">{whatif_res['custom_ri_val']/cur_rate:,.1f}</strong></div>
                </div>
            </div>
            """)

            # Proyección de Interés Compuesto a 10 Años
            st.markdown(f"##### 🚀 Proyección Patrimonial a 10 Años ({pos_capital:,.0f} {cur_sym})")
            wealth_df = engine.project_wealth_compounding(pos_capital, asset_row, years=10)

            w_plot_fig = go.Figure()
            w_plot_fig.add_trace(go.Scatter(x=wealth_df["Año"], y=wealth_df["Escenario Bull (P90)"], mode="lines+markers", name="Bull (P90)", line=dict(color="#00E676", width=2)))
            w_plot_fig.add_trace(go.Scatter(x=wealth_df["Año"], y=wealth_df["Escenario Base"], mode="lines+markers", name="Base (Consenso)", line=dict(color="#00E5FF", width=2.5)))
            w_plot_fig.add_trace(go.Scatter(x=wealth_df["Año"], y=wealth_df["Escenario Bear (P10)"], mode="lines+markers", name="Bear (P10)", line=dict(color="#FF2A6D", width=1.8, dash="dash")))

            w_plot_fig.update_layout(
                height=260,
                margin=dict(t=15, l=10, r=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(34,39,48,0.65)",
                xaxis=dict(gridcolor="#2E3644", color="#8C9BAE"),
                yaxis=dict(title=f"Capital ({cur_sym})", gridcolor="#2E3644", color="#8C9BAE"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            render_plotly_chart(w_plot_fig, use_container_width=True)

        # Gráfico Técnico de Niveles Operativos
        st.markdown("---")
        st.markdown("##### 📈 Gráfico Técnico de Precios con Zonas de Compra y Stop-Loss")
        hist_sub = price_history_df[price_history_df["ticker"] == sel_ticker].copy()
        if not hist_sub.empty and len(hist_sub) >= 20:
            hist_sub["date"] = pd.to_datetime(hist_sub["date"])
            hist_sub = hist_sub.sort_values("date")
            hist_sub["close_loc"] = hist_sub["close"] / cur_rate
            hist_sub["sma50"] = hist_sub["close_loc"].rolling(50, min_periods=5).mean()
            hist_sub["sma200"] = hist_sub["close_loc"].rolling(200, min_periods=10).mean()

            tech_fig = go.Figure()
            tech_fig.add_trace(go.Scatter(x=hist_sub["date"], y=hist_sub["close_loc"], mode="lines", name="Precio de Cierre", line=dict(color="#00E5FF", width=2)))
            if "sma50" in hist_sub.columns and not hist_sub["sma50"].isna().all():
                tech_fig.add_trace(go.Scatter(x=hist_sub["date"], y=hist_sub["sma50"], mode="lines", name="SMA 50D", line=dict(color="#FFC400", width=1.5)))
            if "sma200" in hist_sub.columns and not hist_sub["sma200"].isna().all():
                tech_fig.add_trace(go.Scatter(x=hist_sub["date"], y=hist_sub["sma200"], mode="lines", name="SMA 200D", line=dict(color="#B388FF", width=1.5, dash="dash")))

            # Niveles horizontales clave
            tech_fig.add_hline(y=stop_loc, line=dict(color="#FF2A6D", dash="dash", width=1.8), annotation_text=f"Stop Chandelier: {stop_loc:,.2f} {cur_sym}", annotation_position="bottom right", annotation_font=dict(color="#FF2A6D"))
            tech_fig.add_hline(y=tgt_loc, line=dict(color="#00E676", dash="dash", width=1.8), annotation_text=f"Target 12M: {tgt_loc:,.2f} {cur_sym}", annotation_position="top right", annotation_font=dict(color="#00E676"))

            tech_fig.update_layout(
                height=340,
                margin=dict(t=20, l=10, r=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(34,39,48,0.65)",
                xaxis=dict(gridcolor="#2E3644", color="#8C9BAE"),
                yaxis=dict(title=f"Precio ({cur_sym})", gridcolor="#2E3644", color="#8C9BAE"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF"))
            )
            render_plotly_chart(tech_fig, use_container_width=True)
        else:
            st.info("Datos históricos diarios en proceso de sincronización para este índice.")

    # =========================================================================
    # SUBTAB 3: AUDITORÍA CUANTITATIVA & MODELOS DETALLADOS
    # =========================================================================
    elif t2_active_view == "🔬 Modelos Cuantitativos":
        val_view_choice = st.radio(
            "Seleccionar Perspectiva de Análisis Cuantitativo:",
            [
                "📊 Football Field Completo (7 Modelos & Rangos)",
                "🌪️ Curva de Abanico Probabilístico (Fan Chart 5 Años)",
                "🎲 Simulación Monte Carlo (5.000 Iteraciones) & Sensibilidad 2D",
                "🧱 Desglose DCF Waterfall (Flujos Explícitos vs Terminal)",
                "🧬 Huella Factorial DNA (Radar de Factores)"
            ],
            horizontal=True
        )

        if "Football Field" in val_view_choice:
            col_ff, col_br = st.columns([3, 2])
            with col_ff:
                st.markdown("##### 🏈 Valuation Football Field (Rangos por Modelo)")
                ff_bands = ff_data["bands"]
                ff_fig = go.Figure()

                y_labels = [b.get("method", b.get("model", f"Banda {idx+1}")) for idx, b in enumerate(ff_bands)]
                x_min = [float(b.get("min", b.get("low", 0.0))) / cur_rate for b in ff_bands]
                x_base = [float(b.get("base", 0.0)) / cur_rate for b in ff_bands]
                x_max = [float(b.get("max", b.get("high", 0.0))) / cur_rate for b in ff_bands]
                colors_band = [b.get("color", "#00E5FF") for b in ff_bands]

                for i in range(len(y_labels)):
                    c_hex = colors_band[i]
                    r_int = int(c_hex[1:3], 16) if len(c_hex) >= 7 else 0
                    g_int = int(c_hex[3:5], 16) if len(c_hex) >= 7 else 229
                    b_int = int(c_hex[5:7], 16) if len(c_hex) >= 7 else 255
                    ff_fig.add_trace(go.Bar(
                        y=[y_labels[i]],
                        x=[max(0.1, x_max[i] - x_min[i])],
                        base=[x_min[i]],
                        orientation='h',
                        marker=dict(color=f"rgba({r_int},{g_int},{b_int},0.35)", line=dict(color=c_hex, width=1.5)),
                        showlegend=False,
                        hoverinfo="text",
                        text=f"Rango: {x_min[i]:,.1f} - {x_max[i]:,.1f} {cur_sym} (Base: {x_base[i]:,.1f})"
                    ))
                    ff_fig.add_trace(go.Scatter(
                        y=[y_labels[i]],
                        x=[x_base[i]],
                        mode="markers",
                        marker=dict(color=c_hex, size=8, symbol="diamond", line=dict(color="#FFFFFF", width=1)),
                        showlegend=False,
                        hoverinfo="skip"
                    ))

                ff_fig.add_vline(x=p_cur_loc, line=dict(color="#FF2A6D", width=2.5, dash="dash"), annotation_text=f"Precio: {p_cur_loc:,.2f} {cur_sym}", annotation_position="top right", annotation_font=dict(color="#FF2A6D"))
                ff_fig.add_vline(x=p_intr_loc, line=dict(color="#00E676", width=2.5), annotation_text=f"Compuesto: {p_intr_loc:,.2f} {cur_sym}", annotation_position="bottom right", annotation_font=dict(color="#00E676"))

                ff_fig.update_layout(
                    height=360,
                    margin=dict(t=25, l=10, r=20, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(34,39,48,0.65)",
                    xaxis=dict(title=f"Valor Intrínseco ({cur_sym})", gridcolor="#2E3644", color="#8C9BAE"),
                    yaxis=dict(color="#FFFFFF", autorange="reversed", tickfont=dict(size=10))
                )
                render_plotly_chart(ff_fig, use_container_width=True)

            with col_br:
                st.markdown("##### 🏛️ Desglose de los 7 Modelos Específicos")
                w_dict = {"pe": 0.20, "dcf": 0.22, "sotp": 0.18, "cape": 0.15, "ri": 0.12, "yield": 0.10, "cfroi": 0.03}

                v_pe = float(asset_row.get("intrinsic_pe", p_cur)) / cur_rate
                v_dcf = float(asset_row.get("intrinsic_dcf", p_cur)) / cur_rate
                v_sotp = float(asset_row.get("intrinsic_sotp", p_cur)) / cur_rate
                v_cape = float(asset_row.get("intrinsic_cape", p_cur)) / cur_rate
                v_ri = float(asset_row.get("intrinsic_ri", p_cur)) / cur_rate
                v_yd = float(asset_row.get("intrinsic_yield", p_cur)) / cur_rate
                v_cfroi = float(asset_row.get("intrinsic_cfroi", p_cur)) / cur_rate

                m_names = ["Fair P/E", "DCF 2-Etapas", "SOTP Sectorial", "CAPE Shiller", "Residual Income", "Yield Total", "CFROI Holt"]
                m_vals = [v_pe, v_dcf, v_sotp, v_cape, v_ri, v_yd, v_cfroi]
                m_ups = [round(((v - p_cur_loc) / p_cur_loc) * 100.0, 1) for v in m_vals]
                fig_m_bars = go.Figure()
                fig_m_bars.add_trace(go.Bar(
                    y=m_names,
                    x=m_ups,
                    orientation='h',
                    marker=dict(color=["#00E676" if u >= 0 else "#FF2A6D" for u in m_ups]),
                    text=[f"{u:+.1f}% ({v:,.1f} {cur_sym})" for u, v in zip(m_ups, m_vals)],
                    textposition="outside",
                    cliponaxis=False
                ))
                fig_m_bars.add_vline(x=0.0, line=dict(color="#FFFFFF", width=1.0))
                fig_m_bars.update_layout(
                    height=230,
                    margin=dict(t=5, l=5, r=40, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(34,39,48,0.65)",
                    yaxis=dict(autorange="reversed", color="#FFFFFF", tickfont=dict(size=10)),
                    xaxis=dict(title=f"Margen vs Precio ({cur_sym}) %", gridcolor="#2E3644", color="#8C9BAE")
                )
                render_plotly_chart(fig_m_bars, use_container_width=True)

                pillars_breakdown_df = pd.DataFrame([
                    {"Modelo": "Fair P/E", f"Valor ({cur_sym})": f"{cur_sym}{v_pe:,.2f}", "Peso Bayesiano": f"{w_dict['pe']*100:.0f}%", "Upside (%)": f"{((v_pe - p_cur_loc)/p_cur_loc)*100:+.1f}%"},
                    {"Modelo": "DCF 2-Etapas", f"Valor ({cur_sym})": f"{cur_sym}{v_dcf:,.2f}", "Peso Bayesiano": f"{w_dict['dcf']*100:.0f}%", "Upside (%)": f"{((v_dcf - p_cur_loc)/p_cur_loc)*100:+.1f}%"},
                    {"Modelo": "SOTP Sectorial", f"Valor ({cur_sym})": f"{cur_sym}{v_sotp:,.2f}", "Peso Bayesiano": f"{w_dict['sotp']*100:.0f}%", "Upside (%)": f"{((v_sotp - p_cur_loc)/p_cur_loc)*100:+.1f}%"},
                    {"Modelo": "CAPE Shiller", f"Valor ({cur_sym})": f"{cur_sym}{v_cape:,.2f}", "Peso Bayesiano": f"{w_dict['cape']*100:.0f}%", "Upside (%)": f"{((v_cape - p_cur_loc)/p_cur_loc)*100:+.1f}%"},
                    {"Modelo": "Residual Income", f"Valor ({cur_sym})": f"{cur_sym}{v_ri:,.2f}", "Peso Bayesiano": f"{w_dict['ri']*100:.0f}%", "Upside (%)": f"{((v_ri - p_cur_loc)/p_cur_loc)*100:+.1f}%"},
                    {"Modelo": "Shareholder Yield", f"Valor ({cur_sym})": f"{cur_sym}{v_yd:,.2f}", "Peso Bayesiano": f"{w_dict['yield']*100:.0f}%", "Upside (%)": f"{((v_yd - p_cur_loc)/p_cur_loc)*100:+.1f}%"},
                    {"Modelo": "CFROI Reinvestment", f"Valor ({cur_sym})": f"{cur_sym}{v_cfroi:,.2f}", "Peso Bayesiano": f"{w_dict['cfroi']*100:.0f}%", "Upside (%)": f"{((v_cfroi - p_cur_loc)/p_cur_loc)*100:+.1f}%"},
                    {"Modelo": "🏆 COMPUESTO", f"Valor ({cur_sym})": f"{cur_sym}{p_intr_loc:,.2f}", "Peso Bayesiano": "100%", "Upside (%)": f"{u_val:+.1f}%"}
                ])
                st.dataframe(pillars_breakdown_df, hide_index=True, use_container_width=True)

        elif "Curva de Abanico" in val_view_choice:
            st.markdown(f"##### 🌪️ Curva de Abanico Probabilístico a 5 Años ({sel_ticker})")
            render_html("""
            <div style="font-size:12px; color:#8C9BAE; margin-bottom:12px;">
                Proyección estocástica de retornos: 
                <span style="color:#00E5FF;">■ Cono Exterior P10-P90 (80% intervalo de confianza)</span> &bull; 
                <span style="color:#00E676;">■ Rango Central P25-P75 (50% probabilidad central)</span> &bull; 
                <span style="color:#00E676; font-weight:700;">━ Trayectoria Mediana P50</span>.
            </div>
            """)
            fan_years = np.array([0, 1, 2, 3, 4, 5])
            mu_fan = float(asset_row.get("expected_total_return_12m_pct", 8.0)) / 100.0
            mu_fan = np.clip(mu_fan, -0.15, 0.35)
            sigma_fan = float(asset_row.get("volatility_1y", 0.16))
            sigma_fan = np.clip(sigma_fan, 0.10, 0.45)
            
            p0_fan = p_cur_loc
            drift_arr = (mu_fan - 0.5 * sigma_fan**2) * fan_years
            spread_arr = sigma_fan * np.sqrt(fan_years)

            p50_fan = p0_fan * np.exp(drift_arr)
            p10_fan = p0_fan * np.exp(drift_arr - 1.282 * spread_arr)
            p25_fan = p0_fan * np.exp(drift_arr - 0.674 * spread_arr)
            p75_fan = p0_fan * np.exp(drift_arr + 0.674 * spread_arr)
            p90_fan = p0_fan * np.exp(drift_arr + 1.282 * spread_arr)

            fan_fig = go.Figure()

            fan_fig.add_trace(go.Scatter(
                x=fan_years, y=p90_fan, mode="lines",
                line=dict(color="rgba(0, 229, 255, 0.25)", width=1),
                showlegend=False, hoverinfo="skip"
            ))
            fan_fig.add_trace(go.Scatter(
                x=fan_years, y=p10_fan, mode="lines",
                line=dict(color="rgba(0, 229, 255, 0.25)", width=1),
                fill="tonexty", fillcolor="rgba(0, 229, 255, 0.10)",
                name="Cono P10 - P90 (80%)", hoverinfo="text",
                text=[f"Año {t}: P10={p10_fan[t]:,.1f} | P90={p90_fan[t]:,.1f} {cur_sym}" for t in fan_years]
            ))

            fan_fig.add_trace(go.Scatter(
                x=fan_years, y=p75_fan, mode="lines",
                line=dict(color="rgba(0, 230, 118, 0.35)", width=1),
                showlegend=False, hoverinfo="skip"
            ))
            fan_fig.add_trace(go.Scatter(
                x=fan_years, y=p25_fan, mode="lines",
                line=dict(color="rgba(0, 230, 118, 0.35)", width=1),
                fill="tonexty", fillcolor="rgba(0, 230, 118, 0.20)",
                name="Rango Central P25 - P75 (50%)", hoverinfo="text",
                text=[f"Año {t}: P25={p25_fan[t]:,.1f} | P75={p75_fan[t]:,.1f} {cur_sym}" for t in fan_years]
            ))

            fan_fig.add_trace(go.Scatter(
                x=fan_years, y=p50_fan, mode="lines+markers",
                line=dict(color="#00E676", width=3),
                marker=dict(size=6, color="#FFFFFF"),
                name=f"Mediana P50 ({mu_fan*100:+.1f}%)",
                text=[f"Año {t}: {p50_fan[t]:,.1f} {cur_sym}" for t in fan_years],
                hovertemplate="<b>Año %{x}</b><br>Mediana P50: %{y:,.2f} " + cur_sym + "<extra></extra>"
            ))

            fan_fig.add_hline(y=p0_fan, line=dict(color="#8C9BAE", dash="dash", width=1.5),
                              annotation_text=f"Precio Inicial: {p0_fan:,.2f} {cur_sym}",
                              annotation_position="bottom right", annotation_font=dict(color="#8C9BAE"))

            fan_fig.update_layout(
                height=340,
                margin=dict(t=25, l=15, r=15, b=25),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(34,39,48,0.65)",
                xaxis=dict(title="Horizonte Temporal (Años)", gridcolor="#2E3644", color="#8C9BAE", dtick=1),
                yaxis=dict(title=f"Precio Proyectado ({cur_sym})", gridcolor="#2E3644", color="#8C9BAE"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF")),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(fan_fig, use_container_width=True)

        elif "Monte Carlo" in val_view_choice:
            col_mc1, col_mc2 = st.columns(2)
            with col_mc1:
                st.markdown("##### 🎲 Distribución de Probabilidad Monte Carlo (5.000 Sims)")
                mc_sims_raw = mc_results.get("sim_values", mc_results.get("simulated_values", []))
                mc_sims_loc = np.array(mc_sims_raw) / cur_rate
                mc_fig = px.histogram(mc_sims_loc, nbins=50, color_discrete_sequence=["#00E5FF"], opacity=0.75)
                mc_fig.add_vline(x=p_cur_loc, line=dict(color="#FF2A6D", width=2, dash="dash"), annotation_text="Precio Actual", annotation_position="top left", annotation_font=dict(color="#FF2A6D"))
                mc_fig.add_vline(x=p_intr_loc, line=dict(color="#00E676", width=2), annotation_text="Valor Base P50", annotation_position="top right", annotation_font=dict(color="#00E676"))
                mc_fig.update_layout(
                    height=320,
                    margin=dict(t=20, l=10, r=10, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(34,39,48,0.65)",
                    xaxis=dict(title=f"Valor Intrínseco ({cur_sym})", gridcolor="#2E3644", color="#8C9BAE"),
                    yaxis=dict(title="Frecuencia", gridcolor="#2E3644", color="#8C9BAE")
                )
                render_plotly_chart(mc_fig, use_container_width=True)

            with col_mc2:
                st.markdown("##### 🧮 Matriz de Sensibilidad 2D (ke vs Crecimiento g)")
                sens_res = engine.compute_sensitivity_matrix(asset_row)
                sens_df = sens_res[0] if isinstance(sens_res, tuple) else sens_res
                if isinstance(sens_df, pd.DataFrame) and not sens_df.empty:
                    sens_display = (sens_df / cur_rate).round(1)
                    hm_fig = px.imshow(
                        sens_display,
                        labels=dict(x="Crecimiento Terminal g (%)", y="Coste de Capital ke (%)", color=f"Valor ({cur_sym})"),
                        color_continuous_scale="Viridis",
                        text_auto=".1f"
                    )
                    hm_fig.update_layout(
                        height=320,
                        margin=dict(t=20, l=10, r=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#FFFFFF")
                    )
                    render_plotly_chart(hm_fig, use_container_width=True)

        elif "Waterfall" in val_view_choice:
            st.markdown("##### 🧱 Desglose DCF: Flujos Explícitos vs Valor Terminal")
            pv_term = float(dcf_bridge.get("terminal_value_pv", dcf_bridge.get("pv_terminal", 0.0)))
            cf_years = [float(cf) / cur_rate for cf in dcf_bridge.get("cf_pv_years", [])]
            w_labels = [f"Año {t}" for t in range(1, len(cf_years) + 1)] + ["Valor Terminal", "Valor DCF Total"]
            w_vals = cf_years + [pv_term / cur_rate]
            w_total = sum(w_vals)

            wf_fig = go.Figure(go.Waterfall(
                orientation="v",
                measure=["relative"] * len(cf_years) + ["relative", "total"],
                x=w_labels,
                textposition="outside",
                text=[f"{v:,.1f}" for v in w_vals] + [f"{w_total:,.1f}"],
                y=w_vals + [w_total],
                connector={"line": {"color": "#455A64"}},
                decreasing={"marker": {"color": "#FF2A6D"}},
                increasing={"marker": {"color": "#00E5FF"}},
                totals={"marker": {"color": "#00E676"}}
            ))
            wf_fig.update_layout(
                height=320,
                margin=dict(t=20, l=10, r=10, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(34,39,48,0.65)",
                yaxis=dict(title=f"Valor ({cur_sym})", gridcolor="#2E3644", color="#8C9BAE"),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(wf_fig, use_container_width=True)

        else:
            # Radar Factorial DNA
            st.markdown("##### 🧬 Huella DNA Factorial (0-100)")
            fv = float(asset_row.get("factor_value", 50.0))
            fq = float(asset_row.get("factor_quality", 50.0))
            fm = float(asset_row.get("factor_momentum", 50.0))
            fl = float(asset_row.get("factor_lowvol", 50.0))
            fi = float(asset_row.get("factor_income", 50.0))
            q_sc = float(asset_row.get("quant_score", 50.0))

            fres = float(asset_row.get("factor_resilience", 50.0))
            moat_sc = float(asset_row.get("quality_moat_score", 50.0))
            fgro = float(asset_row.get("factor_growth", 50.0))

            factor_names = [
                "Valor (Descuento)",
                "Calidad & ROIC",
                "Resiliencia & Moat",
                "Momentum Relativo",
                "Baja Volatilidad",
                "Dividendos & Yield"
            ]
            factor_vals = [fv, fq, fres, fm, fl, fi]
            bench_vals = [50.0, 50.0, 50.0, 50.0, 50.0, 50.0]

            dna_fig = go.Figure()
            dna_fig.add_trace(go.Scatterpolar(
                r=bench_vals + [bench_vals[0]],
                theta=factor_names + [factor_names[0]],
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.55)", dash="dash", width=1.5),
                name="Benchmark Neutro (50)",
                hoverinfo="skip"
            ))
            dna_fig.add_trace(go.Scatterpolar(
                r=factor_vals + [factor_vals[0]],
                theta=factor_names + [factor_names[0]],
                fill="toself",
                fillcolor="rgba(0, 229, 255, 0.22)",
                line=dict(color="#00E5FF", width=2.5),
                name=f"{asset_row['ticker']} Perfil"
            ))
            dna_fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor="#2E3644", color="#8C9BAE", tickfont=dict(size=9)),
                    angularaxis=dict(gridcolor="#2E3644", color="#FFFFFF", tickfont=dict(size=10.5))
                ),
                height=340,
                margin=dict(t=20, l=30, r=30, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF", size=10)),
                showlegend=True
            )
            render_plotly_chart(dna_fig, use_container_width=True)

            render_html(f"""
            <div style="display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; background: #1E232B; border: 1px solid #2E3644; border-radius: 8px; padding: 10px 18px; font-size: 12px; margin: 0 auto; max-width: 640px;">
                <span style="color: #8C9BAE;">Quant Conviction Score: <b style="color: #00E676;">{q_sc:.1f}/100</b></span>
                <span style="color: #8C9BAE;">Moat & Pricing Power: <b style="color: #00E5FF;">{moat_sc:.1f}/100</b></span>
                <span style="color: #8C9BAE;">Crecimiento & Retorno: <b style="color: #B388FF;">{fgro:.1f}/100</b></span>
                <span style="color: #8C9BAE;">Ciclicidad: <b style="color: #FFC400;">{str(asset_row.get('cyclicality', 'Moderate')).replace('_', ' ')}</b></span>
            </div>
            """)


# =============================================================================
# TAB 3: 💼 CONSTRUCTOR PRÁCTICO DE CARTERA, HOJA DE ÓRDENES (€/$) Y RAYOS-X
# =============================================================================
elif active_tab == "💼 Cartera & Órdenes":
    col_t3_title, col_t3_mode = st.columns([1.8, 1.2])
    with col_t3_title:
        st.markdown(f"### 💼 Constructor de Cartera & Hoja de Órdenes Real en {cur_code} ({cur_sym})")
    with col_t3_mode:
        alloc_mode = st.radio(
            "Herramienta de Asignación:",
            ["Optimizador Algorítmico", "Simulador Interactivo con Auto-Reequilibrio"],
            horizontal=True,
            key="tab3_alloc_mode_switch"
        )

    col_port_cfg, col_strat = st.columns([2, 1])

    with col_port_cfg:
        port_preset = st.radio(
            "Selección Rápida de Activos:",
            [
                "Top 6 Alpha Buys (Mayor Score)",
                "Balanced Global (8 ETFs)",
                "Rentas por Dividendo (6 ETFs)",
                "Crecimiento & Calidad (6 ETFs)",
                "Smart Beta Top Dividendo (BME / MFIA)",
                "Selección Manual de Activos"
            ],
            horizontal=True
        )

    with col_strat:
        port_strategy = st.selectbox(
            "Estrategia de Optimización Cuantitativa:",
            [
                "Hierarchical Risk Parity (HRP - Clustering Jerárquico)",
                "Quant Black-Litterman (Valor + Calidad)",
                "Min-CVaR (Mínima Pérdida de Cola 95%)",
                "Max Sharpe (Markowitz Tangente)",
                "Mínima Varianza / Bajo Riesgo de Cola",
                "Risk Parity (Igual Contribución al Riesgo)"
            ],
            index=0
        )

    # Selección de Tickers según Preset
    if "Top 6" in port_preset:
        port_tickers = val_df_active[~val_df_active["is_value_trap"]].sort_values(
            ["quant_score", "upside_pct"], ascending=[False, False]
        )["ticker"].head(6).tolist()
    elif "Balanced" in port_preset:
        core_cands = ["SPY", "QQQ", "VGK", "EWJ", "EEM", "ACWI", "GLD", "XLU"]
        port_tickers = [t for t in core_cands if t in available_tickers]
        if len(port_tickers) < 4:
            port_tickers = available_tickers[:6]
    elif "Rentas" in port_preset:
        port_tickers = val_df_active[~val_df_active["is_value_trap"]].sort_values(
            ["dividend_yield", "quant_score"], ascending=[False, False]
        )["ticker"].head(6).tolist()
    elif "Crecimiento" in port_preset:
        port_tickers = val_df_active[~val_df_active["is_value_trap"]].sort_values(
            ["implied_roe", "upside_pct"], ascending=[False, False]
        )["ticker"].head(6).tolist()
    elif "Smart Beta" in port_preset:
        engine_sb = IndexValuationEngine(rf_rate=param_rf, target_erp=param_erp, base_terminal_growth=param_g, crp_multiplier=param_crp_mult)
        sb_df = engine_sb.calculate_smart_beta_dividend_weights(val_df_active, max_single_cap=0.18)
        port_tickers = sb_df["ticker"].head(8).tolist()
    else:
        st.markdown("#### 🔍 Buscador Inteligente para Añadir Activos a la Cartera")
        col_ps1, col_ps2 = st.columns([3.2, 0.8])
        with col_ps1:
            port_search_kw = st.text_input(
                "Buscar por fragmento, sector, país o temática para añadir:",
                value=st.session_state.get("port_search_query", ""),
                placeholder="Escribe 'semic', 'salud', 'brasil', 'div', 'ibex', 'tech', 'utilities'...",
                key="port_search_box"
            )
            if port_search_kw != st.session_state.get("port_search_query", ""):
                st.session_state["port_search_query"] = port_search_kw
                st.rerun()
        with col_ps2:
            st.write("")
            if st.button("Limpiar Búsqueda", key="btn_clear_port_srch", use_container_width=True):
                st.session_state["port_search_query"] = ""
                st.session_state["port_search_box"] = ""
                st.rerun()

        active_port_srch = st.session_state.get("port_search_query", "").strip()

        if "portfolio_manual_tickers" not in st.session_state:
            def_port = [t for t in ["SPY", "QQQ", "VGK", "SCHD", "XLU", "GLD"] if t in available_tickers]
            st.session_state["portfolio_manual_tickers"] = def_port if len(def_port) >= 2 else available_tickers[:6]

        if active_port_srch:
            matched_port_res = smart_search_indices(val_df_active, active_port_srch)
            if not matched_port_res.empty:
                render_html(f"""
                <div style="font-size:12px; color:#00E5FF; font-weight:700; margin-bottom:6px;">
                    ⚡ Coincidencias encontradas ({len(matched_port_res)}): haz clic para alternar en cartera
                </div>
                """)
                p_cand = matched_port_res.head(6)
                p_cols = st.columns(len(p_cand))
                for i_c, (_, r_c) in enumerate(p_cand.iterrows()):
                    sym_c = r_c["ticker"]
                    u_c = float(r_c.get("upside_pct", 0.0))
                    is_in_port = sym_c in st.session_state["portfolio_manual_tickers"]
                    btn_text = f"✅ {sym_c}" if is_in_port else f"➕ {sym_c} (+{u_c:.0f}%)"
                    with p_cols[i_c]:
                        if st.button(btn_text, key=f"btn_port_add_{sym_c}", use_container_width=True):
                            if is_in_port:
                                if len(st.session_state["portfolio_manual_tickers"]) > 2:
                                    st.session_state["portfolio_manual_tickers"] = [t for t in st.session_state["portfolio_manual_tickers"] if t != sym_c]
                            else:
                                if len(st.session_state["portfolio_manual_tickers"]) < 12:
                                    st.session_state["portfolio_manual_tickers"] = list(dict.fromkeys(st.session_state["portfolio_manual_tickers"] + [sym_c]))
                            st.rerun()

        candidate_port_tickers = search_ticker_candidates(
            val_df_active,
            query=active_port_srch,
            current_tickers=st.session_state["portfolio_manual_tickers"]
        )

        chosen_port_tickers = st.multiselect(
            "Seleccionar de 2 a 12 ETFs para la Cartera:",
            candidate_port_tickers,
            default=[t for t in st.session_state["portfolio_manual_tickers"] if t in candidate_port_tickers],
            format_func=lambda t: ticker_to_label_map.get(t, t),
            max_selections=12,
            key="port_manual_multiselect"
        )
        if chosen_port_tickers != st.session_state["portfolio_manual_tickers"]:
            st.session_state["portfolio_manual_tickers"] = chosen_port_tickers

        port_tickers = chosen_port_tickers

    if len(port_tickers) >= 2:
        port_df = val_df[val_df["ticker"].isin(port_tickers)].copy()

        # Motor de Optimización o Asignación Interactiva
        engine_opt = IndexValuationEngine(
            rf_rate=param_rf,
            target_erp=param_erp,
            base_terminal_growth=param_g,
            crp_multiplier=param_crp_mult
        )

        if alloc_mode == "Simulador Interactivo con Auto-Reequilibrio":
            st.markdown("#### 🎛️ Asignación Ponderada Manual con Auto-Reequilibrio a 100%")
            st.caption("Ajusta los deslizadores de ponderación individual. El motor normaliza automáticamente los pesos para sumar 100.0% y actualiza el análisis en tiempo real.")

            if "interact_weights" not in st.session_state or set(st.session_state["interact_weights"].keys()) != set(port_tickers):
                st.session_state["interact_weights"] = {t: 100.0 / len(port_tickers) for t in port_tickers}

            num_cols = min(len(port_tickers), 4)
            slider_cols = st.columns(num_cols)
            raw_w_dict = {}
            for idx, t in enumerate(port_tickers):
                with slider_cols[idx % num_cols]:
                    val_cur = float(st.session_state["interact_weights"].get(t, 100.0 / len(port_tickers)))
                    raw_w = st.slider(
                        f"Ponderación {t} (%)",
                        min_value=0.0,
                        max_value=60.0,
                        value=float(np.clip(val_cur, 0.0, 60.0)),
                        step=0.5,
                        key=f"interact_slider_{t}"
                    )
                    raw_w_dict[t] = raw_w

            sum_raw = sum(raw_w_dict.values())
            if sum_raw > 0:
                final_weights = {t: (v / sum_raw) for t, v in raw_w_dict.items()}
            else:
                final_weights = {t: (1.0 / len(port_tickers)) for t in port_tickers}
            st.session_state["interact_weights"] = {t: round(w * 100.0, 1) for t, w in final_weights.items()}

            port_exp_ret = sum(float(port_df[port_df["ticker"] == t]["expected_total_return_12m_pct"].iloc[0]) * w for t, w in final_weights.items()) / 100.0
            port_vol = sum(float(port_df[port_df["ticker"] == t]["volatility_1y"].iloc[0]) * w for t, w in final_weights.items())
            port_sharpe = (port_exp_ret - param_rf) / max(0.01, port_vol)
            port_res = {
                "strategy": "Simulador Interactivo",
                "weights": final_weights,
                "expected_return": port_exp_ret,
                "volatility": port_vol,
                "sharpe": port_sharpe,
                "simulated_portfolios": []
            }
        else:
            # Motor de Optimización Algorítmica
            port_res = engine_opt.optimize_index_portfolio(
                port_df,
                strategy=port_strategy,
                price_history_df=price_history_df,
                num_simulations=3000
            )
            # Aplicar Restricción Regulatoria UCITS / BME Capped (Metodología Castellanos MFIA)
            capping_res = engine_opt.apply_ucits_10_5_40_capping(port_res["weights"], max_single_cap=0.18)
            final_weights = capping_res["capped_weights"]

        # Generar Hoja de Órdenes Real con Divisa y Capital del Usuario
        order_sheet_res = engine_opt.calculate_order_sheet(
            port_df,
            final_weights,
            total_capital=user_capital,
            currency=cur_code,
            eur_usd=cur_rate
        )
        orders_df = order_sheet_res["orders_df"]
        order_summary = order_sheet_res["summary"]
        xray_res = engine_opt.compute_portfolio_xray(port_df, final_weights)

        # Sparklines en la hoja de órdenes
        spark_dict = {}
        for _, r in port_df.iterrows():
            raw_sp = r.get("sparkline_1y_json", "[]")
            sp_list = json.loads(raw_sp) if isinstance(raw_sp, str) else (raw_sp if isinstance(raw_sp, list) else [])
            spark_dict[r["ticker"]] = sp_list
        orders_df["sparkline_1y"] = orders_df["ticker"].map(spark_dict).apply(lambda x: x if isinstance(x, list) else [])

        # 6 KPIs BENTO GRID DE LA CARTERA
        port_exp_ret = port_res.get("expected_return", 0.09) * 100.0
        port_vol = port_res.get("volatility", 0.14) * 100.0
        port_sharpe = port_res.get("sharpe", 0.65)
        tot_cap_val = float(order_summary.get("total_capital", user_capital))
        tot_inv_val = float(order_summary.get("total_invested", 0.0))
        port_upside_val = float(order_summary.get("portfolio_upside_pct", order_summary.get("total_upside_pct", 0.0)))
        port_upside_cash = float(order_summary.get("total_upside_cash", 0.0))
        tot_div_cash = float(order_summary.get("total_annual_div_cash", 0.0))
        monthly_div = tot_div_cash / 12.0
        tot_stop_cash = float(order_summary.get("total_stop_risk", 0.0))
        tot_stop_pct = float(order_summary.get("total_stop_risk_pct", 0.0))
        port_neff_val = 1.0 / max(0.0001, sum(w**2 for w in final_weights.values()))

        t3_k1, t3_k2, t3_k3, t3_k4, t3_k5, t3_k6 = st.columns(6)
        with t3_k1:
            render_html(build_neo_kpi_card("Capital Asignado", f"{tot_cap_val:,.0f} {cur_sym}", f"Invertido: {tot_inv_val:,.0f} {cur_sym}", "💼", "#00E5FF", min(100, (tot_inv_val / max(1, tot_cap_val)) * 100)))
        with t3_k2:
            render_html(build_neo_kpi_card("Upside Agregado", f"+{port_upside_val:.1f}%", f"+{port_upside_cash:,.0f} {cur_sym} potencial", "🚀", "#00E676", min(100, max(20, 50 + port_upside_val * 2.5))))
        with t3_k3:
            render_html(build_neo_kpi_card("Retorno Esperado", f"{port_exp_ret:.1f}%", f"Sharpe Ratio: {port_sharpe:.2f}", "📈", "#B388FF", min(100, port_exp_ret * 6)))
        with t3_k4:
            render_html(build_neo_kpi_card("Volatilidad Anual", f"{port_vol:.1f}%", "Riesgo Modelo 1Y", "🛡️", "#2979FF", max(15, 100 - port_vol * 3)))
        with t3_k5:
            render_html(build_neo_kpi_card("Dividendo Anual", f"{tot_div_cash:,.0f} {cur_sym}", f"~{monthly_div:,.0f} {cur_sym}/mes pasivo", "💰", "#FFD700", min(100, (tot_div_cash / max(1, tot_cap_val)) * 2000)))
        with t3_k6:
            render_html(build_neo_kpi_card("N-Eff / Riesgo Stop", f"{port_neff_val:.1f} Pos", f"Riesgo Stop: -{tot_stop_pct:.1f}%", "🛑", "#FF2A6D", min(100, port_neff_val * 12)))
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        # Sub-pestañas organizadas para Tab 3 (Constructor de Cartera)
        t3_sub_orders, t3_sub_xray, t3_sub_frontier = st.tabs([
            "📋 Hoja de Órdenes Real & Exportación",
            "🏢 Rayos-X (Look-Through) & Dividendos Mensuales",
            "🌌 Frontera Eficiente & Exposición Global"
        ])

        with t3_sub_orders:
            st.markdown(f"#### 📋 Hoja de Órdenes de Ejecución para Broker ({cur_code} {cur_sym})")

            st.dataframe(
                orders_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "isin": st.column_config.TextColumn("Código ISIN (Bróker)", width="medium", help="ISIN exacto para buscar en Trade Republic, Scalable, MyInvestor, DeGiro o IBKR"),
                    "name": st.column_config.TextColumn("Nombre", width="medium"),
                    "ucits_equivalent": st.column_config.TextColumn("Réplica Bróker UE (UCITS)", width="medium", help="Ticker réplica para ejecutar en Trade Republic, Scalable, Degiro"),
                    "sparkline_1y": st.column_config.LineChartColumn("Tendencia 1Y", width="small"),
                    "verdict": st.column_config.TextColumn("Veredicto Mesa", width="medium"),
                    "target_weight_pct": st.column_config.ProgressColumn("Peso %", min_value=0.0, max_value=40.0, format="%.1f%%"),
                    "price_local": st.column_config.NumberColumn(f"Precio ({cur_sym})", format=f"{cur_sym}%.2f"),
                    "shares_to_buy": st.column_config.NumberColumn("Títulos a Comprar", format="%d"),
                    "invested_local": st.column_config.NumberColumn(f"Importe Invertido", format=f"{cur_sym}%.2f"),
                    "stop_loss_level": st.column_config.NumberColumn(f"Stop-Loss", format=f"{cur_sym}%.2f"),
                    "max_stop_risk_local": st.column_config.NumberColumn(f"Pérdida Stop", format=f"{cur_sym}%.2f"),
                    "target_price_12m": st.column_config.NumberColumn(f"Target 12M", format=f"{cur_sym}%.2f"),
                    "upside_potential_cash_local": st.column_config.NumberColumn(f"Beneficio Target", format=f"{cur_sym}%.2f"),
                    "annual_div_cash_local": st.column_config.NumberColumn(f"Dividendo Anual", format=f"{cur_sym}%.2f"),
                    "risk_reward_ratio": st.column_config.NumberColumn("R/B", format="%.2fx")
                }
            )

            col_exp1, col_exp2, _ = st.columns([1.2, 1.4, 1.4])
            with col_exp1:
                csv_orders = orders_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Exportar Órdenes a CSV",
                    data=csv_orders,
                    file_name=f"hoja_ordenes_broker_{cur_code}_{datetime.datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col_exp2:
                html_order_sheet = generate_order_sheet_html(orders_df, order_summary)
                st.download_button(
                    label="📄 Descargar Hoja de Órdenes e Informe (HTML)",
                    data=html_order_sheet,
                    file_name=f"Informe_Ordenes_Broker_{cur_code}_{datetime.datetime.now().strftime('%Y%m%d')}.html",
                    mime="text/html",
                    use_container_width=True
                )

        with t3_sub_xray:
            col_row1_left, col_row1_right = st.columns(2)

            with col_row1_left:
                st.markdown(f"##### 📅 Calendario Mensual de Dividendos en Efectivo ({cur_sym})")
                cal_df = engine_opt.calculate_monthly_dividend_calendar(orders_df, currency_sym=cur_sym)
                x_col = "month_name" if "month_name" in cal_df.columns else "Mes"
                y_col = "dividend_cash" if "dividend_cash" in cal_df.columns else "Dividendo_Efectivo"
                custom_col = "paying_tickers" if "paying_tickers" in cal_df.columns else "Etfs_Pagadores"
                cal_fig = px.bar(
                    cal_df,
                    x=x_col,
                    y=y_col,
                    color=y_col,
                    color_continuous_scale=[[0.0, "#1E232B"], [0.3, "#FFD700"], [1.0, "#00E676"]],
                    text=y_col,
                    custom_data=[custom_col]
                )
                cal_fig.update_traces(
                    texttemplate=f"{cur_sym}%{{text:,.0f}}",
                    textposition="outside",
                    hovertemplate=f"<b>%{{x}}</b><br>Ingreso Estimado: {cur_sym}%{{y:,.2f}}<br>Pagadores: %{{customdata[0]}}<extra></extra>"
                )
                cal_fig.update_layout(
                    height=350,
                    margin=dict(t=20, l=10, r=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(38,42,49,0.55)",
                    coloraxis_showscale=False,
                    xaxis=dict(title="", gridcolor="#2E3644", color="#8C9BAE"),
                    yaxis=dict(title=f"Dividendos ({cur_sym})", gridcolor="#2E3644", color="#8C9BAE"),
                    font=dict(color="#FFFFFF")
                )
                render_plotly_chart(cal_fig, use_container_width=True)

            with col_row1_right:
                st.markdown("##### 🏢 Top 15 Compañías Reales Subyacentes (Look-Through)")
                top_h_list = xray_res.get("top_companies", xray_res.get("top_holdings", []))
                if top_h_list:
                    th_df = pd.DataFrame(top_h_list).head(15)
                    th_df["Capital Real"] = th_df["weight_pct"].apply(
                        lambda w: f"{(order_summary['total_invested'] * w / 100.0):,.2f} {cur_sym}"
                    )
                    th_fig = px.bar(
                        th_df.sort_values("weight_pct", ascending=True),
                        x="weight_pct",
                        y="name",
                        orientation="h",
                        color="weight_pct",
                        color_continuous_scale=[[0.0, "#2979FF"], [1.0, "#00E5FF"]],
                        text="weight_pct"
                    )
                    th_fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
                    th_fig.update_layout(
                        height=350,
                        margin=dict(t=10, l=10, r=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(38,42,49,0.55)",
                        coloraxis_showscale=False,
                        xaxis=dict(title="Peso Efectivo (%)", gridcolor="#2E3644", color="#8C9BAE"),
                        yaxis=dict(title="", color="#FFFFFF", tickfont=dict(size=9)),
                        font=dict(color="#FFFFFF")
                    )
                    render_plotly_chart(th_fig, use_container_width=True)
                else:
                    st.info("No se encontraron holdings detallados para estos activos.")

        with t3_sub_frontier:
            col_row2_left, col_row2_right = st.columns(2)

            with col_row2_left:
                st.markdown("##### 🌌 Frontera Eficiente & Asignación Cuantitativa")
                sim_ports = port_res.get("simulated_portfolios", [])
                if sim_ports:
                    sim_df = pd.DataFrame(sim_ports)
                    if "vol" in sim_df.columns and "volatility" not in sim_df.columns:
                        sim_df["volatility"] = sim_df["vol"]
                    if "ret" in sim_df.columns and "expected_return" not in sim_df.columns:
                        sim_df["expected_return"] = sim_df["ret"]

                    p_vol_val = port_res.get("volatility_pct", port_res.get("volatility", 0.14) * 100.0) if (not sim_df.empty and sim_df["volatility"].mean() > 1.0) else port_res.get("volatility", 0.14)
                    p_ret_val = port_res.get("expected_return_pct", port_res.get("expected_return", 0.09) * 100.0) if (not sim_df.empty and sim_df["expected_return"].mean() > 1.0) else port_res.get("expected_return", 0.09)

                    front_fig = px.scatter(
                        sim_df,
                        x="volatility",
                        y="expected_return",
                        color="sharpe",
                        color_continuous_scale=[[0.0, "#2979FF"], [0.5, "#00E5FF"], [1.0, "#00E676"]],
                        labels={"volatility": "Volatilidad Anual (%)", "expected_return": "Retorno Esperado (%)"}
                    )
                    front_fig.add_trace(go.Scatter(
                        x=[p_vol_val],
                        y=[p_ret_val],
                        mode="markers+text",
                        marker=dict(color="#FFD700", size=15, symbol="star", line=dict(color="#FFFFFF", width=2)),
                        name="Cartera Seleccionada",
                        text=["⭐ Seleccionada"],
                        textposition="top center"
                    ))
                    front_fig.update_layout(
                        height=330,
                        margin=dict(t=10, l=10, r=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(38,42,49,0.55)",
                        coloraxis_showscale=False,
                        xaxis=dict(title="Volatilidad Anual", gridcolor="#2E3644", color="#8C9BAE"),
                        yaxis=dict(title="Retorno Esperado", gridcolor="#2E3644", color="#8C9BAE"),
                        font=dict(color="#FFFFFF", size=9),
                        showlegend=False
                    )
                    render_plotly_chart(front_fig, use_container_width=True)

                if "Hierarchical" in port_strategy and "hrp_order" in port_res:
                    st.caption(f"🧬 Orden de Clustering HRP: {' ➔ '.join(port_res['hrp_order'])}")

            with col_row2_right:
                st.markdown("##### 🏭 Asignación Sectorial y Geográfica Agregada")
                sec_tab, geo_tab = st.tabs(["🏭 Sectores", "🌍 Países"])

                with sec_tab:
                    sec_dict = dict(xray_res.get("sectors", {}))
                    if not sec_dict:
                        for _, r in port_df.iterrows():
                            t = r["ticker"]
                            w = float(port_res["weights"].get(t, 0.0))
                            if w <= 0: continue
                            try:
                                s_map = json.loads(r.get("sector_weights_json", "{}"))
                                for s_k, s_v in s_map.items():
                                    clean_sk = s_k.replace("_", " ").title()
                                    sec_dict[clean_sk] = sec_dict.get(clean_sk, 0.0) + (float(s_v) * w)
                            except Exception:
                                pass
                    if sec_dict:
                        sec_df = pd.DataFrame([{"Sector": k, "Peso (%)": float(v)} for k, v in sec_dict.items() if float(v) > 0.5])
                        sec_fig = px.pie(
                            sec_df,
                            names="Sector",
                            values="Peso (%)",
                            hole=0.45,
                            color_discrete_sequence=px.colors.qualitative.Dark24
                        )
                        sec_fig.update_layout(
                            height=280,
                            margin=dict(t=10, l=10, r=10, b=10),
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#FFFFFF", size=9)
                        )
                        render_plotly_chart(sec_fig, use_container_width=True)

                with geo_tab:
                    country_dict = dict(xray_res.get("countries", {}))
                    if not country_dict:
                        for _, r in port_df.iterrows():
                            t = r["ticker"]
                            w = float(port_res["weights"].get(t, 0.0))
                            if w <= 0: continue
                            try:
                                c_map = json.loads(r.get("country_weights_json", "{}"))
                                for c_k, c_v in c_map.items():
                                    country_dict[c_k] = country_dict.get(c_k, 0.0) + (float(c_v) * w)
                            except Exception:
                                pass
                    if country_dict:
                        cnt_rows = []
                        for k, v in country_dict.items():
                            w_f = float(v)
                            if w_f > 0.1:
                                iso = get_country_iso3(k)
                                cnt_rows.append({"País": k, "ISO-3": iso or "—", "Peso (%)": round(w_f, 1)})
                        cnt_df = pd.DataFrame(cnt_rows).sort_values("Peso (%)", ascending=False)

                        c_tab_map, c_tab_chart = st.tabs(["🗺️ Mapa Mundial de Cartera", "📊 Gráfico & Tabla"])
                        with c_tab_map:
                            valid_cnt_iso = cnt_df[cnt_df["ISO-3"] != "—"].copy()
                            if not valid_cnt_iso.empty:
                                port_choro_fig = go.Figure(data=go.Choropleth(
                                    locations=valid_cnt_iso["ISO-3"],
                                    z=valid_cnt_iso["Peso (%)"],
                                    text=valid_cnt_iso["País"],
                                    colorscale=[
                                        [0.0, "#0D254C"],
                                        [0.2, "#1E3A5F"],
                                        [0.5, "#00B0FF"],
                                        [0.8, "#00E5FF"],
                                        [1.0, "#00E676"]
                                    ],
                                    autocolorscale=False,
                                    reversescale=False,
                                    marker_line_color="#181B20",
                                    marker_line_width=0.8,
                                    colorbar=dict(title="Peso (%)", thickness=10, len=0.75, tickfont=dict(color="#FFFFFF", size=9))
                                ))
                                port_choro_fig.update_layout(
                                    geo=dict(
                                        showframe=False,
                                        showcoastlines=True,
                                        coastlinecolor="#2E3644",
                                        projection_type="natural earth",
                                        bgcolor="#181B20",
                                        landcolor="#1E232B",
                                        lakecolor="#181B20"
                                    ),
                                    margin=dict(t=5, l=5, r=5, b=5),
                                    height=250,
                                    paper_bgcolor="rgba(0,0,0,0)"
                                )
                                render_plotly_chart(port_choro_fig, use_container_width=True)
                            else:
                                st.info("Sin desglose por países individuales con código ISO-3.")

                        with c_tab_chart:
                            top_port_c = cnt_df.head(8)
                            bar_port_geo = go.Figure(go.Bar(
                                x=top_port_c["Peso (%)"],
                                y=top_port_c["País"],
                                orientation="h",
                                marker=dict(color="#00E5FF", line=dict(color="#00B0FF", width=1)),
                                text=[f"{v:.1f}%" for v in top_port_c["Peso (%)"]],
                                textposition="outside",
                                cliponaxis=False
                            ))
                            bar_port_geo.update_layout(
                                height=250,
                                margin=dict(t=10, l=10, r=25, b=10),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(34,39,48,0.65)",
                                yaxis=dict(autorange="reversed", color="#FFFFFF", tickfont=dict(size=10)),
                                xaxis=dict(title="Peso (%)", gridcolor="#2E3644", color="#8C9BAE")
                            )
                            render_plotly_chart(bar_port_geo, use_container_width=True)
                            st.dataframe(cnt_df, hide_index=True, use_container_width=True)
    else:
        st.info("Selecciona al menos 2 ETFs para construir y optimizar la cartera.")


# =============================================================================
# TAB 4: ⚔️ COMPARADOR DIRECTO (HEAD-TO-HEAD) Y SOLAPAMIENTO
# =============================================================================
elif active_tab == "⚖️ Comparador":
    st.markdown("### ⚔️ Duelo Comparativo (Head-to-Head) & Solapamiento Cruzado")

    col_duo_s1, col_duo_s2 = st.columns([3.2, 0.8])
    with col_duo_s1:
        duo_search_kw = st.text_input(
            "🔍 Búsqueda Inteligente para Enfrentar ETFs (por temática, país, sector o palabra clave):",
            value=st.session_state.get("duo_search_query", ""),
            placeholder="Ej: semiconductores, tecnologia, europa, dividendos, brasil, espana, salud, clean energy...",
            key="duo_search_box"
        )
        if duo_search_kw != st.session_state.get("duo_search_query", ""):
            st.session_state["duo_search_query"] = duo_search_kw
            st.rerun()

    with col_duo_s2:
        st.write("")
        if st.button("Limpiar Búsqueda", key="btn_clear_duo_srch", use_container_width=True):
            st.session_state["duo_search_query"] = ""
            st.session_state["duo_search_box"] = ""
            st.rerun()

    active_duo_srch = st.session_state.get("duo_search_query", "").strip()

    if "selected_duo" not in st.session_state:
        default_duo_cands = [t for t in ["SPY", "QQQ"] if t in available_tickers]
        st.session_state["selected_duo"] = default_duo_cands if len(default_duo_cands) >= 2 else available_tickers[:2]

    if active_duo_srch:
        matched_duo_df = smart_search_indices(val_df_active, active_duo_srch)
        if not matched_duo_df.empty:
            m_duo_tickers = matched_duo_df["ticker"].tolist()
            if len(m_duo_tickers) >= 2:
                top2_cands = m_duo_tickers[:2]
                if st.button(f"⚡ Enfrentar Duelo Top 2: {top2_cands[0]} vs {top2_cands[1]}", key="btn_duel_top2", use_container_width=True):
                    st.session_state["selected_duo"] = top2_cands
                    st.rerun()

            render_html(f"""
            <div style="font-size:12px; color:#00E5FF; font-weight:700; margin-bottom:6px;">
                ⚡ Coincidencias ({len(matched_duo_df)}): haz clic para alternar en el duelo
            </div>
            """)
            p_duo = matched_duo_df.head(6)
            d_cols = st.columns(len(p_duo))
            for i_d, (_, r_d) in enumerate(p_duo.iterrows()):
                sym_d = r_d["ticker"]
                is_in_duo = sym_d in st.session_state["selected_duo"]
                btn_d_text = f"⚔️ {sym_d}" if is_in_duo else f"➕ {sym_d}"
                with d_cols[i_d]:
                    if st.button(btn_d_text, key=f"btn_duo_add_{sym_d}", use_container_width=True):
                        if is_in_duo:
                            if len(st.session_state["selected_duo"]) > 2:
                                st.session_state["selected_duo"] = [t for t in st.session_state["selected_duo"] if t != sym_d]
                        else:
                            if len(st.session_state["selected_duo"]) < 5:
                                st.session_state["selected_duo"] = list(dict.fromkeys(st.session_state["selected_duo"] + [sym_d]))
                        st.rerun()

    candidate_duo_tickers = search_ticker_candidates(
        val_df_active,
        query=active_duo_srch,
        current_tickers=st.session_state["selected_duo"]
    )

    current_duo_valid = [t for t in st.session_state["selected_duo"] if t in candidate_duo_tickers]
    if len(current_duo_valid) < 2:
        current_duo_valid = candidate_duo_tickers[:2]
        st.session_state["selected_duo"] = current_duo_valid

    chosen_duo = st.multiselect(
        "Seleccionar de 2 a 5 ETFs para Enfrentar simultáneamente:",
        candidate_duo_tickers,
        default=current_duo_valid,
        format_func=lambda t: ticker_to_label_map.get(t, t),
        max_selections=5,
        key="duo_multiselect"
    )
    if chosen_duo != st.session_state["selected_duo"]:
        st.session_state["selected_duo"] = chosen_duo

    selected_duo = chosen_duo

    if len(selected_duo) >= 2:
        duo_df = val_df[val_df["ticker"].isin(selected_duo)].copy()

        # 5 TARJETAS DE VEREDICTO RÁPIDO DE GANADORES (Siempre visibles arriba)
        winner_val = duo_df.sort_values("upside_pct", ascending=False).iloc[0]
        winner_qual = duo_df.sort_values("implied_roe", ascending=False).iloc[0]
        winner_mom = duo_df.sort_values("rs_momentum", ascending=False).iloc[0] if "rs_momentum" in duo_df.columns else duo_df.sort_values("ret_1y", ascending=False).iloc[0]
        winner_risk = duo_df.sort_values("sortino_1y", ascending=False).iloc[0]
        winner_div = duo_df.sort_values("dividend_yield", ascending=False).iloc[0]

        mom_val_str = f"Momentum: {winner_mom.get('rs_momentum', 100.0):.1f}" if "rs_momentum" in winner_mom else f"Ret 1Y: {winner_mom.get('ret_1y', 0.1)*100:+.1f}%"

        w_c1, w_c2, w_c3, w_c4, w_c5 = st.columns(5)
        with w_c1:
            render_html(build_neo_kpi_card("Ganador Valoración", winner_val['ticker'], f"Upside: +{winner_val['upside_pct']:.1f}%", "🏆", "#00E676", 88))
        with w_c2:
            render_html(build_neo_kpi_card("Ganador Calidad", winner_qual['ticker'], f"ROE: {winner_qual['implied_roe']*100:.1f}%", "💎", "#00E5FF", 85))
        with w_c3:
            render_html(build_neo_kpi_card("Ganador Momentum", winner_mom['ticker'], mom_val_str, "🚀", "#FF2A6D", 82))
        with w_c4:
            render_html(build_neo_kpi_card("Ganador Riesgo/Ret", winner_risk['ticker'], f"Sortino 1Y: {winner_risk['sortino_1y']:.2f}", "🛡️", "#B388FF", 80))
        with w_c5:
            render_html(build_neo_kpi_card("Ganador Dividendos", winner_div['ticker'], f"Yield: {winner_div['dividend_yield']*100:.2f}%", "💰", "#FFD700", 78))
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        t4_sub_table, t4_sub_radar, t4_sub_overlap = st.tabs([
            "📊 Tabla Comparativa & Tracking Error",
            "🧬 Radar Factorial DNA & Rendimiento 1Y",
            "🔗 Solapamiento de Holdings & Cointegración"
        ])

        with t4_sub_table:
            st.markdown("#### 📊 Métricas Cuantitativas Comparativas")
            comp_rows = []
            for _, row in duo_df.iterrows():
                t = row["ticker"]
                p_conv = float(row["price"]) / cur_rate
                iv_conv = float(row["intrinsic_value_composite"]) / cur_rate
                comp_rows.append({
                    "Ticker": t,
                    "Nombre": row["name"],
                    "Rol Cartera": row.get("portfolio_role", "Núcleo Estructural"),
                    "Modalidad Réplica": get_etf_replication_type(t),
                    "TER (%)": f"{get_expense_ratio(t)*100:.2f}%",
                    f"Precio ({cur_sym})": f"{cur_sym}{p_conv:,.2f}",
                    f"Valor Intrínseco ({cur_sym})": f"{cur_sym}{iv_conv:,.2f}",
                    "Upside (%)": f"{row['upside_pct']:+.1f}%",
                    "Veredicto": row["actionable_verdict"],
                    "Disparador Técnico": row.get("timing_trigger", "🟡 Neutral"),
                    "N-Eff Holdings": f"{row.get('effective_n_holdings', 50):.0f}",
                    "Calidad Sloan": row.get("sloan_quality_grade", "MEDIA"),
                    "Pricing Power": f"{row.get('pricing_power_score', 50):.0f}/100",
                    "Spread EVA": f"{row.get('eva_spread_pct', 0.0):+.2f}%",
                    "Drag Divisa": f"{row.get('currency_drag_pct', 0.0):+.2f}%",
                    "Rotación RRG": row.get("rrg_quadrant", "N/A"),
                    "Grado": row["confidence_grade"],
                    "Quant Score": f"{row['quant_score']:.1f}",
                    "Forward P/E": f"{row['forward_pe']:.1f}x",
                    "Fair P/E": f"{row['fair_pe']:.1f}x",
                    "ROE Implícito": f"{row['implied_roe']*100:.1f}%",
                    "Dividend Yield": f"{row['dividend_yield']*100:.2f}%",
                    "Sortino 1Y": f"{row['sortino_1y']:.2f}",
                    "Ratio R/B": f"{row['risk_reward_ratio']:.2f}x",
                    "Duración (Años)": f"{row['equity_duration_years']:.1f}a"
                })
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True, use_container_width=True)

            # Tracking Error y Metricas de Replica MFIA entre los dos primeros ETFs enfrentados
            engine_te = IndexValuationEngine()
            t1, t2 = selected_duo[0], selected_duo[1]
            r1, r2 = None, None
            if price_history_df is not None and not price_history_df.empty:
                sub = price_history_df[price_history_df["ticker"].isin([t1, t2])]
                if not sub.empty and "date" in sub.columns and "close" in sub.columns:
                    piv = sub.pivot(index="date", columns="ticker", values="close")
                    if t1 in piv.columns and t2 in piv.columns:
                        r1 = piv[t1].pct_change().dropna()
                        r2 = piv[t2].pct_change().dropna()
            te_data = engine_te.calculate_tracking_error_and_drag(r1, r2, expense_ratio=get_expense_ratio(t1))

            render_html(f"""
            <div class="neo-card" style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; padding: 14px 18px; margin-top: 12px;">
                <div>
                    <div style="font-size: 10px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Tracking Error Relativo ({t1} vs {t2})</div>
                    <div class="neo-mono" style="font-size: 16px; font-weight: 800; color: #00E5FF; margin-top: 2px;">{te_data['tracking_error_annual_pct']:.2f}% / año</div>
                    <div style="font-size: 10px; color: #94A3B8;">Desv. típica divergencia (MFIA)</div>
                </div>
                <div>
                    <div style="font-size: 10px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Tracking Difference</div>
                    <div class="neo-mono" style="font-size: 16px; font-weight: 800; color: {'#00E676' if te_data['tracking_difference_pct']>=0 else '#FF2A6D'}; margin-top: 2px;">{te_data['tracking_difference_pct']:+.2f}%</div>
                    <div style="font-size: 10px; color: #94A3B8;">Diferencial de rendimiento neto</div>
                </div>
                <div>
                    <div style="font-size: 10px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Correlación Cruzada (ρ)</div>
                    <div class="neo-mono" style="font-size: 16px; font-weight: 800; color: #FFC400; margin-top: 2px;">{te_data['correlation']:.3f}</div>
                    <div style="font-size: 10px; color: #94A3B8;">{'Alta cointegración' if te_data['correlation']>=0.80 else 'Desacople estructural'}</div>
                </div>
                <div>
                    <div style="font-size: 10px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Information Ratio (IR)</div>
                    <div class="neo-mono" style="font-size: 16px; font-weight: 800; color: #B388FF; margin-top: 2px;">{te_data['information_ratio']:.2f}x</div>
                    <div style="font-size: 10px; color: #94A3B8;">Exceso retorno / riesgo activo</div>
                </div>
            </div>
            """)

        with t4_sub_radar:
            col_rad, col_perf = st.columns([1, 1])
            colors_neon = ["#00E5FF", "#00E676", "#FF2A6D", "#FFC400", "#B388FF"]

            with col_rad:
                radar_tab1, radar_tab2 = st.tabs(["🧬 Huella DNA Factorial (0-100)", "🕸️ Radar Multi-Métrica"])

                with radar_tab1:
                    st.markdown("##### 🧬 Comparador de Huella DNA Factorial (Escala 0-100)")
                    dna_categories = ["Valor", "Calidad", "Momentum", "Baja Volatilidad", "Dividendos"]
                    rad_dna_fig = go.Figure()

                    for idx, (_, row) in enumerate(duo_df.iterrows()):
                        fv = float(row.get("factor_value", 50.0))
                        fq = float(row.get("factor_quality", 50.0))
                        fm = float(row.get("factor_momentum", 50.0))
                        fl = float(row.get("factor_lowvol", 50.0))
                        fi = float(row.get("factor_income", 50.0))
                        dna_vals = [fv, fq, fm, fl, fi]
                        dna_vals.append(dna_vals[0])

                        clr = colors_neon[idx % len(colors_neon)]
                        rad_dna_fig.add_trace(go.Scatterpolar(
                            r=dna_vals,
                            theta=dna_categories + [dna_categories[0]],
                            fill="toself",
                            fillcolor=f"rgba({int(clr[1:3],16)}, {int(clr[3:5],16)}, {int(clr[5:7],16)}, 0.18)",
                            line=dict(color=clr, width=2.5),
                            name=row["ticker"]
                        ))

                    rad_dna_fig.update_layout(
                        polar=dict(
                            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#2E3644", color="#8C9BAE"),
                            angularaxis=dict(gridcolor="#2E3644", color="#FFFFFF")
                        ),
                        height=360,
                        margin=dict(t=20, l=30, r=30, b=20),
                        paper_bgcolor="rgba(0,0,0,0)",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF")),
                        font=dict(color="#FFFFFF", size=10)
                    )
                    render_plotly_chart(rad_dna_fig, use_container_width=True)

                with radar_tab2:
                    st.markdown("##### 🕸️ Radar Cuantitativo de 6 Ejes Normalizados")
                    radar_categories = ["Upside", "Calidad (ROE)", "Sortino 1Y", "Dividendo", "Quant Score", "Valoración (1/PE)"]
                    rad_fig = go.Figure()

                    for idx, (_, row) in enumerate(duo_df.iterrows()):
                        u_norm = np.clip((row["upside_pct"] + 20.0) * 1.5, 0.0, 100.0)
                        roe_norm = np.clip(row["implied_roe"] * 400.0, 0.0, 100.0)
                        sort_norm = np.clip(row["sortino_1y"] * 35.0, 0.0, 100.0)
                        div_norm = np.clip(row["dividend_yield"] * 1200.0, 0.0, 100.0)
                        score_norm = float(row["quant_score"])
                        pe_norm = np.clip((35.0 - row["forward_pe"]) * 4.0, 0.0, 100.0)

                        vals = [u_norm, roe_norm, sort_norm, div_norm, score_norm, pe_norm]
                        vals.append(vals[0])

                        clr = colors_neon[idx % len(colors_neon)]
                        rad_fig.add_trace(go.Scatterpolar(
                            r=vals,
                            theta=radar_categories + [radar_categories[0]],
                            fill="toself",
                            fillcolor=f"rgba({int(clr[1:3],16)}, {int(clr[3:5],16)}, {int(clr[5:7],16)}, 0.15)",
                            line=dict(color=clr, width=2.5),
                            name=row["ticker"]
                        ))

                    rad_fig.update_layout(
                        polar=dict(
                            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#2E3644", color="#8C9BAE"),
                            angularaxis=dict(gridcolor="#2E3644", color="#FFFFFF")
                        ),
                        height=360,
                        margin=dict(t=20, l=30, r=30, b=20),
                        paper_bgcolor="rgba(0,0,0,0)",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF")),
                        font=dict(color="#FFFFFF", size=10)
                    )
                    render_plotly_chart(rad_fig, use_container_width=True)

            with col_perf:
                perf_tab1, perf_tab2 = st.tabs(["📈 Curva Base 100 (1 Año)", "🌊 Gráfico Underwater (Drawdown)"])
                perf_fig = go.Figure()
                underwater_fig = go.Figure()

                has_hist = False
                norm_hist = pd.DataFrame()
                avail_in_hist = []
                if price_history_df is not None and not price_history_df.empty:
                    sub_hist = price_history_df[price_history_df["ticker"].isin(selected_duo)].copy()
                    if not sub_hist.empty and "date" in sub_hist.columns and "close" in sub_hist.columns:
                        pivot_hist = sub_hist.pivot(index="date", columns="ticker", values="close").dropna()
                        avail_in_hist = [t for t in selected_duo if t in pivot_hist.columns and len(pivot_hist[t]) > 20]
                        if len(avail_in_hist) >= 2:
                            has_hist = True
                            norm_hist = (pivot_hist[avail_in_hist] / pivot_hist[avail_in_hist].iloc[0]) * 100.0
                            for idx, t in enumerate(avail_in_hist):
                                clr = colors_neon[idx % len(colors_neon)]
                                perf_fig.add_trace(go.Scatter(
                                    x=pd.to_datetime(norm_hist.index),
                                    y=norm_hist[t],
                                    mode="lines",
                                    line=dict(color=clr, width=2),
                                    name=t
                                ))
                                cum_max = norm_hist[t].cummax()
                                dd = ((norm_hist[t] - cum_max) / cum_max) * 100.0
                                underwater_fig.add_trace(go.Scatter(
                                    x=pd.to_datetime(norm_hist.index),
                                    y=dd,
                                    mode="lines",
                                    fill="tozeroy",
                                    line=dict(color=clr, width=1.5),
                                    name=t
                                ))

                if not has_hist:
                    days = pd.date_range(end=datetime.date.today(), periods=252, freq="B")
                    for idx, (_, r) in enumerate(duo_df.iterrows()):
                        ret_annual = float(r.get("ret_1y", 0.10))
                        vol_annual = float(r.get("volatility_1y", 0.18))
                        np.random.seed(42 + idx)
                        daily_drift = (ret_annual - 0.5 * vol_annual**2) / 252.0
                        daily_shock = vol_annual / np.sqrt(252.0) * np.random.normal(size=252)
                        path = 100.0 * np.exp(np.cumsum(daily_drift + daily_shock))
                        clr = colors_neon[idx % len(colors_neon)]
                        perf_fig.add_trace(go.Scatter(
                            x=days,
                            y=path,
                            mode="lines",
                            line=dict(color=clr, width=2),
                            name=r["ticker"]
                        ))
                        cum_max_sim = np.maximum.accumulate(path)
                        dd_sim = ((path - cum_max_sim) / cum_max_sim) * 100.0
                        underwater_fig.add_trace(go.Scatter(
                            x=days,
                            y=dd_sim,
                            mode="lines",
                            fill="tozeroy",
                            line=dict(color=clr, width=1.5),
                            name=r["ticker"]
                        ))

                perf_fig.add_hline(y=100.0, line=dict(color="#455A64", dash="dash"))
                perf_fig.update_layout(
                    height=340,
                    margin=dict(t=20, l=10, r=10, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(38,42,49,0.55)",
                    xaxis=dict(gridcolor="#2E3644", color="#8C9BAE"),
                    yaxis=dict(title="Base 100", gridcolor="#2E3644", color="#8C9BAE"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF")),
                    font=dict(color="#FFFFFF")
                )
                underwater_fig.update_layout(
                    height=340,
                    margin=dict(t=20, l=10, r=10, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(38,42,49,0.55)",
                    xaxis=dict(gridcolor="#2E3644", color="#8C9BAE"),
                    yaxis=dict(title="Drawdown (%)", gridcolor="#2E3644", color="#8C9BAE"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF")),
                    font=dict(color="#FFFFFF")
                )

                with perf_tab1:
                    render_plotly_chart(perf_fig, use_container_width=True)
                with perf_tab2:
                    render_plotly_chart(underwater_fig, use_container_width=True)

        with t4_sub_overlap:
            tab_h_overlap, tab_h_clustered = st.tabs([
                "🔗 Solapamiento de Holdings y Duplicidad",
                "🧬 Cointegración & Mapa de Calor Clustered (Ward Linkage)"
            ])

            holdings_by_ticker = {}
            for _, r in duo_df.iterrows():
                t = r["ticker"]
                raw_h = r.get("top_holdings_json", "[]")
                try:
                    hl = json.loads(raw_h) if isinstance(raw_h, str) else (raw_h or [])
                    holdings_by_ticker[t] = {item.get("symbol"): float(item.get("weight_pct", 0.0)) for item in hl}
                except Exception:
                    holdings_by_ticker[t] = {}

            overlap_matrix = np.zeros((len(selected_duo), len(selected_duo)))
            for i, t1 in enumerate(selected_duo):
                for j, t2 in enumerate(selected_duo):
                    if i == j:
                        overlap_matrix[i, j] = 100.0
                    else:
                        h1 = holdings_by_ticker.get(t1, {})
                        h2 = holdings_by_ticker.get(t2, {})
                        common = set(h1.keys()) & set(h2.keys())
                        ov = sum(min(h1[k], h2[k]) for k in common) * 1.5
                        overlap_matrix[i, j] = min(100.0, ov)

            with tab_h_overlap:
                col_mat1, col_mat2 = st.columns(2)
                with col_mat1:
                    st.markdown("##### 🔗 Matriz de Solapamiento Subyacente (% Holdings)")
                    ov_fig = px.imshow(
                        overlap_matrix,
                        x=selected_duo,
                        y=selected_duo,
                        color_continuous_scale=[[0.0, "#181B20"], [0.3, "#00E5FF"], [0.7, "#FFC400"], [1.0, "#FF2A6D"]],
                        zmin=0.0,
                        zmax=100.0,
                        text_auto=".1f"
                    )
                    ov_fig.update_layout(
                        height=320,
                        margin=dict(t=10, l=10, r=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(38,42,49,0.55)",
                        font=dict(color="#FFFFFF")
                    )
                    render_plotly_chart(ov_fig, use_container_width=True)

                with col_mat2:
                    st.markdown("##### 📋 Compañías Comunes y Riesgo de Duplicidad")
                    all_commons = []
                    for i in range(len(selected_duo)):
                        for j in range(i + 1, len(selected_duo)):
                            t1, t2 = selected_duo[i], selected_duo[j]
                            h1 = holdings_by_ticker.get(t1, {})
                            h2 = holdings_by_ticker.get(t2, {})
                            common = set(h1.keys()) & set(h2.keys())
                            for c in common:
                                all_commons.append({
                                    "Par de ETFs": f"{t1} ↔ {t2}",
                                    "Compañía": c,
                                    f"Peso en {t1}": f"{h1[c]:.2f}%",
                                    f"Peso en {t2}": f"{h2[c]:.2f}%"
                                })

                    if all_commons:
                        st.dataframe(pd.DataFrame(all_commons).head(10), hide_index=True, use_container_width=True)
                    else:
                        st.info("No se detectan compañías duplicadas entre los ETFs seleccionados. Diversificación óptima.")

            with tab_h_clustered:
                st.markdown("##### 🧬 Mapa de Calor Clustered y Estructura de Dependencia Jerárquica")
                col_clust_map, col_clust_info = st.columns([1.6, 1.0])
                corr_computed = False
                if price_history_df is not None and not price_history_df.empty:
                    sub_h = price_history_df[price_history_df["ticker"].isin(selected_duo)].copy()
                    if not sub_h.empty and "date" in sub_h.columns and "close" in sub_h.columns:
                        piv_h = sub_h.pivot(index="date", columns="ticker", values="close").dropna()
                        valid_duo = [t for t in selected_duo if t in piv_h.columns and len(piv_h[t]) > 20]
                        if len(valid_duo) >= 2:
                            ret_df = piv_h[valid_duo].pct_change().dropna()
                            corr_mat = ret_df.corr()

                            if len(valid_duo) >= 3:
                                from scipy.cluster.hierarchy import linkage, leaves_list
                                from scipy.spatial.distance import squareform
                                dist_mat = np.clip(1.0 - corr_mat.values, 0.0, 2.0)
                                np.fill_diagonal(dist_mat, 0.0)
                                cond_dist = squareform(dist_mat)
                                z_link = linkage(cond_dist, method="ward")
                                order = leaves_list(z_link)
                                clustered_tickers = [valid_duo[idx] for idx in order]
                                corr_ordered = corr_mat.loc[clustered_tickers, clustered_tickers]
                            else:
                                clustered_tickers = valid_duo
                                corr_ordered = corr_mat

                            with col_clust_map:
                                fig_corr = px.imshow(
                                    corr_ordered.values,
                                    x=clustered_tickers,
                                    y=clustered_tickers,
                                    color_continuous_scale=[
                                        [0.0, "#00E5FF"],
                                        [0.5, "#181B20"],
                                        [1.0, "#FF2A6D"]
                                    ],
                                    zmin=-1.0,
                                    zmax=1.0,
                                    text_auto=".2f"
                                )
                                fig_corr.update_layout(
                                    title=f"Matriz de Correlación Reordenada (Clustering Ward) — {len(clustered_tickers)} Activos",
                                    height=360,
                                    margin=dict(t=35, l=10, r=10, b=10),
                                    paper_bgcolor="rgba(0,0,0,0)",
                                    plot_bgcolor="rgba(38,42,49,0.55)",
                                    font=dict(color="#FFFFFF")
                                )
                                render_plotly_chart(fig_corr, use_container_width=True)

                            with col_clust_info:
                                st.markdown("###### 🔍 Diagnóstico de Clústeres y Dependencia")
                                off_diag = []
                                for i in range(len(clustered_tickers)):
                                    for j in range(i+1, len(clustered_tickers)):
                                        t_a, t_b = clustered_tickers[i], clustered_tickers[j]
                                        off_diag.append((t_a, t_b, corr_ordered.loc[t_a, t_b]))

                                if off_diag:
                                    off_diag_sorted = sorted(off_diag, key=lambda x: x[2], reverse=True)
                                    avg_corr = float(np.mean([x[2] for x in off_diag]))
                                    max_pair = off_diag_sorted[0]
                                    min_pair = off_diag_sorted[-1]

                                    render_html(f"""
                                    <div class="neo-card-sm" style="margin-bottom: 10px; border-left: 3px solid {'#FF2A6D' if avg_corr > 0.70 else '#00E676'};">
                                        <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Correlación Media de la Cesta</div>
                                        <div class="neo-mono" style="font-size: 20px; font-weight: 800; color: {'#FF2A6D' if avg_corr > 0.70 else '#00E676'};">{avg_corr:+.2f}</div>
                                        <div style="font-size: 11px; color: #94A3B8;">{'Riesgo de concentración sistemática' if avg_corr > 0.70 else 'Diversificación factorial balanceada'}</div>
                                    </div>
                                    <div class="neo-card-sm" style="margin-bottom: 10px; border-left: 3px solid #FF2A6D;">
                                        <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Mayor Cointegración</div>
                                        <div class="neo-mono" style="font-size: 14px; font-weight: 700; color: #FF2A6D;">{max_pair[0]} ↔ {max_pair[1]}: {max_pair[2]:+.2f}</div>
                                        <div style="font-size: 11px; color: #94A3B8;">Comportamiento altamente acoplado</div>
                                    </div>
                                    <div class="neo-card-sm" style="border-left: 3px solid #00E676;">
                                        <div style="font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Mayor Desacople (Hedge)</div>
                                        <div class="neo-mono" style="font-size: 14px; font-weight: 700; color: #00E676;">{min_pair[0]} ↔ {min_pair[1]}: {min_pair[2]:+.2f}</div>
                                        <div style="font-size: 11px; color: #94A3B8;">Máxima eficiencia descorrelacionadora</div>
                                    </div>
                                    """)
                            corr_computed = True

                if not corr_computed:
                    st.info("Se requiere serie histórica de precios para los ETFs seleccionados para calcular la matriz de cointegración y el árbol jerárquico.")
    else:
        st.info("Selecciona al menos 2 ETFs para realizar la comparación directa y el análisis de solapamiento.")


# =============================================================================
# TAB 5: ⚡ STRESS TEST DE CRISIS, SENSIBILIDAD A TIPOS Y ROTACIÓN SECTORIAL
# =============================================================================
elif active_tab == "⚡ Stress Test":
    st.markdown("### ⚡ Stress Testing de Crisis Macroeconómica & Mapas de Sensibilidad")

    t5_sub_stress, t5_sub_regions, t5_sub_drag = st.tabs([
        "💥 Stress Test de Crisis & Sensibilidad a Tipos (Duración)",
        "🌍 Ranking & Rotación RRG por Regiones",
        "📉 Simulador de Apalancamiento Diario & Volatility Drag"
    ])

    with t5_sub_stress:
        st.markdown("#### 💥 Simulador de Impacto ante 5 Escenarios de Crisis Global")
        col_st_sel, col_st_cap = st.columns([2, 1])
        with col_st_sel:
            cur_sel_stress = st.session_state.get("selected_ticker", "SPY")
            stress_idx = available_tickers.index(cur_sel_stress) if cur_sel_stress in available_tickers else 0
            target_stress_asset = st.selectbox(
                "Seleccionar Activo para Prueba de Estrés:",
                available_tickers,
                index=stress_idx,
                format_func=lambda t: ticker_to_label_map.get(t, t)
            )
        with col_st_cap:
            sim_capital_stress = st.number_input(f"Capital Simulado ({cur_sym})", value=float(user_capital), step=5000.0)

        match_stress = val_df[val_df["ticker"] == target_stress_asset]
        stress_row = match_stress.iloc[0] if not match_stress.empty else val_df.iloc[0]

        engine_stress = IndexValuationEngine(
            rf_rate=param_rf,
            target_erp=param_erp,
            base_terminal_growth=param_g,
            crp_multiplier=param_crp_mult
        )
        st_results = engine_stress.run_macro_stress_test(stress_row)

        st_results_display = st_results.copy()
        st_results_display["Impacto en Capital"] = st_results_display["impact_pct"].apply(
            lambda imp: f"{imp:+.1f}% ({(sim_capital_stress * imp / 100.0):+,.2f} {cur_sym})"
        )

        st.dataframe(
            st_results_display[["scenario", "narrative", "stressed_ke", "stressed_intrinsic", "impact_pct", "Impacto en Capital"]],
            hide_index=True,
            use_container_width=True,
            column_config={
                "scenario": st.column_config.TextColumn("Escenario de Crisis", width="medium"),
                "narrative": st.column_config.TextColumn("Mecanismo de Transmisión"),
                "stressed_ke": st.column_config.NumberColumn("ke Estresado", format="%.2f%%"),
                "stressed_intrinsic": st.column_config.NumberColumn(f"Valor Intr. Estresado ($)", format="$%.2f"),
                "impact_pct": st.column_config.ProgressColumn("Impacto (%)", min_value=-40.0, max_value=25.0, format="%.1f%%"),
                "Impacto en Capital": st.column_config.TextColumn(f"P&L Simulado ({cur_sym})")
            }
        )

        st.markdown("---")
        st.markdown("#### ⏳ Curva de Duración de Renta Variable (Sensibilidad ante Cambios de Tipos de Interés)")
        col_dur_info, col_dur_chart = st.columns([1, 2])

        eq_dur = float(stress_row.get("equity_duration_years", 18.0))
        dur_curve_df = engine_stress.compute_equity_duration_curve(stress_row, bp_shifts=[-200, -150, -100, -50, 0, 50, 100, 150, 200])

        with col_dur_info:
            render_html(f"""
            <div class="neo-card" style="padding: 18px 22px; border-left: 3px solid #00E5FF;">
                <div style="font-size: 11px; color: #CBD5E1; text-transform: uppercase; font-weight: 700;">Duración Implícita de Renta Variable</div>
                <div class="neo-mono" style="font-size: 32px; font-weight: 800; color: #00E5FF; margin-top: 4px;">{eq_dur:.1f} años</div>
                <div style="font-size: 12px; color: #E2E8F0; margin-top: 8px; line-height: 1.45;">
                    Por cada 100 bps de subida en el coste de capital, el Valor Intrínseco de <b>{target_stress_asset}</b> se contrae aproximadamente un <b class="neo-mono" style="color:#FF2A6D;">-{eq_dur:.1f}%</b>.
                </div>
            </div>
            """)

        with col_dur_chart:
            dur_fig = px.line(
                dur_curve_df,
                x="shift_bps",
                y="intrinsic_value",
                markers=True,
                title=f"Sensibilidad del Valor Intrínseco de {target_stress_asset} ante Desplazamientos de Curva de Tipos (bps)",
                labels={"shift_bps": "Desplazamiento Tipos (bps)", "intrinsic_value": f"Valor Intrínseco ({cur_sym})"}
            )
            dur_fig.update_traces(line=dict(color="#00E5FF", width=3), marker=dict(size=8, color="#00E676"))
            dur_fig.update_layout(
                height=280,
                margin=dict(t=30, l=10, r=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(38,42,49,0.55)",
                xaxis=dict(gridcolor="#2E3644", color="#8C9BAE"),
                yaxis=dict(gridcolor="#2E3644", color="#8C9BAE"),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(dur_fig, use_container_width=True)

    with t5_sub_regions:
        st.markdown("#### 🌍 Ranking Comparativo por Regiones Globales")
        col_reg1, col_reg2, col_reg3 = st.columns(3)

        region_summary = val_df.groupby("region").agg(
            upside_mean=("upside_pct", "mean"),
            forward_pe_mean=("forward_pe", "mean"),
            fair_pe_mean=("fair_pe", "mean"),
            roe_mean=("implied_roe", lambda x: x.mean() * 100.0)
        ).reset_index()

        with col_reg1:
            st.markdown("##### 🚀 Upside Fundamental Medio (%)")
            reg_up_fig = px.bar(
                region_summary.sort_values("upside_mean", ascending=False),
                x="region",
                y="upside_mean",
                color="upside_mean",
                color_continuous_scale=[[0.0, "#FF2A6D"], [0.5, "#FFC400"], [1.0, "#00E676"]]
            )
            reg_up_fig.update_layout(
                height=290,
                margin=dict(t=10, l=10, r=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(38,42,49,0.55)",
                coloraxis_showscale=False,
                xaxis=dict(title="", gridcolor="#2E3644", color="#8C9BAE"),
                yaxis=dict(title="Upside (%)", gridcolor="#2E3644", color="#8C9BAE"),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(reg_up_fig, use_container_width=True)

        with col_reg2:
            st.markdown("##### 📊 Forward P/E vs Fair P/E")
            pe_fig = go.Figure()
            pe_fig.add_trace(go.Bar(
                name="Forward P/E Actual",
                x=region_summary["region"],
                y=region_summary["forward_pe_mean"],
                marker_color="#FFC400"
            ))
            pe_fig.add_trace(go.Bar(
                name="Fair P/E Objetivo",
                x=region_summary["region"],
                y=region_summary["fair_pe_mean"],
                marker_color="#00E5FF"
            ))
            pe_fig.update_layout(
                barmode="group",
                height=290,
                margin=dict(t=10, l=10, r=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(38,42,49,0.55)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF")),
                xaxis=dict(title="", gridcolor="#2E3644", color="#8C9BAE"),
                yaxis=dict(title="Múltiplo P/E", gridcolor="#2E3644", color="#8C9BAE"),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(pe_fig, use_container_width=True)

        with col_reg3:
            st.markdown("##### 💎 ROE Implícito Medio (%)")
            roe_fig = px.bar(
                region_summary.sort_values("roe_mean", ascending=False),
                x="region",
                y="roe_mean",
                color="roe_mean",
                color_continuous_scale=[[0.0, "#2979FF"], [1.0, "#B388FF"]]
            )
            roe_fig.update_layout(
                height=290,
                margin=dict(t=10, l=10, r=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(38,42,49,0.55)",
                coloraxis_showscale=False,
                xaxis=dict(title="", gridcolor="#2E3644", color="#8C9BAE"),
                yaxis=dict(title="ROE Medio (%)", gridcolor="#2E3644", color="#8C9BAE"),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(roe_fig, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 🔄 Distribución de Régimen y Rotación RRG por Región")
        if "rrg_quadrant" in val_df.columns:
            rrg_reg_list = []
            for reg, grp in val_df.groupby("region"):
                n_tot = len(grp)
                n_pos = grp["rrg_quadrant"].isin(["Leading (Líder)", "Improving (Mejorando)"]).sum()
                n_neg = grp["rrg_quadrant"].isin(["Lagging (Rezagado)", "Weakening (Debilitándose)"]).sum()
                pct_pos = round((n_pos / max(n_tot, 1)) * 100.0, 1)
                pct_neg = round((n_neg / max(n_tot, 1)) * 100.0, 1)
                rrg_reg_list.append({
                    "Región": reg,
                    "Líder / Mejorando (%)": pct_pos,
                    "Rezagado / Débil (%)": pct_neg,
                    "Activos": n_tot
                })
            rrg_reg_df = pd.DataFrame(rrg_reg_list).sort_values("Líder / Mejorando (%)", ascending=False)

            col_rrg_chart, col_rrg_table = st.columns([2, 1])
            with col_rrg_chart:
                rrg_reg_fig = go.Figure()
                rrg_reg_fig.add_trace(go.Bar(
                    name="Líder / Mejorando (Fuerza Relativa +)",
                    x=rrg_reg_df["Región"],
                    y=rrg_reg_df["Líder / Mejorando (%)"],
                    marker_color="#00E676"
                ))
                rrg_reg_fig.add_trace(go.Bar(
                    name="Rezagado / Débil (Fuerza Relativa -)",
                    x=rrg_reg_df["Región"],
                    y=rrg_reg_df["Rezagado / Débil (%)"],
                    marker_color="#FF2A6D"
                ))
                rrg_reg_fig.update_layout(
                    barmode="group",
                    height=300,
                    margin=dict(t=15, l=10, r=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(38,42,49,0.55)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF")),
                    xaxis=dict(title="", gridcolor="#2E3644", color="#8C9BAE"),
                    yaxis=dict(title="% de Activos en Región", gridcolor="#2E3644", color="#8C9BAE", range=[0, 100]),
                    font=dict(color="#FFFFFF")
                )
                render_plotly_chart(rrg_reg_fig, use_container_width=True)

            with col_rrg_table:
                st.dataframe(rrg_reg_df, hide_index=True, use_container_width=True)

    with t5_sub_drag:
        st.markdown("#### 📉 Simulador Cuantitativo de Réplica Diaria y Volatility Drag (Metodología MFIA / Castellanos)")
        render_html("""
        <div style="font-size:12px; color:#8C9BAE; margin-bottom:12px;">
            Demostración cuantitativa del efecto de capitalización diaria y arrastre por volatilidad (<strong style="color:#00E5FF;">Volatility Drag</strong>):
            <span style="font-family:monospace; color:#FFC400;">Drag ≈ -0.5 × (L² - L) × σ² × T</span>.
            Explica por qué en mercados no tendenciales o laterales volátiles, tanto los ETFs directos apalancados (+2x, +3x) como los inversos (-1x, -2x) destruyen valor a largo plazo (Cuadros 38 a 42 de las Lecturas MFIA).
        </div>
        """)

        col_sim_p1, col_sim_p2, col_sim_p3 = st.columns(3)
        with col_sim_p1:
            sim_vol_annual = st.slider("Volatilidad Anual del Mercado (σ %)", min_value=10.0, max_value=60.0, value=20.0, step=2.5) / 100.0
        with col_sim_p2:
            sim_drift_annual = st.slider("Tendencia Anualizada del Mercado (μ %)", min_value=-30.0, max_value=40.0, value=6.0, step=2.0) / 100.0
        with col_sim_p3:
            sim_horizon_days = st.selectbox("Horizonte de Negociación:", [21, 63, 126, 252], index=3, format_func=lambda d: f"{d} sesiones bursátiles ({d//21} meses)")

        sim_daily_vol = sim_vol_annual / np.sqrt(252)
        drag_sim_res = engine_stress.simulate_leveraged_volatility_drag(
            daily_vol=sim_daily_vol,
            annual_drift=sim_drift_annual,
            leverage_factors=[1.0, 2.0, 3.0, -1.0, -2.0],
            n_days=sim_horizon_days,
            n_paths=500
        )

        col_sim_chart, col_sim_table = st.columns([1.8, 1.2])

        with col_sim_chart:
            st.markdown("##### 📈 Trayectoria Promedio Simulada (Base 100)")
            fig_drag = go.Figure()
            color_map_lev = {
                "+1x": "#FFFFFF",
                "+2x": "#00E5FF",
                "+3x": "#00E676",
                "-1x": "#FFC400",
                "-2x": "#FF2A6D"
            }
            for lev_name, lev_info in drag_sim_res["by_leverage"].items():
                sample_pts = lev_info["path_sample"]
                x_pts = np.linspace(0, sim_horizon_days, len(sample_pts))
                fig_drag.add_trace(go.Scatter(
                    x=x_pts,
                    y=sample_pts,
                    mode="lines",
                    name=f"{lev_name} (Mediana: {lev_info['median_terminal_value']:.1f})",
                    line=dict(color=color_map_lev.get(lev_name, "#8C9BAE"), width=2)
                ))
            fig_drag.update_layout(
                height=340,
                margin=dict(t=15, l=10, r=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(38,42,49,0.55)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#FFFFFF", size=10)),
                xaxis=dict(title="Días de Negociación", gridcolor="#2E3644", color="#8C9BAE"),
                yaxis=dict(title="Valor Liquidativo (Base 100)", gridcolor="#2E3644", color="#8C9BAE"),
                font=dict(color="#FFFFFF")
            )
            render_plotly_chart(fig_drag, use_container_width=True)

        with col_sim_table:
            st.markdown("##### 📊 Desglose de Drag por Volatilidad")
            drag_summary_rows = []
            for lev_name, lev_info in drag_sim_res["by_leverage"].items():
                drag_summary_rows.append({
                    "Apalancamiento": lev_name,
                    "Retorno Medio (%)": f"{lev_info['mean_return_pct']:+.1f}%",
                    "Arrastre Volatilidad": f"{lev_info['theoretical_volatility_drag_annual_pct']:+.1f}%/año",
                    "Rango P10-P90": f"[{lev_info['p10_return_pct']:+.0f}%, {lev_info['p90_return_pct']:+.0f}%]"
                })
            st.dataframe(pd.DataFrame(drag_summary_rows), hide_index=True, use_container_width=True)

            st.markdown("##### 🏛️ Casos Clásicos Determinísticos MFIA (5 Días)")
            classic = drag_sim_res["classic_mfia_cases"]
            classic_rows = [
                {"Escenario MFIA": "Caídas Fuertes (-10% x 5d)", "Subyacente (+1x)": f"{classic['caidas_fuertes_5d_menos10']['+1x']:+.1f}%", "Doble (+2x)": f"{classic['caidas_fuertes_5d_menos10']['+2x']:+.1f}%", "Inverso (-1x)": f"{classic['caidas_fuertes_5d_menos10']['-1x']:+.1f}%", "Doble Inv (-2x)": f"{classic['caidas_fuertes_5d_menos10']['-2x']:+.1f}%"},
                {"Escenario MFIA": "Subidas Fuertes (+10% x 5d)", "Subyacente (+1x)": f"{classic['subidas_fuertes_5d_mas10']['+1x']:+.1f}%", "Doble (+2x)": f"{classic['subidas_fuertes_5d_mas10']['+2x']:+.1f}%", "Inverso (-1x)": f"{classic['subidas_fuertes_5d_mas10']['-1x']:+.1f}%", "Doble Inv (-2x)": f"{classic['subidas_fuertes_5d_mas10']['-2x']:+.1f}%"},
                {"Escenario MFIA": "Mercado Lateral (±2% x 5d)", "Subyacente (+1x)": f"{classic['mercado_lateral_oscilante_5d']['+1x']:+.2f}%", "Doble (+2x)": f"{classic['mercado_lateral_oscilante_5d']['+2x']:+.2f}%", "Inverso (-1x)": f"{classic['mercado_lateral_oscilante_5d']['-1x']:+.2f}%", "Doble Inv (-2x)": f"{classic['mercado_lateral_oscilante_5d']['-2x']:+.2f}%"}
            ]
            st.dataframe(pd.DataFrame(classic_rows), hide_index=True, use_container_width=True)

