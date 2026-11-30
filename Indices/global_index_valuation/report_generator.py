# -*- coding: utf-8 -*-
"""
REPORT GENERATOR: Generador de Informes Ejecutivos HTML autocontenidos
Tear Sheets de Índices, Informes de Cartera y Hojas de Órdenes para Broker.
Diseñado con CSS embebido de alta resolución, paleta oscura institucional (#181B20 / #222730),
acentos vivos (#00E5FF, #00E676, #FF2A6D, #FFC400, #B388FF), tablas y barras de progreso.
"""

import json
import datetime
import pandas as pd
import numpy as np


def generate_index_tearsheet_html(row: pd.Series, mc_stats: dict = None) -> str:
    """
    Genera un Tear Sheet Ejecutivo institucional en HTML5 autocontenido para un índice o ETF.
    Incluye valoración 4-modelos, Reverse DCF, EPV/PVGO, Equity Duration, Monte Carlo y análisis de riesgo.
    """
    ticker = str(row.get("ticker", "INDEX"))
    name = str(row.get("name", ticker))
    category = str(row.get("category", "General"))
    region = str(row.get("region", "Global"))
    price = float(row.get("price", 100.0))
    intrinsic = float(row.get("intrinsic_value_composite", price))
    upside = float(row.get("upside_pct", 0.0))
    quant_score = float(row.get("quant_score", 50.0))
    alpha_tier = str(row.get("alpha_tier", "A"))
    val_status = str(row.get("valuation_status", "En Valor Razonable"))
    
    eu_acc = bool(row.get("eu_accessible", True))
    ucits_eq = str(row.get("ucits_equivalent", ""))
    isin_val = str(row.get("isin", ""))
    if eu_acc:
        eu_badge_html = f'<span class="badge" style="background:rgba(0,230,118,0.15); color:#00E676; border:1px solid #00E676;">🇪🇺 APTO EUROPA (UCITS){f" · ISIN: {isin_val}" if isin_val else ""}{f" · Réplica: {ucits_eq}" if ucits_eq else ""}</span>'
    else:
        eu_badge_html = f'<span class="badge" style="background:rgba(255,42,109,0.15); color:#FF2A6D; border:1px solid #FF2A6D;">🇺🇸 DOMICILIO EE.UU. (NO PRIIPs){f" · ISIN: {isin_val}" if isin_val else ""}</span>'
    
    # Reverse DCF y EPV
    g_implied = float(row.get("g_implied", 0.025)) * 100.0
    g_stage1 = float(row.get("g_stage1", 0.035)) * 100.0
    gap_bps = float(row.get("expectations_gap_bps", 100.0))
    epv_val = float(row.get("epv_value", price * 0.70))
    pvgo_mkt = float(row.get("pvgo_implied_market", price * 0.30))
    pvgo_pct = float(row.get("pvgo_pct_of_price", 30.0))
    pvgo_intr = float(row.get("pvgo_intrinsic", intrinsic * 0.30))
    
    # Duración y Timing
    eq_duration = float(row.get("equity_duration_years", 14.5))
    ke_pct = float(row.get("cost_of_equity", 0.085)) * 100.0
    roe_pct = float(row.get("implied_roe", 0.12)) * 100.0
    timing_score = float(row.get("tactical_timing_score", 65.0))
    half_kelly = float(row.get("half_kelly_weight_pct", 5.0))
    regime = str(row.get("market_regime", "Tendencia Alcista"))
    chandelier = float(row.get("chandelier_stop_long", price * 0.94))
    
    # 4 Modelos
    fair_pe = float(row.get("fair_pe", 18.0))
    fwd_pe = float(row.get("forward_pe", 18.0))
    intr_pe = float(row.get("intrinsic_pe", price))
    intr_dcf = float(row.get("intrinsic_dcf", price))
    intr_ri = float(row.get("intrinsic_ri", price))
    intr_yield = float(row.get("intrinsic_yield", price))
    
    # Riesgo y cola
    sortino = float(row.get("sortino_1y", 1.0))
    cvar95 = float(row.get("cvar_95_daily", -0.025)) * 100.0
    vol1y = float(row.get("volatility_1y", 0.16)) * 100.0
    mdd1y = float(row.get("max_drawdown_1y", -0.10)) * 100.0
    ret1y = float(row.get("ret_1y", 0.12)) * 100.0
    
    # Monte Carlo stats
    if mc_stats is None:
        mc_stats = {
            "p10_bear": price * 0.85,
            "p50_base": price * 1.02,
            "p90_bull": price * 1.25,
            "prob_undervalued_pct": 52.0,
            "var_95_pct": 12.0
        }
    
    p10 = float(mc_stats.get("p10_bear", price * 0.85))
    p50 = float(mc_stats.get("p50_base", price * 1.02))
    p90 = float(mc_stats.get("p90_bull", price * 1.25))
    mc_prob = float(mc_stats.get("prob_undervalued_pct", 50.0))
    
    # Holdings y Sectores
    holdings_list = []
    try:
        raw_h = row.get("top_holdings_json", "[]")
        holdings_list = json.loads(raw_h) if isinstance(raw_h, str) else (raw_h or [])
    except Exception:
        holdings_list = []
        
    sectors_dict = {}
    try:
        raw_s = row.get("sector_weights_json", "{}")
        sectors_dict = json.loads(raw_s) if isinstance(raw_s, str) else (raw_s or {})
    except Exception:
        sectors_dict = {}

    date_str = datetime.datetime.now().strftime("%d %b %Y, %H:%M UTC")
    upside_color = "#00E676" if upside >= 0 else "#FF2A6D"
    upside_sign = "+" if upside >= 0 else ""
    gap_color = "#00E676" if gap_bps >= 0 else "#FF2A6D"
    gap_sign = "+" if gap_bps >= 0 else ""

    # Generación de filas de holdings
    holdings_rows = ""
    for h in holdings_list[:8]:
        sym = h.get("symbol", "N/A")
        h_name = h.get("name", sym)
        w = float(h.get("weight_pct", 0.0))
        holdings_rows += f"""
        <tr>
            <td style="font-weight:700; color:#00E5FF;">{sym}</td>
            <td style="color:#C5CEE0;">{h_name}</td>
            <td style="text-align:right; font-weight:700; color:#FFFFFF;">{w:.1f}%</td>
            <td style="width:120px; padding-left:10px;">
                <div style="background:#1C222B; border-radius:3px; height:8px; width:100%;">
                    <div style="background:#00E5FF; height:8px; border-radius:3px; width:{min(100.0, w*4):.1f}%;"></div>
                </div>
            </td>
        </tr>
        """

    # Generación de filas de sectores
    sectors_rows = ""
    for s_name, s_val in sorted(sectors_dict.items(), key=lambda x: float(x[1]), reverse=True)[:8]:
        s_pct = float(s_val)
        sectors_rows += f"""
        <tr>
            <td style="color:#C5CEE0;">{s_name.replace('_', ' ').title()}</td>
            <td style="text-align:right; font-weight:700; color:#FFFFFF;">{s_pct:.1f}%</td>
            <td style="width:120px; padding-left:10px;">
                <div style="background:#1C222B; border-radius:3px; height:8px; width:100%;">
                    <div style="background:#B388FF; height:8px; border-radius:3px; width:{min(100.0, s_pct*2):.1f}%;"></div>
                </div>
            </td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Tear Sheet Institucional - {ticker} ({name})</title>
<style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
        background-color: #181B20;
        color: #E2E8F0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        line-height: 1.5;
        padding: 24px;
    }}
    .container {{
        max-width: 1100px;
        margin: 0 auto;
        background: #222730;
        border: 1px solid #2E3644;
        border-radius: 12px;
        padding: 32px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.5);
    }}
    .header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        border-bottom: 2px solid #2E3644;
        padding-bottom: 20px;
        margin-bottom: 24px;
    }}
    .badge {{
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    .badge-cyan {{ background: rgba(0,229,255,0.15); color: #00E5FF; border: 1px solid #00E5FF; }}
    .badge-tier {{ background: rgba(0,230,118,0.15); color: #00E676; border: 1px solid #00E676; }}
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 24px;
    }}
    .kpi-card {{
        background: #181B20;
        border: 1px solid #2E3644;
        border-radius: 8px;
        padding: 16px;
    }}
    .kpi-label {{
        font-size: 11px;
        text-transform: uppercase;
        color: #8C9BAE;
        font-weight: 600;
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-size: 24px;
        font-weight: 800;
        color: #FFFFFF;
        font-family: 'SF Mono', Consolas, monospace;
    }}
    .kpi-sub {{
        font-size: 12px;
        color: #8C9BAE;
        margin-top: 4px;
    }}
    .section-title {{
        font-size: 15px;
        font-weight: 700;
        color: #00E5FF;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin: 24px 0 12px 0;
        border-left: 3px solid #00E5FF;
        padding-left: 8px;
    }}
    .table-container {{
        background: #181B20;
        border: 1px solid #2E3644;
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 20px;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
    }}
    th {{
        background: #1C222B;
        color: #8C9BAE;
        text-align: left;
        padding: 10px 14px;
        font-size: 11px;
        text-transform: uppercase;
        font-weight: 700;
        border-bottom: 1px solid #2E3644;
    }}
    td {{
        padding: 10px 14px;
        border-bottom: 1px solid #252D3A;
    }}
    tr:last-child td {{ border-bottom: none; }}
    .grid-2 {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
    }}
    .footer {{
        margin-top: 32px;
        padding-top: 16px;
        border-top: 1px solid #2E3644;
        display: flex;
        justify-content: space-between;
        font-size: 11px;
        color: #6E7C8E;
    }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px; flex-wrap:wrap;">
                <h1 style="font-size:28px; font-weight:800; color:#FFFFFF;">{ticker}</h1>
                <span class="badge badge-cyan">{category}</span>
                <span class="badge badge-tier">Rating Tier {alpha_tier}</span>
                <span class="badge" style="background:rgba(255,196,0,0.15); color:#FFC400; border:1px solid #FFC400;">Score {quant_score:.1f} / 100</span>
                {eu_badge_html}
            </div>
            <p style="font-size:15px; color:#A0AEC0;">{name} &bull; Región: <strong style="color:#FFF;">{region}</strong></p>
        </div>
        <div style="text-align:right;">
            <div style="font-size:11px; color:#8C9BAE; text-transform:uppercase; font-weight:600;">Estado de Valoración</div>
            <div style="font-size:16px; font-weight:700; color:{upside_color}; margin-top:2px;">{val_status}</div>
            <div style="font-size:11px; color:#6E7C8E; margin-top:4px;">Generado: {date_str}</div>
        </div>
    </div>

    <!-- KPI Grid -->
    <div class="kpi-grid">
        <div class="kpi-card" style="border-left: 3px solid #00E5FF;">
            <div class="kpi-label">Precio vs Valor Intrínseco</div>
            <div class="kpi-value">${price:.2f} <span style="font-size:16px; font-weight:400; color:#8C9BAE;">/ ${intrinsic:.2f}</span></div>
            <div class="kpi-sub">Upside Intrínseco: <strong style="color:{upside_color};">{upside_sign}{upside:.2f}%</strong></div>
        </div>
        <div class="kpi-card" style="border-left: 3px solid #00E676;">
            <div class="kpi-label">Reverse DCF (Crecimiento Implícito)</div>
            <div class="kpi-value">{g_implied:.2f}%</div>
            <div class="kpi-sub">Gap vs Fundamental: <strong style="color:{gap_color};">{gap_sign}{gap_bps:.0f} bps</strong> (Est: {g_stage1:.2f}%)</div>
        </div>
        <div class="kpi-card" style="border-left: 3px solid #B388FF;">
            <div class="kpi-label">Equity Duration & Coste Capital</div>
            <div class="kpi-value">{eq_duration:.1f} <span style="font-size:14px; color:#8C9BAE;">Años</span></div>
            <div class="kpi-sub">Coste de Capital (ke): <strong style="color:#FFF;">{ke_pct:.2f}%</strong> &bull; ROE: {roe_pct:.1f}%</div>
        </div>
        <div class="kpi-card" style="border-left: 3px solid #FFC400;">
            <div class="kpi-label">Timing Operativo & Asignación</div>
            <div class="kpi-value">{timing_score:.0f} <span style="font-size:14px; color:#8C9BAE;">/ 100</span></div>
            <div class="kpi-sub">Sugerencia Half-Kelly: <strong style="color:#FFC400;">{half_kelly:.1f}%</strong> &bull; Chandelier: ${chandelier:.2f}</div>
        </div>
    </div>

    <!-- Valoración y Descomposición EPV/PVGO -->
    <div class="section-title">Descomposición Institucional de Valoración Multi-Modelo & EPV/PVGO</div>
    <div class="grid-2">
        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Pilar de Valoración</th>
                        <th style="text-align:right;">Precio Estimado</th>
                        <th style="text-align:right;">Descuento / Prima</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="font-weight:600; color:#FFF;">Fair P/E Justificado</td>
                        <td style="text-align:right; font-weight:700; color:#00E5FF;">${intr_pe:.2f}</td>
                        <td style="text-align:right; color:{'#00E676' if intr_pe >= price else '#FF2A6D'};">{'+' if intr_pe >= price else ''}{((intr_pe - price)/price)*100.0:.1f}%</td>
                    </tr>
                    <tr>
                        <td style="font-weight:600; color:#FFF;">DCF Damodaran 2-Etapas</td>
                        <td style="text-align:right; font-weight:700; color:#FFC400;">${intr_dcf:.2f}</td>
                        <td style="text-align:right; color:{'#00E676' if intr_dcf >= price else '#FF2A6D'};">{'+' if intr_dcf >= price else ''}{((intr_dcf - price)/price)*100.0:.1f}%</td>
                    </tr>
                    <tr>
                        <td style="font-weight:600; color:#FFF;">Residual Income P/B-ROE</td>
                        <td style="text-align:right; font-weight:700; color:#2979FF;">${intr_ri:.2f}</td>
                        <td style="text-align:right; color:{'#00E676' if intr_ri >= price else '#FF2A6D'};">{'+' if intr_ri >= price else ''}{((intr_ri - price)/price)*100.0:.1f}%</td>
                    </tr>
                    <tr>
                        <td style="font-weight:600; color:#FFF;">Total Shareholder Yield</td>
                        <td style="text-align:right; font-weight:700; color:#B388FF;">${intr_yield:.2f}</td>
                        <td style="text-align:right; color:{'#00E676' if intr_yield >= price else '#FF2A6D'};">{'+' if intr_yield >= price else ''}{((intr_yield - price)/price)*100.0:.1f}%</td>
                    </tr>
                    <tr style="background:#1F2733; font-weight:700;">
                        <td style="color:#00E5FF;">Compuesto Ponderado Final</td>
                        <td style="text-align:right; color:#00E5FF; font-size:15px;">${intrinsic:.2f}</td>
                        <td style="text-align:right; color:{upside_color}; font-size:15px;">{upside_sign}{upside:.2f}%</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Componente EPV / PVGO</th>
                        <th style="text-align:right;">Valor ($)</th>
                        <th style="text-align:right;">% del Precio</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="color:#C5CEE0;">Earnings Power Value (EPV Sin Crecimiento)</td>
                        <td style="text-align:right; font-weight:700; color:#FFF;">${epv_val:.2f}</td>
                        <td style="text-align:right; color:#8C9BAE;">{(epv_val / price)*100.0:.1f}%</td>
                    </tr>
                    <tr>
                        <td style="color:#C5CEE0;">PVGO Descontado por el Mercado</td>
                        <td style="text-align:right; font-weight:700; color:#FFC400;">${pvgo_mkt:.2f}</td>
                        <td style="text-align:right; color:#FFC400;">{pvgo_pct:.1f}%</td>
                    </tr>
                    <tr>
                        <td style="color:#C5CEE0;">PVGO Intrínseco Justificado por Modelo</td>
                        <td style="text-align:right; font-weight:700; color:#00E676;">${pvgo_intr:.2f}</td>
                        <td style="text-align:right; color:#00E676;">{(pvgo_intr / price)*100.0:.1f}%</td>
                    </tr>
                    <tr>
                        <td style="color:#C5CEE0;">Monte Carlo Estocástico P10 (Soporte Bear)</td>
                        <td style="text-align:right; font-weight:700; color:#FF2A6D;">${p10:.2f}</td>
                        <td style="text-align:right; color:#FF2A6D;">{((p10 - price)/price)*100.0:.1f}%</td>
                    </tr>
                    <tr>
                        <td style="color:#C5CEE0;">Monte Carlo Estocástico P90 (Techo Bull)</td>
                        <td style="text-align:right; font-weight:700; color:#00E676;">${p90:.2f}</td>
                        <td style="text-align:right; color:#00E676;">{((p90 - price)/price)*100.0:+.1f}%</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>

    <!-- Desglose de Cartera: Holdings y Sectores -->
    <div class="section-title">Composición Subyacente (Look-Through) & Exposición Sectorial</div>
    <div class="grid-2">
        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Ticker</th>
                        <th>Empresa Subyacente</th>
                        <th style="text-align:right;">Peso (%)</th>
                        <th>Distribución</th>
                    </tr>
                </thead>
                <tbody>
                    {holdings_rows}
                </tbody>
            </table>
        </div>

        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Sector Económico</th>
                        <th style="text-align:right;">Peso (%)</th>
                        <th>Exposición</th>
                    </tr>
                </thead>
                <tbody>
                    {sectors_rows}
                </tbody>
            </table>
        </div>
    </div>

    <!-- Métricas de Cola y Régimen -->
    <div class="section-title">Métricas de Riesgo de Cola, Momentum y Régimen Técnico</div>
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Régimen Técnico (Hurst + Chop)</div>
            <div style="font-size:16px; font-weight:700; color:#FFF; margin-top:4px;">{regime}</div>
            <div class="kpi-sub">Trailing Stop Chandelier: <strong style="color:#00E5FF;">${chandelier:.2f}</strong></div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Sortino Ratio (1Y)</div>
            <div class="kpi-value" style="color:{'#00E676' if sortino >= 1.0 else '#FFC400'};">{sortino:.2f}</div>
            <div class="kpi-sub">Retorno 1Y: <strong style="color:#FFF;">{ret1y:+.1f}%</strong> &bull; Volatilidad: {vol1y:.1f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Daily CVaR 95% (Expected Shortfall)</div>
            <div class="kpi-value" style="color:#FF2A6D;">{cvar95:.2f}%</div>
            <div class="kpi-sub">Máx Drawdown 1Y: <strong style="color:#FF2A6D;">{mdd1y:.1f}%</strong></div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Probabilidad Monte Carlo (Upside)</div>
            <div class="kpi-value" style="color:#00E676;">{mc_prob:.1f}%</div>
            <div class="kpi-sub">5.000 iteraciones t-Student (df=5)</div>
        </div>
    </div>

    <div class="footer">
        <div>GLOBAL INDEX & ETF QUANT TERMINAL &bull; Institutional Research Desk</div>
        <div>Uso exclusivo para análisis institucional y asignación táctica &bull; localhost:8504</div>
    </div>
</div>
</body>
</html>
"""
    return html


def generate_portfolio_report_html(portfolio_stats: dict, holdings_df: pd.DataFrame = None, xray_data: dict = None) -> str:
    """
    Genera un informe institucional completo de cartera en HTML5 con desglose de pesos,
    frontera eficiente, métricas de riesgo y Rayos-X Look-Through de empresas subyacentes.
    """
    date_str = datetime.datetime.now().strftime("%d %b %Y, %H:%M UTC")
    tickers = portfolio_stats.get("tickers", [])
    weights = portfolio_stats.get("weights", {})
    exp_ret = float(portfolio_stats.get("expected_return_pct", 10.0))
    vol = float(portfolio_stats.get("volatility_pct", 15.0))
    sharpe = float(portfolio_stats.get("sharpe_ratio", 0.65))
    upside = float(portfolio_stats.get("composite_upside_pct", 5.0))
    div_yield = float(portfolio_stats.get("dividend_yield_pct", 2.0))
    var95 = float(portfolio_stats.get("var_95_daily_pct", -1.8))
    
    # Filas de asignación de activos
    asset_rows = ""
    for t in tickers:
        w_val = float(weights.get(t, 0.0)) * 100.0
        row_match = holdings_df[holdings_df["ticker"] == t].iloc[0] if (holdings_df is not None and not holdings_df.empty and (holdings_df["ticker"] == t).any()) else {}
        name = row_match.get("name", t) if isinstance(row_match, pd.Series) else t
        cat = row_match.get("category", "General") if isinstance(row_match, pd.Series) else "General"
        reg = row_match.get("region", "Global") if isinstance(row_match, pd.Series) else "Global"
        u_etf = float(row_match.get("upside_pct", 0.0)) if isinstance(row_match, pd.Series) else 0.0
        ucits_eq = row_match.get("ucits_equivalent", "") if isinstance(row_match, pd.Series) else ""
        eu_acc = bool(row_match.get("eu_accessible", True)) if isinstance(row_match, pd.Series) else True
        eu_tag_html = f'<span style="background:rgba(0,230,118,0.12); color:#00E676; padding:2px 6px; border-radius:4px; font-size:11px; font-weight:600;">🇪🇺 {ucits_eq if ucits_eq else "UCITS"}</span>' if eu_acc else '<span style="background:rgba(255,42,109,0.12); color:#FF2A6D; padding:2px 6px; border-radius:4px; font-size:11px; font-weight:600;">🇺🇸 US</span>'
        
        asset_rows += f"""
        <tr>
            <td style="font-weight:700; color:#00E5FF;">{t}</td>
            <td style="color:#C5CEE0;">{name}</td>
            <td><span style="background:rgba(0,229,255,0.12); color:#00E5FF; padding:2px 8px; border-radius:4px; font-size:11px;">{cat}</span></td>
            <td style="color:#8C9BAE;">{reg}</td>
            <td>{eu_tag_html}</td>
            <td style="text-align:right; font-weight:700; color:{'#00E676' if u_etf >= 0 else '#FF2A6D'};">{'+' if u_etf >= 0 else ''}{u_etf:.1f}%</td>
            <td style="text-align:right; font-weight:800; color:#FFFFFF; font-size:14px;">{w_val:.1f}%</td>
            <td style="width:120px; padding-left:10px;">
                <div style="background:#1C222B; border-radius:3px; height:8px; width:100%;">
                    <div style="background:#00E5FF; height:8px; border-radius:3px; width:{min(100.0, w_val*2.5):.1f}%;"></div>
                </div>
            </td>
        </tr>
        """

    # Look-Through Top Companies
    xray_rows = ""
    if xray_data and "top_companies" in xray_data:
        for c in xray_data["top_companies"][:12]:
            c_sym = c.get("symbol", "N/A")
            c_name = c.get("name", c_sym)
            c_w = float(c.get("weight_pct", 0.0))
            c_etfs = ", ".join(c.get("etfs", []))
            xray_rows += f"""
            <tr>
                <td style="font-weight:700; color:#00E676;">{c_sym}</td>
                <td style="color:#C5CEE0;">{c_name}</td>
                <td style="text-align:right; font-weight:800; color:#FFFFFF;">{c_w:.2f}%</td>
                <td style="color:#8C9BAE; font-size:11px;">{c_etfs}</td>
                <td style="width:120px; padding-left:10px;">
                    <div style="background:#1C222B; border-radius:3px; height:8px; width:100%;">
                        <div style="background:#00E676; height:8px; border-radius:3px; width:{min(100.0, c_w*10):.1f}%;"></div>
                    </div>
                </td>
            </tr>
            """

    # Desglose Sectorial
    sec_rows = ""
    for s_name, s_w in sorted(portfolio_stats.get("sector_weights", {}).items(), key=lambda x: x[1], reverse=True)[:8]:
        sec_rows += f"""
        <tr>
            <td style="color:#C5CEE0;">{s_name}</td>
            <td style="text-align:right; font-weight:700; color:#FFFFFF;">{float(s_w):.1f}%</td>
            <td style="width:120px; padding-left:10px;">
                <div style="background:#1C222B; border-radius:3px; height:8px; width:100%;">
                    <div style="background:#B388FF; height:8px; border-radius:3px; width:{min(100.0, float(s_w)*2):.1f}%;"></div>
                </div>
            </td>
        </tr>
        """

    # Desglose Geográfico
    geo_rows = ""
    for c_name, c_w in sorted(portfolio_stats.get("country_weights", {}).items(), key=lambda x: x[1], reverse=True)[:8]:
        geo_rows += f"""
        <tr>
            <td style="color:#C5CEE0;">{c_name}</td>
            <td style="text-align:right; font-weight:700; color:#FFFFFF;">{float(c_w):.1f}%</td>
            <td style="width:120px; padding-left:10px;">
                <div style="background:#1C222B; border-radius:3px; height:8px; width:100%;">
                    <div style="background:#00E5FF; height:8px; border-radius:3px; width:{min(100.0, float(c_w)*2):.1f}%;"></div>
                </div>
            </td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Informe Institucional de Cartera Cuantitativa</title>
<style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
        background-color: #181B20;
        color: #E2E8F0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        line-height: 1.5;
        padding: 24px;
    }}
    .container {{
        max-width: 1100px;
        margin: 0 auto;
        background: #222730;
        border: 1px solid #2E3644;
        border-radius: 12px;
        padding: 32px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.5);
    }}
    .header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        border-bottom: 2px solid #2E3644;
        padding-bottom: 20px;
        margin-bottom: 24px;
    }}
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 24px;
    }}
    .kpi-card {{
        background: #181B20;
        border: 1px solid #2E3644;
        border-radius: 8px;
        padding: 16px;
    }}
    .kpi-label {{
        font-size: 11px;
        text-transform: uppercase;
        color: #8C9BAE;
        font-weight: 600;
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-size: 24px;
        font-weight: 800;
        color: #FFFFFF;
        font-family: 'SF Mono', Consolas, monospace;
    }}
    .kpi-sub {{
        font-size: 12px;
        color: #8C9BAE;
        margin-top: 4px;
    }}
    .section-title {{
        font-size: 15px;
        font-weight: 700;
        color: #00E5FF;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin: 24px 0 12px 0;
        border-left: 3px solid #00E5FF;
        padding-left: 8px;
    }}
    .table-container {{
        background: #181B20;
        border: 1px solid #2E3644;
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 20px;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
    }}
    th {{
        background: #1C222B;
        color: #8C9BAE;
        text-align: left;
        padding: 10px 14px;
        font-size: 11px;
        text-transform: uppercase;
        font-weight: 700;
        border-bottom: 1px solid #2E3644;
    }}
    td {{
        padding: 10px 14px;
        border-bottom: 1px solid #252D3A;
    }}
    tr:last-child td {{ border-bottom: none; }}
    .grid-2 {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
    }}
    .footer {{
        margin-top: 32px;
        padding-top: 16px;
        border-top: 1px solid #2E3644;
        display: flex;
        justify-content: space-between;
        font-size: 11px;
        color: #6E7C8E;
    }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">
                <h1 style="font-size:26px; font-weight:800; color:#FFFFFF;">Cartera Cuantitativa Institucional</h1>
                <span style="background:rgba(0,229,255,0.15); color:#00E5FF; border:1px solid #00E5FF; padding:4px 10px; border-radius:6px; font-size:11px; font-weight:700;">{len(tickers)} ETFs Asignados</span>
            </div>
            <p style="font-size:14px; color:#A0AEC0;">Optimización de Markowitz & Black-Litterman con Vistas de Valoración Intrínseca</p>
        </div>
        <div style="text-align:right;">
            <div style="font-size:11px; color:#8C9BAE; text-transform:uppercase; font-weight:600;">Fecha de Emisión</div>
            <div style="font-size:14px; font-weight:700; color:#FFFFFF; margin-top:2px;">{date_str}</div>
        </div>
    </div>

    <!-- KPI Grid de Cartera -->
    <div class="kpi-grid">
        <div class="kpi-card" style="border-left: 3px solid #00E676;">
            <div class="kpi-label">Retorno Esperado Anualizado</div>
            <div class="kpi-value" style="color:#00E676;">{exp_ret:.2f}%</div>
            <div class="kpi-sub">Volatilidad: <strong style="color:#FFF;">{vol:.2f}%</strong></div>
        </div>
        <div class="kpi-card" style="border-left: 3px solid #00E5FF;">
            <div class="kpi-label">Ratio de Sharpe (Rf = 4.0%)</div>
            <div class="kpi-value" style="color:#00E5FF;">{sharpe:.2f}</div>
            <div class="kpi-sub">Frontera Eficiente Tangente</div>
        </div>
        <div class="kpi-card" style="border-left: 3px solid #FFC400;">
            <div class="kpi-label">Upside Intrínseco Ponderado</div>
            <div class="kpi-value" style="color:#FFC400;">+{upside:.2f}%</div>
            <div class="kpi-sub">Dividend Yield: <strong style="color:#FFF;">{div_yield:.2f}%</strong></div>
        </div>
        <div class="kpi-card" style="border-left: 3px solid #FF2A6D;">
            <div class="kpi-label">Daily VaR 95%</div>
            <div class="kpi-value" style="color:#FF2A6D;">{var95:.2f}%</div>
            <div class="kpi-sub">Pérdida máxima esperada a 1 día</div>
        </div>
    </div>

    <!-- Asignación de Activos -->
    <div class="section-title">Asignación Óptima de Activos (ETFs)</div>
    <div class="table-container">
        <table>
            <thead>
                <tr>
                    <th>Ticker</th>
                    <th>Nombre del Índice / ETF</th>
                    <th>Categoría</th>
                    <th>Región</th>
                    <th>Acceso UE / Réplica</th>
                    <th style="text-align:right;">Upside</th>
                    <th style="text-align:right;">Peso (%)</th>
                    <th>Asignación</th>
                </tr>
            </thead>
            <tbody>
                {asset_rows}
            </tbody>
        </table>
    </div>

    <!-- Rayos-X Look-Through de Empresas Subyacentes -->
    {'<div class="section-title">Rayos-X Look-Through: Top Compañías Reales Subyacentes</div><div class="table-container"><table><thead><tr><th>Ticker</th><th>Empresa</th><th style="text-align:right;">Peso en Cartera</th><th>ETFs Contribuyentes</th><th>Exposición</th></tr></thead><tbody>' + xray_rows + '</tbody></table></div>' if xray_rows else ''}

    <!-- Desglose Sectorial y Geográfico -->
    <div class="section-title">Distribución de Riesgo: Sectores y Geografía</div>
    <div class="grid-2">
        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Sector Económico</th>
                        <th style="text-align:right;">Peso Cartera</th>
                        <th>Distribución</th>
                    </tr>
                </thead>
                <tbody>
                    {sec_rows}
                </tbody>
            </table>
        </div>

        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>País / Región</th>
                        <th style="text-align:right;">Peso Cartera</th>
                        <th>Distribución</th>
                    </tr>
                </thead>
                <tbody>
                    {geo_rows}
                </tbody>
            </table>
        </div>
    </div>

    <div class="footer">
        <div>GLOBAL INDEX & ETF QUANT TERMINAL &bull; Institutional Research Desk</div>
        <div>Optimizador Black-Litterman / Markowitz &bull; localhost:8504</div>
    </div>
</div>
</body>
</html>
"""
    return html


def generate_order_sheet_html(orders_df: pd.DataFrame, summary: dict) -> str:
    """
    Genera un informe ejecutivo institucional en HTML autocontenido con la Hoja de Órdenes
    real para ejecución directa en broker (Desk Order Sheet).
    """
    date_str = datetime.datetime.now().strftime("%d %b %Y, %H:%M UTC")
    sym = summary.get("currency_sym", "€")
    cur = summary.get("currency", "EUR")

    total_cap = f"{summary.get('total_capital', 50000.0):,.2f} {sym}"
    total_inv = f"{summary.get('total_invested', 0.0):,.2f} {sym}"
    cash_res = f"{summary.get('cash_reserve', 0.0):,.2f} {sym} ({summary.get('cash_reserve_pct', 0.0):.1f}%)"
    stop_risk = f"{summary.get('total_stop_risk', 0.0):,.2f} {sym} ({summary.get('total_stop_risk_pct', 0.0):.2f}%)"
    upside_cash = f"{summary.get('total_upside_cash', 0.0):,.2f} {sym} ({summary.get('total_upside_pct', 0.0):.1f}%)"
    div_cash = f"{summary.get('total_annual_div_cash', 0.0):,.2f} {sym} (Yield: {summary.get('portfolio_div_yield_pct', 0.0):.2f}%)"
    rr_ratio = f"{summary.get('portfolio_risk_reward_ratio', 0.0):.2f}x"

    rows_html = ""
    if orders_df is not None and not orders_df.empty:
        for _, r in orders_df.iterrows():
            verdict = str(r.get("verdict", "🟡 MANTENER"))
            v_color = "#00E676" if "COMPRA" in verdict else ("#00E5FF" if "ACUMULAR" in verdict else ("#FF6D00" if "TRAMPA" in verdict else ("#FF2A6D" if "SOBREVALORADO" in verdict else "#FFC400")))
            ucits_rep = str(r.get("ucits_equivalent", "—")) if str(r.get("ucits_equivalent", "")) else "—"
            rows_html += f"""
            <tr>
                <td style="font-weight:700; color:#00E5FF;">{r.get('ticker', '')}</td>
                <td style="color:#CFD8DC;">{r.get('name', '')}</td>
                <td style="color:#00E676; font-weight:600; font-size:11px;">{ucits_rep}</td>
                <td><span style="background:rgba(255,255,255,0.06); padding:3px 8px; border-radius:4px; font-weight:600; color:{v_color}; font-size:11px;">{verdict}</span></td>
                <td style="text-align:right; font-weight:600;">{r.get('target_weight_pct', 0.0):.1f}%</td>
                <td style="text-align:right;">{r.get('price_local', 0.0):,.2f} {sym}</td>
                <td style="text-align:right; font-weight:700; color:#00E676; font-size:13px;">{int(r.get('shares_to_buy', 0))}</td>
                <td style="text-align:right; font-weight:600;">{r.get('invested_local', 0.0):,.2f} {sym}</td>
                <td style="text-align:right; color:#FF5252;">{r.get('stop_loss_level', 0.0):,.2f} {sym}</td>
                <td style="text-align:right; color:#FF5252;">-{r.get('max_stop_risk_local', 0.0):,.2f} {sym}</td>
                <td style="text-align:right; color:#00E676;">{r.get('target_price_12m', 0.0):,.2f} {sym}</td>
                <td style="text-align:right; color:#00E676;">+{r.get('upside_potential_cash_local', 0.0):,.2f} {sym}</td>
                <td style="text-align:right; color:#FFD700;">{r.get('annual_div_cash_local', 0.0):,.2f} {sym}</td>
                <td style="text-align:right; font-weight:600;">{r.get('risk_reward_ratio', 0.0):.2f}x</td>
            </tr>
            """

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Hoja de Órdenes Broker &bull; GLOBAL INDEX & ETF QUANT TERMINAL</title>
<style>
    body {{
        background-color: #12151A;
        color: #E2E8F0;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        margin: 0;
        padding: 30px;
    }}
    .container {{
        max-width: 1200px;
        margin: 0 auto;
        background: #181B20;
        border: 1px solid #2B313D;
        border-radius: 12px;
        padding: 32px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }}
    .header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #2B313D;
        padding-bottom: 20px;
        margin-bottom: 24px;
    }}
    .title {{
        font-size: 24px;
        font-weight: 800;
        color: #F8FAFC;
    }}
    .subtitle {{
        font-size: 13px;
        color: #94A3B8;
        margin-top: 4px;
    }}
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 28px;
    }}
    .kpi-card {{
        background: #222730;
        border: 1px solid #2B313D;
        border-radius: 8px;
        padding: 14px 16px;
    }}
    .kpi-label {{
        font-size: 11px;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
    }}
    .kpi-value {{
        font-size: 18px;
        font-weight: 700;
        margin-top: 6px;
        color: #F8FAFC;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        margin-top: 10px;
        font-size: 12px;
    }}
    th {{
        background: #222730;
        color: #94A3B8;
        padding: 10px 12px;
        text-align: left;
        font-weight: 600;
        border-bottom: 2px solid #2B313D;
    }}
    td {{
        padding: 10px 12px;
        border-bottom: 1px solid #222730;
    }}
    tr:hover td {{
        background: rgba(255, 255, 255, 0.02);
    }}
    .footer {{
        margin-top: 32px;
        padding-top: 16px;
        border-top: 1px solid #2B313D;
        display: flex;
        justify-content: space-between;
        font-size: 11px;
        color: #64748B;
    }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <div class="title">📋 Hoja de Órdenes de Ejecución para Broker</div>
            <div class="subtitle">Asignación de Capital Real en {cur} ({sym}) &bull; Número Exacto de Participaciones y Cobertura Stop-Loss</div>
        </div>
        <div style="text-align:right; font-size:12px; color:#94A3B8;">
            <div>Fecha: <strong style="color:#F8FAFC;">{date_str}</strong></div>
            <div style="margin-top:4px;">Moneda: <strong style="color:#00E5FF;">{cur} ({sym})</strong></div>
        </div>
    </div>

    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Capital Total Asignado</div>
            <div class="kpi-value" style="color:#00E5FF;">{total_cap}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Invertido en Participaciones</div>
            <div class="kpi-value" style="color:#F8FAFC;">{total_inv}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Remanente de Liquidez</div>
            <div class="kpi-value" style="color:#FFC400;">{cash_res}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Riesgo Máximo Stop-Loss</div>
            <div class="kpi-value" style="color:#FF5252;">{stop_risk}</div>
        </div>
    </div>

    <div class="kpi-grid" style="margin-bottom:24px;">
        <div class="kpi-card">
            <div class="kpi-label">Beneficio Potencial Objetivo</div>
            <div class="kpi-value" style="color:#00E676;">{upside_cash}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Rendimiento por Dividendo Anual</div>
            <div class="kpi-value" style="color:#FFD700;">{div_cash}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Ratio Riesgo / Beneficio</div>
            <div class="kpi-value" style="color:#B388FF;">{rr_ratio}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Estado de la Cartera</div>
            <div class="kpi-value" style="color:#00E676;">LISTA PARA EJECUCIÓN</div>
        </div>
    </div>

    <table>
        <thead>
            <tr>
                <th>Ticker</th>
                <th>Nombre Activo</th>
                <th>Réplica UE (UCITS)</th>
                <th>Veredicto Mesa</th>
                <th style="text-align:right;">Peso %</th>
                 <th style="text-align:right;">Precio</th>
                <th style="text-align:right;">Títulos a Comprar</th>
                <th style="text-align:right;">Capital Asignado Real</th>
                <th style="text-align:right;">Stop-Loss</th>
                <th style="text-align:right;">Pérdida Stop</th>
                <th style="text-align:right;">Target 12M</th>
                <th style="text-align:right;">Beneficio Target</th>
                <th style="text-align:right;">Dividendo Anual</th>
                <th style="text-align:right;">Ratio R/B</th>
            </tr>
        </thead>
        <tbody>
            {rows_html}
        </tbody>
    </table>

    <div class="footer">
        <div>GLOBAL INDEX & ETF QUANT TERMINAL &bull; Generado automáticamente</div>
        <div>Cálculos basados en el modelo cuantitativo institucional de valoración multi-modelo</div>
    </div>
</div>
</body>
</html>
"""
    return html


def generate_one_page_factsheet_html(row: pd.Series, mc_stats: dict = None) -> str:
    """
    Genera una Factsheet Institucional Ejecutiva de 1 Página en HTML5/CSS autocontenido.
    Diseño de alta densidad con paleta pizarra institucional (#12151B / #1A1F27),
    cálculo de 7 modelos de valoración, diagnóstico Sloan, N_eff y semáforo de entrada.
    """
    ticker = str(row.get("ticker", "INDEX"))
    name = str(row.get("name", ticker))
    category = str(row.get("category", "General"))
    region = str(row.get("region", "Global"))
    price = float(row.get("price", 100.0))
    intrinsic = float(row.get("intrinsic_value_composite", price))
    upside = float(row.get("upside_pct", 0.0))
    quant_score = float(row.get("quant_score", 50.0))
    alpha_tier = str(row.get("alpha_tier", "A"))
    val_status = str(row.get("valuation_status", "En Valor Razonable"))
    actionable_verdict = str(row.get("actionable_verdict", "🟡 MANTENER"))
    timing_trigger = str(row.get("timing_trigger", "⚪ Esperar Confirmación de Señal"))
    portfolio_role = str(row.get("portfolio_role", "Crecimiento Secular (Core Compounder)"))

    eu_acc = bool(row.get("eu_accessible", True))
    ucits_eq = str(row.get("ucits_equivalent", ""))
    if eu_acc:
        eu_badge = f'<span style="background:rgba(0,230,118,0.15); color:#00E676; border:1px solid #00E676; padding:2px 8px; border-radius:4px; font-size:11px;">🇪🇺 APTO EUROPA (UCITS / PRIIPs){f" · Réplica: {ucits_eq}" if ucits_eq else ""}</span>'
    else:
        eu_badge = '<span style="background:rgba(255,42,109,0.15); color:#FF2A6D; border:1px solid #FF2A6D; padding:2px 8px; border-radius:4px; font-size:11px;">🇺🇸 NO UCITS (EE.UU.)</span>'

    fwd_pe = float(row.get("forward_pe", 18.0))
    fair_pe = float(row.get("fair_pe", 18.0))
    pb = float(row.get("price_to_book", 2.5))
    just_pb = float(row.get("justified_pb", 2.5))
    div_yield = float(row.get("dividend_yield", 0.02)) * 100.0
    beta = float(row.get("beta", 1.0))
    vol1y = float(row.get("volatility_1y", 0.16)) * 100.0
    cvar95 = float(row.get("cvar_95_daily", -0.025)) * 100.0
    sharpe = float(row.get("sharpe_1y", 0.5))
    sortino = float(row.get("sortino_1y", 0.8))
    ret_12m = float(row.get("expected_total_return_12m_pct", 8.0))
    ret_fx = float(row.get("expected_total_return_fx_adjusted", ret_12m))
    ke = float(row.get("cost_of_equity", 0.085)) * 100.0
    implied_roic = float(row.get("implied_roic", 0.12)) * 100.0
    eva_spread = float(row.get("eva_spread_pct", 3.5))

    neff = float(row.get("n_eff", 30.0))
    hhi = float(row.get("hhi", 330.0))
    megacap_warn = str(row.get("megacap_concentration_warning", ""))
    sloan_grade = str(row.get("sloan_quality_grade", "Neutro"))
    sloan_ratio = float(row.get("sloan_accrual_ratio", -0.01))
    pricing_power = float(row.get("pricing_power_score", 65.0))

    # 7 Pilares de Valoración
    models = [
        ("Pilar 1: Fair P/E Fundamental Estructural", float(row.get("intrinsic_pe", price)), "#B388FF"),
        ("Pilar 2: DCF H-Model 2-Etapas FCFE", float(row.get("intrinsic_dcf", price)), "#00E5FF"),
        ("Pilar 3: Suma de Partes Sectorial (SOTP)", float(row.get("intrinsic_sotp", price)), "#00E5FF"),
        ("Pilar 4: Creación de Valor por Reinversión (CFROI)", float(row.get("intrinsic_cfroi", price * 0.95)), "#00E676"),
        ("Pilar 5: CAPE Beneficio Normalizado por Ciclo", float(row.get("intrinsic_cape", price)), "#FF2A6D"),
        ("Pilar 6: Residual Income Ohlson P/B-ROE", float(row.get("intrinsic_ri", price)), "#2979FF"),
        ("Pilar 7: Total Shareholder Yield & Retorno Normalizado", float(row.get("intrinsic_yield", price)), "#FFC400")
    ]

    model_rows = ""
    for m_name, m_val, m_col in models:
        m_up = ((m_val - price) / price) * 100.0
        up_col = "#00E676" if m_up >= 0 else "#FF5252"
        up_sign = "+" if m_up >= 0 else ""
        model_rows += f"""<tr>
            <td style="color:{m_col}; font-weight:600;">{m_name}</td>
            <td style="text-align:right; font-family:'Roboto Mono',monospace; font-weight:700;">{m_val:.2f}</td>
            <td style="text-align:right; font-family:'Roboto Mono',monospace; color:{up_col}; font-weight:700;">{up_sign}{m_up:.2f}%</td>
        </tr>"""

    # Sectores Top 5
    sec_json = row.get("sector_weights_json", "{}")
    sec_dict = json.loads(sec_json) if isinstance(sec_json, str) else {}
    sorted_sec = sorted(sec_dict.items(), key=lambda x: x[1], reverse=True)[:5]
    sec_rows = ""
    for s_name, s_pct in sorted_sec:
        sec_rows += f"""<div style="display:flex; justify-content:space-between; margin-bottom:4px; font-size:11px;">
            <span>{s_name.replace('_', ' ').title()}</span>
            <span style="font-family:'Roboto Mono',monospace; color:#00E5FF; font-weight:600;">{s_pct:.1f}%</span>
        </div>
        <div style="height:4px; background:#1E242D; border-radius:2px; margin-bottom:8px;">
            <div style="width:{min(s_pct, 100):.1f}%; height:100%; background:#00E5FF; border-radius:2px;"></div>
        </div>"""

    # Holdings Top 5
    hold_json = row.get("top_holdings_json", "[]")
    hold_list = json.loads(hold_json) if isinstance(hold_json, str) else []
    hold_rows = ""
    for h in hold_list[:5]:
        h_sym = h.get("symbol", "")
        h_nm = h.get("name", "")[:22]
        h_w = float(h.get("weight_pct", 0.0))
        hold_rows += f"""<div style="display:flex; justify-content:space-between; margin-bottom:4px; font-size:11px;">
            <span><strong style="color:#FFF;">{h_sym}</strong> <span style="color:#8899A6;">{h_nm}</span></span>
            <span style="font-family:'Roboto Mono',monospace; color:#00E676; font-weight:600;">{h_w:.2f}%</span>
        </div>"""

    upside_color = "#00E676" if upside >= 0 else "#FF5252"
    upside_sign = "+" if upside >= 0 else ""
    now_str = datetime.datetime.now().strftime("%d/%m/%Y %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>{ticker} - One-Page Institutional Factsheet</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Roboto+Mono:wght@500;700&display=swap');
@page {{ size: A4 portrait; margin: 10mm; }}
* {{ box-sizing: border-box; margin:0; padding:0; }}
body {{ background-color:#101317; color:#E0E6ED; font-family:'Inter',sans-serif; font-size:12px; line-height:1.35; }}
.sheet-container {{ max-width:980px; margin:0 auto; padding:16px; background:#16191E; border:1px solid #232832; border-radius:8px; }}
.header {{ display:flex; justify-content:space-between; align-items:flex-start; border-bottom:1px solid #232832; padding-bottom:12px; margin-bottom:12px; }}
.title-box h1 {{ font-size:22px; color:#FFF; font-weight:800; letter-spacing:-0.5px; margin-bottom:4px; }}
.title-box .sub {{ font-size:11px; color:#8899A6; text-transform:uppercase; letter-spacing:0.8px; }}
.badges {{ display:flex; gap:6px; flex-wrap:wrap; margin-top:6px; }}
.kpi-row {{ display:grid; grid-template-columns:repeat(6, 1fr); gap:8px; margin-bottom:12px; }}
.kpi-card {{ background:#1D222A; border:1px solid #2A313D; border-radius:6px; padding:8px; text-align:center; }}
.kpi-label {{ font-size:9.5px; color:#8899A6; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:2px; }}
.kpi-val {{ font-size:15px; font-weight:700; font-family:'Roboto Mono',monospace; }}
.grid-2col {{ display:grid; grid-template-columns:1.4fr 1fr; gap:12px; margin-bottom:12px; }}
.card {{ background:#1D222A; border:1px solid #2A313D; border-radius:6px; padding:12px; }}
.card-title {{ font-size:12px; font-weight:700; color:#FFF; text-transform:uppercase; letter-spacing:0.5px; border-bottom:1px solid #2A313D; padding-bottom:6px; margin-bottom:8px; }}
table {{ width:100%; border-collapse:collapse; font-size:11px; }}
th {{ text-align:left; color:#8899A6; font-size:9.5px; text-transform:uppercase; padding:4px 6px; border-bottom:1px solid #2A313D; }}
td {{ padding:4px 6px; border-bottom:1px solid rgba(42,49,61,0.5); }}
.footer {{ display:flex; justify-content:space-between; align-items:center; border-top:1px solid #232832; padding-top:8px; font-size:10px; color:#6B7C93; margin-top:8px; }}
@media print {{ body {{ background:#FFF; color:#111; }} .sheet-container {{ border:none; background:#FFF; }} .kpi-card, .card {{ background:#F8FAFC; border:1px solid #E2E8F0; color:#111; }} .kpi-val, .card-title {{ color:#111; }} }}
</style>
</head>
<body>
<div class="sheet-container">
    <div class="header">
        <div class="title-box">
            <h1>{ticker} &bull; {name}</h1>
            <div class="sub">GLOBAL INDEX & ETF QUANT TERMINAL &bull; {category} &bull; {region}</div>
            <div class="badges">
                {eu_badge}
                <span style="background:rgba(179,136,255,0.15); color:#B388FF; border:1px solid #B388FF; padding:2px 8px; border-radius:4px; font-size:11px;">Misión: {portfolio_role}</span>
                <span style="background:rgba(0,229,255,0.15); color:#00E5FF; border:1px solid #00E5FF; padding:2px 8px; border-radius:4px; font-size:11px;">{actionable_verdict}</span>
                <span style="background:rgba(255,196,0,0.15); color:#FFC400; border:1px solid #FFC400; padding:2px 8px; border-radius:4px; font-size:11px;">{timing_trigger}</span>
            </div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:24px; font-weight:800; font-family:'Roboto Mono',monospace; color:#00E5FF;">{quant_score:.1f}<span style="font-size:12px; color:#8899A6;">/100</span></div>
            <div style="font-size:11px; font-weight:700; color:#B388FF;">Rating Alfa: Tier {alpha_tier}</div>
            <div style="font-size:10px; color:#8899A6; margin-top:4px;">{now_str}</div>
        </div>
    </div>

    <div class="kpi-row">
        <div class="kpi-card">
            <div class="kpi-label">Precio Cotización</div>
            <div class="kpi-val" style="color:#FFF;">{price:.2f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Valor Intrínseco Compuesto</div>
            <div class="kpi-val" style="color:#00E5FF;">{intrinsic:.2f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Upside Fundamental</div>
            <div class="kpi-val" style="color:{upside_color};">{upside_sign}{upside:.2f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Retorno Esperado 12M</div>
            <div class="kpi-val" style="color:#00E676;">+{ret_12m:.1f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Forward P/E (vs Fair)</div>
            <div class="kpi-val">{fwd_pe:.1f}x <span style="font-size:10px; color:#8899A6;">({fair_pe:.1f}x)</span></div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Dividend Yield</div>
            <div class="kpi-val" style="color:#FFC400;">{div_yield:.2f}%</div>
        </div>
    </div>

    <div class="grid-2col">
        <div class="card">
            <div class="card-title">Arquitectura de Valoración Multi-Modelo (7 Pilares)</div>
            <table>
                <thead>
                    <tr>
                        <th>Modelo Cuantitativo Fundamental</th>
                        <th style="text-align:right;">Objetivo ($)</th>
                        <th style="text-align:right;">Upside vs Precio</th>
                    </tr>
                </thead>
                <tbody>
                    {model_rows}
                </tbody>
            </table>
            <div style="margin-top:10px; font-size:11px; color:#8899A6; border-top:1px solid #2A313D; padding-top:6px;">
                <strong>Diagnóstico de Valoración:</strong> {val_status}. Margen de Creación de Valor (EVA Spread): <strong style="color:#00E676;">+{eva_spread:.2f}%</strong> (ROIC Implícito {implied_roic:.1f}% vs Coste de Capital {ke:.1f}%).
            </div>
        </div>

        <div class="card">
            <div class="card-title">Estructura, Concentración y Calidad de Beneficios</div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px;">
                <div style="background:#15181F; padding:6px; border-radius:4px; border:1px solid #2A313D;">
                    <div style="font-size:9.5px; color:#8899A6; text-transform:uppercase;">N° Efectivo Acciones (N_eff)</div>
                    <div style="font-size:14px; font-family:'Roboto Mono',monospace; font-weight:700; color:#00E5FF;">{neff:.1f} <span style="font-size:9.5px; color:#8899A6;">(HHI: {hhi:.0f})</span></div>
                    {f'<div style="color:#FF5252; font-size:9px; font-weight:600;">⚠️ {megacap_warn}</div>' if megacap_warn else ''}
                </div>
                <div style="background:#15181F; padding:6px; border-radius:4px; border:1px solid #2A313D;">
                    <div style="font-size:9.5px; color:#8899A6; text-transform:uppercase;">Calidad Beneficio (Sloan)</div>
                    <div style="font-size:13px; font-weight:700; color:{'#00E676' if 'Alta' in sloan_grade else '#FFD700'};">{sloan_grade}</div>
                    <div style="font-size:9.5px; color:#8899A6;">Ratio Devengos: {sloan_ratio:.3f}</div>
                </div>
                <div style="background:#15181F; padding:6px; border-radius:4px; border:1px solid #2A313D;">
                    <div style="font-size:9.5px; color:#8899A6; text-transform:uppercase;">Poder de Fijación de Precios</div>
                    <div style="font-size:14px; font-family:'Roboto Mono',monospace; font-weight:700; color:#B388FF;">{pricing_power:.1f}<span style="font-size:9.5px; color:#8899A6;">/100</span></div>
                </div>
                <div style="background:#15181F; padding:6px; border-radius:4px; border:1px solid #2A313D;">
                    <div style="font-size:9.5px; color:#8899A6; text-transform:uppercase;">Riesgo y Volatilidad 1Y</div>
                    <div style="font-size:14px; font-family:'Roboto Mono',monospace; font-weight:700; color:#FFF;">{vol1y:.1f}% <span style="font-size:9.5px; color:#8899A6;">(Beta: {beta:.2f})</span></div>
                    <div style="font-size:9.5px; color:#8899A6;">Sharpe: {sharpe:.2f} &bull; Sortino: {sortino:.2f}</div>
                </div>
            </div>

            <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; border-top:1px solid #2A313D; padding-top:8px;">
                <div>
                    <div style="font-size:10px; font-weight:700; color:#8899A6; margin-bottom:4px; text-transform:uppercase;">Top Sectores</div>
                    {sec_rows}
                </div>
                <div>
                    <div style="font-size:10px; font-weight:700; color:#8899A6; margin-bottom:4px; text-transform:uppercase;">Top Participaciones</div>
                    {hold_rows}
                </div>
            </div>
        </div>
    </div>

    <div class="footer">
        <div>GLOBAL INDEX & ETF QUANT TERMINAL &bull; Documento Institucional de Análisis Cuantitativo</div>
        <div>Cálculos de 7 modelos convergentistas &bull; Todos los derechos reservados</div>
    </div>
</div>
</body>
</html>
"""
    return html


def export_tickers_for_platforms(tickers: list, format_type: str = "tradingview") -> str:
    """
    Exporta la lista de tickers seleccionados en formatos institucionales:
    - 'tradingview': Tickers separados por comas (ej: SPY, QQQ, SMH).
    - 'interactive_brokers': Listado CSV compatible con TWS (Symbol,Exchange,Currency,Type).
    - 'csv': Listado CSV plano de una columna.
    """
    clean_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if format_type.lower() == "tradingview":
        return ", ".join(clean_tickers)
    elif format_type.lower() in ["interactive_brokers", "ibkr"]:
        lines = ["Symbol,Exchange,Currency,SecurityType"]
        for t in clean_tickers:
            lines.append(f"{t},SMART,USD,STK")
        return "\n".join(lines)
    else:
        lines = ["Ticker"] + clean_tickers
        return "\n".join(lines)


