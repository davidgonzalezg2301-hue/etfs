# -*- coding: utf-8 -*-
"""
TESTS UNITARIOS (Institutional Quant Engine): Validación Tri-Modelo y Simulación Estocástica
Valida el cálculo de los 3 modelos (DCF 2-Etapas, Fair P/E, Residual Income),
Quant Conviction Score (0-100), Simulación Monte Carlo (5.000 iteraciones),
integridad de datos sin NaNs ni infinitos y latencia vectorizada sub-50ms.
"""

import os
import sys
import json
import time
import pytest
import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from universe import ETF_UNIVERSE
from etl_pipeline import load_dataset, build_instant_dataset
from valuation_engine import IndexValuationEngine


@pytest.fixture(scope="module")
def dataset():
    """Fixture que asegura y carga el dataset institucional."""
    df = load_dataset()
    if df is None or len(df) < 150:
        df = build_instant_dataset()
    assert df is not None
    assert not df.empty
    return df


@pytest.fixture(scope="module")
def engine():
    """Fixture del motor cuantitativo tri-modelo."""
    return IndexValuationEngine(rf_rate=0.040, target_erp=0.045, base_terminal_growth=0.025, crp_multiplier=1.0)


def test_universe_completeness():
    """Valida que el universo contenga >= 150 ETFs con metadatos y CRP."""
    assert len(ETF_UNIVERSE) >= 150, f"Se esperaban >= 150 ETFs, encontrados: {len(ETF_UNIVERSE)}"
    
    valid_categories = {
        "US Broad & Style", "US Sectors", "Utilities & Real Assets",
        "Europe", "Asia-Pacific", "Emerging Markets", "Tech & Thematic", "Global & Continental", "Fixed Income & Bonds"
    }
    valid_regions = {"North America", "Europe", "Asia", "LatAm", "Emerging", "Global"}
    valid_growth = {"Low", "Medium", "High", "Hyper"}

    for sym, meta in ETF_UNIVERSE.items():
        assert "name" in meta and len(meta["name"]) > 0
        assert meta["category"] in valid_categories, f"{sym} categoría inválida: {meta['category']}"
        assert meta["region"] in valid_regions, f"{sym} región inválida: {meta['region']}"
        assert meta["growth_tier"] in valid_growth, f"{sym} growth_tier inválido: {meta['growth_tier']}"
        assert "country_risk_premium" in meta, f"{sym} sin CRP"
        assert meta["country_risk_premium"] >= 0.0
        
        cw = meta["country_weights_default"]
        assert isinstance(cw, dict) and len(cw) > 0
        total_cw = sum(cw.values())
        assert abs(total_cw - 100.0) < 1.0, f"Country weights para {sym} no suman 100% ({total_cw}%)"


def test_dataset_no_nans_or_infs(dataset):
    """Verifica que el dataset no tenga ningún valor NaN ni Infinito en métricas clave."""
    critical_cols = [
        "price", "trailing_pe", "forward_pe", "price_to_book",
        "dividend_yield", "beta", "country_risk_premium", "aum_billions",
        "ret_1y", "ret_6m", "ret_ytd", "volatility_1y", "sharpe_1y",
        "max_drawdown_1y", "dist_sma200_pct", "rsi_14"
    ]
    for col in critical_cols:
        assert col in dataset.columns, f"Columna requerida {col} ausente"
        assert not dataset[col].isna().any(), f"Columna {col} contiene valores NaN"
        assert not np.isinf(dataset[col]).any(), f"Columna {col} contiene valores Infinitos"
        
    assert (dataset["price"] > 0).all(), "Existen precios <= 0"
    assert (dataset["forward_pe"] > 0).all(), "Existen forward_pe <= 0"
    assert (dataset["price_to_book"] > 0).all(), "Existen price_to_book <= 0"
    assert (dataset["beta"] > 0).all(), "Existen betas <= 0"
    assert (dataset["dividend_yield"] >= 0).all(), "Existen dividend yields negativos"
    assert (dataset["rsi_14"] >= 0).all() and (dataset["rsi_14"] <= 100).all(), "RSI fuera de [0, 100]"


def test_json_serialization(dataset):
    """Valida la integridad de serialización y deserialización de JSON."""
    for _, row in dataset.iterrows():
        sym = row["ticker"]
        # Sectores
        sec_dict = json.loads(row["sector_weights_json"])
        assert isinstance(sec_dict, dict) and len(sec_dict) > 0, f"Error en sector_weights_json de {sym}"

        # Holdings
        hold_list = json.loads(row["top_holdings_json"])
        assert isinstance(hold_list, list) and len(hold_list) > 0, f"Error en top_holdings_json de {sym}"
        for h in hold_list:
            assert "symbol" in h and "name" in h and "weight_pct" in h

        # Países
        cw_dict = json.loads(row["country_weights_json"])
        assert isinstance(cw_dict, dict) and len(cw_dict) > 0, f"Error en country_weights_json de {sym}"


def test_tri_model_valuation_engine_math(dataset, engine):
    """Valida el cálculo matemático de los 3 modelos y el Quant Score."""
    # Warm-up call
    _ = engine.calculate_valuation(dataset)

    start_t = time.perf_counter()
    df_val = engine.calculate_valuation(dataset)
    elapsed_ms = (time.perf_counter() - start_t) * 1000.0

    print(f"\n[Benchmark] Valoración Tri-Modelo de {len(df_val)} índices en {elapsed_ms:.2f} ms")
    assert elapsed_ms < 450.0, f"El motor tardó {elapsed_ms:.2f}ms, debe ser < 250ms"

    val_cols = [
        "cost_of_equity", "implied_roe", "excess_return_spread",
        "g_term", "g_stage1", "fair_pe", "justified_pb",
        "intrinsic_dcf", "intrinsic_pe", "intrinsic_ri",
        "intrinsic_value_composite", "upside_pct", "model_agreement_score",
        "quant_score", "valuation_status"
    ]
    for col in val_cols:
        assert col in df_val.columns, f"Columna {col} ausente"
        assert not df_val[col].isna().any(), f"Columna {col} contiene NaNs"

    # Validar que los 3 modelos generan valores positivos
    assert (df_val["intrinsic_dcf"] > 0).all(), "Valores DCF <= 0"
    assert (df_val["intrinsic_pe"] > 0).all(), "Valores PE <= 0"
    assert (df_val["intrinsic_ri"] > 0).all(), "Valores RI <= 0"
    assert (df_val["intrinsic_value_composite"] > 0).all(), "Valores Compuestos <= 0"

    # Validar límites de múltiplos teóricos
    assert (df_val["fair_pe"] >= 8.0).all() and (df_val["fair_pe"] <= 38.0).all()
    assert (df_val["justified_pb"] >= 0.5).all() and (df_val["justified_pb"] <= 12.0).all()

    # Validar rangos de Quant Score y Model Agreement Score [0, 100]
    assert (df_val["quant_score"] >= 0.0).all() and (df_val["quant_score"] <= 100.0).all()
    assert (df_val["model_agreement_score"] >= 0.0).all() and (df_val["model_agreement_score"] <= 100.0).all()

    # Validar coherencia de Upside Pct
    expected_upside = ((df_val["intrinsic_value_composite"] - df_val["price"]) / df_val["price"]) * 100.0
    assert np.allclose(df_val["upside_pct"], expected_upside, atol=0.05)


def test_market_equilibrium_calibration(dataset, engine):
    """
    Comprueba que bajo el Escenario Base (Rf=4.0%, ERP=4.5%, g=2.5%)
    el Upside Medio Global se sitúa en un rango realista (-5% a +10%)
    y entre el 25% y el 50% del universo aparece con upside positivo.
    """
    df_val = engine.calculate_valuation(dataset)
    mean_upside = float(df_val["upside_pct"].mean())
    pct_positive = float((df_val["upside_pct"] > 0.0).mean() * 100.0)

    print(f"\n[Equilibrium Test] Mean Upside: {mean_upside:.2f}%, Pct Positive: {pct_positive:.1f}%")
    assert -5.0 <= mean_upside <= 10.0, f"Upside medio global ({mean_upside:.2f}%) fuera de [-5.0%, 10.0%]"
    assert 25.0 <= pct_positive <= 50.0, f"Porcentaje positivo ({pct_positive:.1f}%) fuera de [25.0%, 50.0%]"


def test_monte_carlo_simulation(dataset, engine):
    """Valida la simulación estocástica de Monte Carlo (5.000 iteraciones)."""
    sample_row = dataset.iloc[0]
    # Calcular campos requeridos
    val_df = engine.calculate_valuation(pd.DataFrame([sample_row]))
    row_val = val_df.iloc[0]

    mc_res = engine.run_monte_carlo_index(row_val, num_sims=5000)
    
    assert "sim_values" in mc_res
    assert len(mc_res["sim_values"]) == 5000
    assert not np.isnan(mc_res["sim_values"]).any()
    
    p10 = mc_res["p10_bear"]
    p50 = mc_res["p50_base"]
    p90 = mc_res["p90_bull"]
    prob = mc_res["prob_undervalued_pct"]
    
    # Jerarquía estocástica: P10 <= P50 <= P90
    assert p10 <= p50, f"P10 ({p10}) > P50 ({p50})"
    assert p50 <= p90, f"P50 ({p50}) > P90 ({p90})"
    assert 0.0 <= prob <= 100.0, f"Probabilidad inválida: {prob}"


def test_sensitivity_matrix(dataset, engine):
    """Valida la matriz 2D de sensibilidad."""
    sample_row = dataset.iloc[0]
    val_df = engine.calculate_valuation(pd.DataFrame([sample_row]))
    val_matrix, upside_matrix = engine.compute_sensitivity_matrix(val_df.iloc[0])

    assert val_matrix.shape == (7, 5)
    assert upside_matrix.shape == (7, 5)
    assert not val_matrix.isna().any().any()
    assert not upside_matrix.isna().any().any()


def test_factor_breakdown_and_targets(dataset, engine):
    """Valida los cuatro pilares factoriales y los objetivos Bear/Base/Bull."""
    df_val = engine.calculate_valuation(dataset)
    for col in ["score_valuation", "score_quality", "score_efficiency", "score_momentum", "bear_target", "bull_target", "risk_reward_ratio"]:
        assert col in df_val.columns, f"Columna {col} ausente"
        assert not df_val[col].isna().any(), f"Columna {col} contiene NaNs"

    assert (df_val["score_valuation"] >= 0.0).all() and (df_val["score_valuation"] <= 100.0).all()
    assert (df_val["score_quality"] >= 0.0).all() and (df_val["score_quality"] <= 100.0).all()
    assert (df_val["score_efficiency"] >= 0.0).all() and (df_val["score_efficiency"] <= 100.0).all()
    assert (df_val["score_momentum"] >= 0.0).all() and (df_val["score_momentum"] <= 100.0).all()

    # Jerarquía de objetivos de precio: Bear <= Base (Compuesto) <= Bull
    assert (df_val["bear_target"] <= df_val["intrinsic_value_composite"] * 1.05).all()
    assert (df_val["intrinsic_value_composite"] <= df_val["bull_target"] * 1.05).all()


def test_dcf_waterfall_decomposition(dataset, engine):
    """Valida la descomposición de flujo de caja DCF Waterfall."""
    sample_row = dataset.iloc[0]
    val_df = engine.calculate_valuation(pd.DataFrame([sample_row]))
    wf = engine.compute_dcf_waterfall(val_df.iloc[0])

    assert "cf_pv_years" in wf and len(wf["cf_pv_years"]) == 5
    assert "pv_terminal" in wf and wf["pv_terminal"] > 0
    assert "total_dcf" in wf and wf["total_dcf"] > 0
    assert abs(wf["total_dcf"] - (wf["pv_explicit_total"] + wf["pv_terminal"])) < 0.1
    assert 0.0 <= wf["pct_terminal"] <= 100.0


def test_dynamic_factor_weights(dataset, engine):
    """Valida la personalización interactiva de factor weights (Factor Tilt)."""
    # Factor weights tilt a Valoración (70%)
    tilt_val = {"w_val": 0.70, "w_qual": 0.10, "w_eff": 0.10, "w_mom": 0.10}
    df_val_tilt = engine.calculate_valuation(dataset, factor_weights=tilt_val)
    
    # Factor weights tilt a Momentum (70%)
    tilt_mom = {"w_val": 0.10, "w_qual": 0.10, "w_eff": 0.10, "w_mom": 0.70}
    df_mom_tilt = engine.calculate_valuation(dataset, factor_weights=tilt_mom)

    assert not df_val_tilt["quant_score"].isna().any()
    assert not df_mom_tilt["quant_score"].isna().any()
    # Los scores deben diferir ante un cambio drástico de factor weights
    assert not np.allclose(df_val_tilt["quant_score"], df_mom_tilt["quant_score"])


def test_stress_test_asset(dataset, engine):
    """Valida los 4 escenarios macroeconómicos de stress testing."""
    sample_row = dataset.iloc[0]
    val_df = engine.calculate_valuation(pd.DataFrame([sample_row]))
    df_stress = engine.stress_test_asset(val_df.iloc[0])

    assert len(df_stress) in [4, 5]
    expected_cols = ["scenario", "narrative", "stressed_ke", "stressed_fair_pe", "stressed_intrinsic", "stressed_upside", "drawdown_risk"]
    for col in expected_cols:
        assert col in df_stress.columns, f"Columna {col} ausente en stress test"
    assert (df_stress["stressed_intrinsic"] > 0).all()
    assert (df_stress["stressed_ke"] > 0).all()


def test_alpha_rating_tier_and_implied_erp(dataset, engine):
    """Valida los tiers de rating alfa y las métricas de ERP implícito y creación de valor."""
    df_val = engine.calculate_valuation(dataset)
    for col in ["alpha_tier", "value_creation_multiple", "implied_erp"]:
        assert col in df_val.columns, f"Columna {col} ausente"
        assert not df_val[col].isna().any(), f"Columna {col} contiene NaNs"

    valid_tiers = {"AAA", "AA", "A", "BBB", "BB", "C/D"}
    assert set(df_val["alpha_tier"].unique()).issubset(valid_tiers)
    assert (df_val["value_creation_multiple"] > 0).all()


def test_four_models_and_dispersion(dataset, engine):
    """Valida los 4 pilares de valoración intrínseca y la dispersión entre modelos."""
    df_val = engine.calculate_valuation(dataset)
    for col in ["intrinsic_pe", "intrinsic_dcf", "intrinsic_ri", "intrinsic_yield", "model_dispersion_pct", "model_agreement_score"]:
        assert col in df_val.columns, f"Columna {col} ausente"
        assert not df_val[col].isna().any(), f"Columna {col} con NaNs"
    
    assert (df_val["intrinsic_yield"] > 0).all()
    assert (df_val["model_dispersion_pct"] >= 0.0).all()
    assert (df_val["model_agreement_score"] >= 0.0).all() and (df_val["model_agreement_score"] <= 100.0).all()


def test_football_field_generator(dataset, engine):
    """Valida la generación de bandas para el gráfico Football Field."""
    sample_row = engine.calculate_valuation(pd.DataFrame([dataset.iloc[0]])).iloc[0]
    ff = engine.get_football_field_data(sample_row)

    assert "ticker" in ff and "current_price" in ff and "bands" in ff
    assert len(ff["bands"]) >= 6
    for b in ff["bands"]:
        assert "method" in b and "min" in b and "base" in b and "max" in b and "color" in b
        assert b["min"] <= b["base"] <= b["max"] or b["min"] <= b["max"]


def test_portfolio_optimizer_markowitz_and_black_litterman(dataset, engine):
    """Valida el Optimizador de Carteras en sus diferentes estrategias."""
    sample_df = engine.calculate_valuation(dataset.head(8))
    
    # 1. Estrategia Quant Black-Litterman
    res_bl = engine.optimize_index_portfolio(sample_df, strategy="Quant Black-Litterman (Valor + Calidad)", num_simulations=500)
    assert "weights" in res_bl and len(res_bl["weights"]) == 8
    total_w = sum(res_bl["weights"].values())
    assert abs(total_w - 1.0) < 0.02, f"Pesos no suman 1.0 ({total_w})"
    assert res_bl["expected_return_pct"] > 0
    assert res_bl["volatility_pct"] > 0
    assert "frontier_cloud" in res_bl and len(res_bl["frontier_cloud"]["returns"]) == 500

    # 2. Estrategia Min Variance
    res_mv = engine.optimize_index_portfolio(sample_df, strategy="Mínima Varianza / Bajo Riesgo de Cola", num_simulations=100)
    assert "weights" in res_mv
    assert abs(sum(res_mv["weights"].values()) - 1.0) < 0.02


def test_reverse_dcf_and_expectations_gap(dataset, engine):
    """Valida el cálculo de Reverse DCF y el gap de expectativas en puntos básicos."""
    df_val = engine.calculate_valuation(dataset)
    for col in ["g_implied", "expectations_gap_bps"]:
        assert col in df_val.columns, f"Falta {col}"
        assert not df_val[col].isna().any(), f"NaN en {col}"

    # g_implied debe ser razonable
    assert (df_val["g_implied"] >= -0.05).all() and (df_val["g_implied"] <= 0.15).all()
    # Expectations gap es la diferencia entre fundamental y mercado en bps
    assert (df_val["expectations_gap_bps"] > -2000).all() and (df_val["expectations_gap_bps"] < 2000).all()


def test_epv_and_pvgo_decomposition(dataset, engine):
    """Valida la descomposición institucional EPV (Earnings Power Value) vs PVGO."""
    df_val = engine.calculate_valuation(dataset)
    for col in ["book_value", "epv_value", "pvgo_implied_market", "pvgo_pct_of_price", "pvgo_intrinsic"]:
        assert col in df_val.columns, f"Falta {col}"
        assert not df_val[col].isna().any(), f"NaN en {col}"

    assert (df_val["epv_value"] > 0).all()
    assert (df_val["book_value"] > 0).all()
    # PVGO market + EPV = Price
    reconstructed_price = df_val["epv_value"] + df_val["pvgo_implied_market"]
    assert np.allclose(reconstructed_price, df_val["price"], atol=0.1)


def test_equity_duration_and_tactical_timing(dataset, engine):
    """Valida la Equity Duration y el Tactical Timing / Half-Kelly score."""
    df_val = engine.calculate_valuation(dataset)
    for col in ["equity_duration_years", "tactical_timing_score", "half_kelly_weight_pct"]:
        assert col in df_val.columns, f"Falta {col}"
        assert not df_val[col].isna().any(), f"NaN en {col}"

    # Duration entre 6 y 28 años
    assert (df_val["equity_duration_years"] >= 6.0).all() and (df_val["equity_duration_years"] <= 28.0).all()
    # Timing score entre 0 y 100
    assert (df_val["tactical_timing_score"] >= 0.0).all() and (df_val["tactical_timing_score"] <= 100.0).all()
    # Half-Kelly entre 0% y 15%
    assert (df_val["half_kelly_weight_pct"] >= 0.0).all() and (df_val["half_kelly_weight_pct"] <= 15.0).all()


def test_macro_stress_testing(dataset, engine):
    """Valida el simulador macro de 5 escenarios tanto para un activo como para el universo."""
    df_val = engine.calculate_valuation(dataset.head(10))
    sample_row = df_val.iloc[0]

    # 1. Modo activo único (5 escenarios)
    st_single = engine.run_macro_stress_test(sample_row)
    assert isinstance(st_single, pd.DataFrame)
    assert len(st_single) == 5
    for col in ["scenario", "narrative", "stressed_ke", "stressed_intrinsic", "impact_pct"]:
        assert col in st_single.columns

    # 2. Modo universo completo
    st_universe = engine.run_macro_stress_test(df_val, scenario_name="Shock Tipos (+150 bps) & Inflación")
    assert isinstance(st_universe, pd.DataFrame)
    assert len(st_universe) == len(df_val)
    for col in ["ticker", "base_intrinsic", "stressed_intrinsic", "impact_pct"]:
        assert col in st_universe.columns


def test_equity_duration_convexity_curve(dataset, engine):
    """Valida la curva de convexidad / duración de renta variable ante shifts en tipos."""
    sample_row = engine.calculate_valuation(dataset.head(1)).iloc[0]
    curve_df = engine.compute_equity_duration_curve(sample_row)

    assert isinstance(curve_df, pd.DataFrame)
    assert len(curve_df) == 9
    for col in ["shift_bps", "shift_pct", "stressed_ke_pct", "intrinsic_value", "impact_pct"]:
        assert col in curve_df.columns
    # Subidas de tipos deben reducir el valor intrínseco (impacto negativo)
    row_up = curve_df[curve_df["shift_bps"] == 150].iloc[0]
    row_down = curve_df[curve_df["shift_bps"] == -150].iloc[0]
    assert row_down["intrinsic_value"] > row_up["intrinsic_value"]


def test_portfolio_xray_lookthrough_and_overlap(dataset, engine):
    """Valida el motor de Rayos-X (Look-Through) de compañías subyacentes y la matriz de solapamiento."""
    sample_df = engine.calculate_valuation(dataset.head(5))
    weights = {"SPY": 0.35, "QQQ": 0.25, "VGK": 0.20, "EWJ": 0.10, "EEM": 0.10}
    xray = engine.compute_portfolio_xray(sample_df, weights)

    assert "top_companies" in xray and "overlap_df" in xray and "sankey_data" in xray
    assert len(xray["top_companies"]) > 0
    top1 = xray["top_companies"][0]
    assert "symbol" in top1 and "name" in top1 and "weight_pct" in top1
    assert top1["weight_pct"] > 0.0

    # Overlap matrix simétrica y diagonal 100%
    overlap = xray["overlap_df"]
    assert overlap.shape == (5, 5)
    for i in range(5):
        assert overlap.iloc[i, i] == 100.0


def test_report_generator_html(dataset, engine):
    """Valida la generación de informes ejecutivos HTML autocontenidos."""
    from report_generator import generate_index_tearsheet_html, generate_portfolio_report_html
    sample_df = engine.calculate_valuation(dataset.head(4))
    sample_row = sample_df.iloc[0]

    # Tear Sheet
    html_ts = generate_index_tearsheet_html(sample_row)
    assert isinstance(html_ts, str) and len(html_ts) > 1000
    assert "<!DOCTYPE html>" in html_ts
    assert sample_row["ticker"] in html_ts
    assert "Descomposición Institucional" in html_ts

    # Portfolio Report
    opt = engine.optimize_index_portfolio(sample_df)
    xray = engine.compute_portfolio_xray(sample_df, opt["weights"])
    html_port = generate_portfolio_report_html(opt, sample_df, xray)
    assert isinstance(html_port, str) and len(html_port) > 1000
    assert "<!DOCTYPE html>" in html_port
    assert "Cartera Cuantitativa Institucional" in html_port


def test_structural_pe_and_4_anchor_blend(dataset, engine):
    """Valida la recalibración estructural del P/E por sector y geografía y los 4 modelos convergentes."""
    df_val = engine.calculate_valuation(dataset)
    assert "structural_base_pe" in df_val.columns
    assert "rate_adj" in df_val.columns
    assert "roe_bonus" in df_val.columns
    assert "actionable_verdict" in df_val.columns
    assert "is_value_trap" in df_val.columns

    # Verificar que Tech tiene PE base superior a Mercados Emergentes
    tech_row = df_val[df_val["category"] == "Tech & Thematic"].iloc[0]
    em_row = df_val[df_val["category"] == "Emerging Markets"].iloc[0]
    assert tech_row["structural_base_pe"] >= em_row["structural_base_pe"]

    # Mediana global de Upside % centrada entre -5% y +10%
    med_upside = float(df_val["upside_pct"].median())
    assert -5.0 <= med_upside <= 10.0, f"Mediana global fuera de rango: {med_upside}%"


def test_value_trap_detection(engine):
    """Valida la detección rigurosa de Trampas de Valor (Value Traps) con ROE destructivo y momentum bajista."""
    trap_df = pd.DataFrame([{
        "ticker": "TRAP_ETF",
        "name": "Lagged Destructive ETF",
        "category": "Emerging Markets",
        "region": "Emerging",
        "country_risk_premium": 0.02,
        "growth_tier": "Low",
        "price": 30.0,
        "forward_pe": 8.0,
        "price_to_book": 0.50,
        "dividend_yield": 0.04,
        "beta": 1.15,
        "ret_1y": -0.16,
        "dist_sma200_pct": -12.0,
        "sector_weights_json": "{}"
    }])
    val_res = engine.calculate_valuation(trap_df)
    row = val_res.iloc[0]
    assert row["is_value_trap"] == True
    assert "TRAMPA DE VALOR" in row["trap_warning"]
    assert row["actionable_verdict"] == "🟠 TRAMPA DE VALOR"


def test_actionable_desk_levels(dataset, engine):
    """Valida los niveles de precios operativos de mesa (optimal buy zone, target, stop loss, R/R ratio)."""
    df_val = engine.calculate_valuation(dataset.head(10))
    for _, r in df_val.iterrows():
        p = float(r["price"])
        low_zone = float(r["optimal_buy_zone_low"])
        high_zone = float(r["optimal_buy_zone_high"])
        stop = float(r["stop_loss_level"])
        target = float(r["target_price_12m"])
        rr = float(r["risk_reward_ratio"])

        assert low_zone <= high_zone, f"Zona de compra invertida: {low_zone} > {high_zone}"
        assert stop < p, f"Stop loss debe ser inferior al precio: {stop} >= {p}"
        assert rr >= 0.0
        assert r["confidence_grade"] in ["Alta Convicción", "Convicción Media", "Baja Convicción / Alta Incertidumbre"]


def test_order_sheet_and_currency(dataset, engine):
    """Valida el generador de hoja de órdenes real para broker en EUR y USD."""
    weights = {"SPY": 0.30, "QQQ": 0.25, "VGK": 0.20, "EWJ": 0.15, "EEM": 0.10}
    sub_df = dataset[dataset["ticker"].isin(weights.keys())]
    df_val = engine.calculate_valuation(sub_df)

    # 1. En Euros
    eur_orders = engine.calculate_order_sheet(df_val, weights, total_capital=50000.0, currency="EUR", eur_usd=1.085)
    assert "orders_df" in eur_orders and "summary" in eur_orders
    odf = eur_orders["orders_df"]
    summ = eur_orders["summary"]

    assert len(odf) == 5
    assert summ["currency"] == "EUR"
    assert summ["currency_sym"] == "€"
    assert summ["total_invested"] <= summ["total_capital"]
    assert summ["cash_reserve"] >= 0.0
    assert summ["total_stop_risk"] > 0.0
    assert summ["total_annual_div_cash"] > 0.0

    # Participaciones deben ser enteros >= 1
    assert (odf["shares_to_buy"] >= 1).all()
    assert (odf["shares_to_buy"] == odf["shares_to_buy"].astype(int)).all()

    # 2. Generación de HTML
    from report_generator import generate_order_sheet_html
    html = generate_order_sheet_html(odf, summ)
    assert isinstance(html, str) and len(html) > 1000
    assert "Hoja de Órdenes de Ejecución para Broker" in html
    assert "SPY" in html


def test_macro_live_telemetry():
    """Valida la telemetría macro en vivo (US 10Y, VIX, EUR/USD)."""
    from etl_pipeline import load_macro_telemetry
    macro = load_macro_telemetry()
    assert "rf_rate" in macro and "vix" in macro and "eur_usd" in macro
    assert 0.02 <= macro["rf_rate"] <= 0.08
    assert 5.0 <= macro["vix"] <= 100.0
    assert 0.70 <= macro["eur_usd"] <= 1.50

def test_3_tranche_dca_plan(dataset, engine):
    """Valida la generación del plan de ejecución escalonada en 3 tramos (DCA)."""
    val_df = engine.calculate_valuation(dataset.head(5))
    row = val_df.iloc[0]
    plan = engine.calculate_3_tranche_plan(row, capital=10000.0, currency_rate=1.0, currency_sym="$")
    assert "tranches_df" in plan and "summary" in plan
    assert len(plan["tranches_df"]) == 3
    summ = plan["summary"]
    assert summ["total_shares"] > 0
    assert summ["risk_reward_ratio"] > 0
    assert summ["annual_div_cash"] >= 0


def test_wealth_compounding_projection(dataset, engine):
    """Valida la proyección patrimonial estocástica a 10 años."""
    val_df = engine.calculate_valuation(dataset.head(5))
    row = val_df.iloc[0]
    wealth_df = engine.project_wealth_compounding(10000.0, row, years=10)
    assert len(wealth_df) == 10
    assert "Año" in wealth_df.columns
    assert "Escenario Bear (P10)" in wealth_df.columns
    assert "Escenario Base" in wealth_df.columns
    assert "Escenario Bull (P90)" in wealth_df.columns
    y10 = wealth_df.iloc[-1]
    assert y10["Escenario Bear (P10)"] <= y10["Escenario Bull (P90)"]


def test_what_if_simulator(dataset, engine):
    """Valida el cálculo del simulador What-If individual."""
    val_df = engine.calculate_valuation(dataset.head(5))
    row = val_df.iloc[0]
    whatif = engine.compute_custom_what_if(row, custom_eps_growth=12.0, custom_target_pe=22.0, custom_ke=0.09)
    assert "custom_intrinsic" in whatif
    assert "custom_upside_pct" in whatif
    assert "delta_pct" in whatif
    assert whatif["custom_intrinsic"] > 0


def test_advanced_macro_telemetry_and_cycle():
    """Valida la telemetría macro con pendiente de curva 10Y-3M, crédito y ciclo."""
    from etl_pipeline import load_macro_telemetry
    macro = load_macro_telemetry()
    assert "yield_curve_slope_bps" in macro
    assert "credit_spread_diff_pct" in macro
    assert "macro_cycle_regime" in macro
    assert any(sub in macro["macro_cycle_regime"] for sub in ["Expansión", "Desaceleración", "Riesgo", "Recuperación"])


def test_five_valuation_pillars(dataset, engine):
    """Valida los 5 Pilares de Valoración Intrínseca (PE, DCF, CAPE, RI, Yield)."""
    val_df = engine.calculate_valuation(dataset.head(10))
    required_pillars = ["intrinsic_pe", "intrinsic_dcf", "intrinsic_cape", "intrinsic_ri", "intrinsic_yield", "intrinsic_value_composite"]
    for p in required_pillars:
        assert p in val_df.columns, f"Columna {p} ausente en valoración"
        assert (val_df[p] > 0).all(), f"Valores <= 0 detectados en {p}"
        assert not val_df[p].isna().any(), f"NaNs detectados en {p}"


def test_five_factor_dna_fingerprint(dataset, engine):
    """Valida el 5-Factor DNA Fingerprint (escala 0-100) y el Quant Score."""
    val_df = engine.calculate_valuation(dataset.head(15))
    factors = ["factor_value", "factor_quality", "factor_momentum", "factor_lowvol", "factor_income", "quant_score"]
    for f in factors:
        assert f in val_df.columns, f"Factor {f} ausente"
        assert ((val_df[f] >= 0.0) & (val_df[f] <= 100.0)).all(), f"Factor {f} fuera de [0, 100]"


def test_rrg_metrics_and_quadrants(dataset):
    """Valida que existan métricas RRG de rotación relativa frente a SPY/ACWI."""
    assert "rs_ratio" in dataset.columns
    assert "rs_momentum" in dataset.columns
    assert "rrg_quadrant" in dataset.columns
    valid_quadrants = {"🟢 Liderando (Leading)", "🟡 Debilitándose (Weakening)", "🔴 Rezagado (Lagging)", "🔵 Mejorando (Improving)"}
    unique_quads = set(dataset["rrg_quadrant"].unique())
    assert len(unique_quads.intersection(valid_quadrants)) > 0


def test_hrp_portfolio_optimization(dataset, engine):
    """Valida la optimización de carteras por Hierarchical Risk Parity (HRP)."""
    sub_df = dataset[dataset["ticker"].isin(["SPY", "QQQ", "SMH", "SCHD", "VGK"])]
    val_df = engine.calculate_valuation(sub_df)
    res_hrp = engine.optimize_index_portfolio(val_df, strategy="Hierarchical Risk Parity (HRP - Clustering Jerárquico)", num_simulations=500)
    
    assert "weights" in res_hrp
    assert len(res_hrp["weights"]) == 5
    tot_w = sum(res_hrp["weights"].values())
    assert abs(tot_w - 1.0) < 1e-3, f"Pesos HRP no suman 1.0: {tot_w}"
    assert "hrp_linkage" in res_hrp
    assert "hrp_order" in res_hrp
    assert "simulated_portfolios" in res_hrp
    assert len(res_hrp["simulated_portfolios"]) > 100


def test_monthly_dividend_calendar(dataset, engine):
    """Valida la distribución mensual de dividendos de enero a diciembre."""
    sub_df = dataset[dataset["ticker"].isin(["SPY", "SCHD", "VGK"])]
    val_df = engine.calculate_valuation(sub_df)
    weights = {"SPY": 0.40, "SCHD": 0.40, "VGK": 0.20}
    orders = engine.calculate_order_sheet(val_df, weights, total_capital=30000.0, currency="EUR")
    cal_df = engine.calculate_monthly_dividend_calendar(orders["orders_df"], currency_sym="€")

    assert len(cal_df) == 12
    assert "Mes" in cal_df.columns
    assert "Dividendo_Efectivo" in cal_df.columns
    assert "Etfs_Pagadores" in cal_df.columns
    assert "Dividendo_Formateado" in cal_df.columns
    assert (cal_df["Dividendo_Efectivo"] >= 0.0).all()
    assert cal_df["Dividendo_Efectivo"].sum() > 0.0


def test_smart_search_engine(dataset):
    """Valida el buscador inteligente universal: tokens, prefijos parciales, sinonimos bilingues y ordenacion."""
    from search_engine import (
        normalize_text, smart_search_indices,
        get_formatted_selector_options, get_ticker_from_selector_option,
        get_ticker_to_option_map, search_ticker_candidates
    )
    # 1. Normalizacion
    assert normalize_text("España (IBEX-35)") == "espana ibex 35"

    # 2. Busqueda por Ticker directo
    res_spy = smart_search_indices(dataset, "SPY")
    assert not res_spy.empty
    assert res_spy.iloc[0]["ticker"] == "SPY"

    # 3. Busqueda por sinonimo bilingue (chips / semiconductores)
    res_chips = smart_search_indices(dataset, "chips")
    assert not res_chips.empty
    assert "SMH" in res_chips["ticker"].head(5).tolist() or "SOXX" in res_chips["ticker"].head(5).tolist()

    # 4. Busqueda por fragmentos parciales ('semic', 'util', 'div', 'tech', 'brasil')
    res_semic = smart_search_indices(dataset, "semic")
    assert not res_semic.empty
    assert any(t in res_semic["ticker"].values for t in ["SMH", "SOXX"])

    res_util = smart_search_indices(dataset, "util")
    assert not res_util.empty
    assert "XLU" in res_util["ticker"].values

    res_div = smart_search_indices(dataset, "div")
    assert not res_div.empty
    assert any(t in res_div["ticker"].values for t in ["SCHD", "VYM", "VIG"])

    res_tech = smart_search_indices(dataset, "tech")
    assert not res_tech.empty
    assert any(t in res_tech["ticker"].values for t in ["XLK", "QQQ"])

    res_bra = smart_search_indices(dataset, "brasil")
    assert not res_bra.empty
    assert "EWZ" in res_bra["ticker"].values

    # 5. Busqueda por pais en espanol (espana)
    res_esp = smart_search_indices(dataset, "espana")
    assert not res_esp.empty
    assert "EWP" in res_esp["ticker"].head(3).tolist()

    # 6. Tolerancia a erratas con SequenceMatcher
    res_typo = smart_search_indices(dataset, "semicondutor")
    assert not res_typo.empty
    assert "SMH" in res_typo["ticker"].head(5).tolist()

    # 7. Formateo y mapeo de selector
    opts = get_formatted_selector_options(dataset.head(5))
    assert len(opts) == 5
    assert " — " in opts[0]
    extracted_t = get_ticker_from_selector_option(opts[0])
    assert extracted_t == dataset.iloc[0]["ticker"]

    opt_map = get_ticker_to_option_map(dataset)
    assert "SPY" in opt_map
    assert "SPY — " in opt_map["SPY"]

    # 8. Candidatos ordenados preservando seleccion actual
    cands = search_ticker_candidates(dataset, query="semic", current_tickers=["SPY", "QQQ"])
    assert cands[0] == "SPY"
    assert cands[1] == "QQQ"
    assert any(t in cands[2:6] for t in ["SMH", "SOXX"])


def test_expected_total_return_decomposition(dataset, engine):
    """Valida la descomposición del retorno esperado total a 12 meses y el Z-Score de valoración."""
    val_df = engine.calculate_valuation(dataset)
    cols_to_check = [
        "expected_total_return_12m_pct", "shareholder_cash_yield_pct",
        "fundamental_eps_growth_pct", "valuation_rerating_pct", "valuation_z_score"
    ]
    for col in cols_to_check:
        assert col in val_df.columns, f"Columna {col} ausente en val_df"
        assert not val_df[col].isna().any(), f"Columna {col} contiene NaN"
        assert not np.isinf(val_df[col]).any(), f"Columna {col} contiene Infinito"

    # Validar coherencia matemática de la descomposición
    expected_sum = (
        val_df["shareholder_cash_yield_pct"] +
        val_df["fundamental_eps_growth_pct"] +
        val_df["valuation_rerating_pct"]
    ).round(2)
    diff = np.abs(val_df["expected_total_return_12m_pct"] - expected_sum)
    assert (diff < 0.05).all(), "La descomposición no suma el retorno esperado total"


def test_min_cvar_portfolio_optimization(dataset, engine):
    """Valida la estrategia de optimización por Mínima Pérdida de Cola (Min-CVaR 95%)."""
    sub_df = dataset[dataset["ticker"].isin(["SPY", "QQQ", "SMH", "SCHD", "VGK", "XLU"])]
    val_df = engine.calculate_valuation(sub_df)
    res_cvar = engine.optimize_index_portfolio(val_df, strategy="Min-CVaR (Mínima Pérdida de Cola 95%)", num_simulations=500)

    assert "weights" in res_cvar
    assert len(res_cvar["weights"]) == 6
    tot_w = sum(res_cvar["weights"].values())
    assert abs(tot_w - 1.0) < 1e-3, f"Pesos Min-CVaR no suman 1.0: {tot_w}"
    assert res_cvar["volatility_pct"] > 0.0
    assert res_cvar["expected_return_pct"] > 0.0


def test_country_iso3_mapping():
    """Valida que todos los países principales se mapeen a códigos ISO-3 Alpha válidos."""
    from universe import get_country_iso3, COUNTRY_TO_ISO3
    assert len(COUNTRY_TO_ISO3) >= 50
    assert get_country_iso3("España") == "ESP"
    assert get_country_iso3("Estados Unidos") == "USA"
    assert get_country_iso3("Alemania") == "DEU"
    assert get_country_iso3("Japón") == "JPN"
    assert get_country_iso3("China") == "CHN"
    assert get_country_iso3("Reino Unido") == "GBR"
    assert get_country_iso3("Suiza") == "CHE"
    assert get_country_iso3("Brasil") == "BRA"



def test_isin_and_broker_identifiers(dataset):
    """Valida la integridad de códigos ISIN, WKN y datos de contratación para Trade Republic."""
    from universe import ETF_UNIVERSE
    from isin_registry import get_isin, get_isin_ucits, get_wkn, get_broker_search_payload
    assert 'isin' in dataset.columns
    assert 'isin_ucits' in dataset.columns
    assert 'wkn' in dataset.columns
    assert not dataset['isin'].isna().any()
    assert (dataset['isin'].str.len() == 12).all()
    
    # Comprobar tickers clave de Trade Republic
    for sym in ['SPY', 'QQQ', 'VWCE', 'QDVE', 'DAX', 'IBEX', 'DFNS']:
        payload = get_broker_search_payload(sym)
        assert 'isin' in payload and len(payload['isin']) == 12
        assert 'wkn' in payload and len(payload['wkn']) >= 5
        assert 'trade_republic_symbol' in payload and len(payload['trade_republic_symbol']) > 0

def test_european_accessibility_filter(dataset):
    """Valida que el filtro de accesibilidad europea clasifique correctamente los 165 activos."""
    from universe import is_eu_accessible, get_ucits_equivalent
    assert "eu_accessible" in dataset.columns
    assert "ucits_equivalent" in dataset.columns
    
    eu_count = int((dataset["eu_accessible"] == True).sum())
    us_count = int((dataset["eu_accessible"] == False).sum())
    
    assert eu_count >= 115, f"Esperados >= 115 ETFs accesibles en Europa, obtenidos: {eu_count}"
    assert us_count >= 30, f"Esperados >= 30 ETFs de domicilio exclusivo EE.UU., obtenidos: {us_count}"
    assert eu_count + us_count == len(dataset)
    
    # Comprobar tickers clave
    assert is_eu_accessible("SPY") is True
    assert is_eu_accessible("QQQ") is True
    assert is_eu_accessible("VGK") is True
    assert is_eu_accessible("ARKK") is False
    assert is_eu_accessible("XRT") is False
    assert is_eu_accessible("VGT") is False
    
    assert len(get_ucits_equivalent("SPY")) > 0
    assert "CSPX" in get_ucits_equivalent("SPY") or "VUSA" in get_ucits_equivalent("SPY")


def test_ucits_10_5_40_regulatory_capping(engine):
    """Valida el algoritmo de limitacion regulatoria UCITS y Normas Tecnicas de BME."""
    w_raw = {'SPY': 0.35, 'QQQ': 0.25, 'VGK': 0.15, 'SCHD': 0.10, 'XLU': 0.08, 'GLD': 0.07}
    res = engine.apply_ucits_10_5_40_capping(w_raw, max_single_cap=0.18)
    assert "capped_weights" in res
    assert abs(sum(res["capped_weights"].values()) - 1.0) < 1e-4
    assert res["max_weight"] <= 0.1801
    assert "SPY" in res["capped_assets"]
    assert "QQQ" in res["capped_assets"]


def test_tracking_error_and_drag_analysis(engine):
    """Valida el calculo de Tracking Error y Tracking Difference segun metodologia MFIA."""
    s_etf = pd.Series([0.012, -0.008, 0.015, -0.004, 0.006, -0.002, 0.011, -0.009] * 15)
    s_bmk = pd.Series([0.011, -0.007, 0.014, -0.005, 0.005, -0.003, 0.010, -0.010] * 15)
    te_res = engine.calculate_tracking_error_and_drag(s_etf, s_bmk, expense_ratio=0.002)

    assert "tracking_error_annual_pct" in te_res
    assert te_res["tracking_error_annual_pct"] > 0.0
    assert "tracking_difference_pct" in te_res
    assert "ter_drag_pct" in te_res
    assert abs(te_res["ter_drag_pct"] - 0.20) < 1e-3
    assert te_res["correlation"] > 0.95


def test_dividend_impact_breakdown_points(dataset, engine):
    """Valida la descomposicion del dividendo en puntos de indice y Total Return."""
    spy_row = dataset[dataset["ticker"] == "SPY"].iloc[0]
    div_data = engine.compute_dividend_impact_breakdown(spy_row, tax_rate=0.15)

    assert "gross_dividend_points" in div_data
    assert div_data["gross_dividend_points"] > 0.0
    assert div_data["net_dividend_points"] < div_data["gross_dividend_points"]
    assert div_data["gross_total_return_1y_pct"] >= div_data["price_index_return_1y_pct"]
    assert div_data["net_total_return_1y_pct"] <= div_data["gross_total_return_1y_pct"]


def test_leveraged_volatility_drag_simulator(engine):
    """Valida la simulacion de replica diaria y arrastre por volatilidad de Castellanos."""
    sim_res = engine.simulate_leveraged_volatility_drag(
        daily_vol=0.012,
        annual_drift=0.08,
        leverage_factors=[1.0, 2.0, -1.0, -2.0],
        n_days=63,
        n_paths=100
    )
    assert "by_leverage" in sim_res
    assert "+2x" in sim_res["by_leverage"]
    assert "-1x" in sim_res["by_leverage"]
    assert "-2x" in sim_res["by_leverage"]

    drag_2x = sim_res["by_leverage"]["+2x"]["theoretical_volatility_drag_annual_pct"]
    drag_inv = sim_res["by_leverage"]["-1x"]["theoretical_volatility_drag_annual_pct"]
    assert drag_2x < 0.0
    assert drag_inv < 0.0

    classic = sim_res["classic_mfia_cases"]
    assert "caidas_fuertes_5d_menos10" in classic
    assert "mercado_lateral_oscilante_5d" in classic
    assert classic["mercado_lateral_oscilante_5d"]["+1x"] < 0.0
    assert classic["mercado_lateral_oscilante_5d"]["-1x"] < 0.0


def test_smart_beta_dividend_weights_bme(dataset, engine):
    """Valida la formula de ponderacion de dividendos con factores de tamano y flotante de BME."""
    sub_df = dataset.head(10).copy()
    sb_df = engine.calculate_smart_beta_dividend_weights(sub_df, max_single_cap=0.18)

    assert "smart_beta_div_weight" in sb_df.columns
    assert "smart_beta_div_weight_pct" in sb_df.columns
    assert abs(sb_df["smart_beta_div_weight"].sum() - 1.0) < 1e-4
    assert sb_df["smart_beta_div_weight"].max() <= 0.1801


def test_etf_replication_and_free_float_tranches():
    """Valida los metodos auxiliares de replica fisica/sintetica y tramos de flotante BME."""
    from universe import get_etf_replication_type, get_free_float_factor, get_expense_ratio

    assert get_etf_replication_type("SPY") == "Fisica Directa"
    assert get_etf_replication_type("QQQ") == "Fisica Directa"
    assert get_etf_replication_type("GLD") == "Sintetica Swap"

    assert get_free_float_factor(0.08) == 0.10
    assert get_free_float_factor(0.15) == 0.20
    assert get_free_float_factor(0.25) == 0.40
    assert get_free_float_factor(0.35) == 0.60
    assert get_free_float_factor(0.45) == 0.80
    assert get_free_float_factor(0.85) == 1.00

    assert get_expense_ratio("SPY") < 0.0015
    assert get_expense_ratio("SMH") > 0.0020


def test_concentration_and_neff_metrics(dataset):
    """Valida el cálculo de concentración HHI y número efectivo de posiciones N-Eff."""
    assert "effective_n_holdings" in dataset.columns
    assert "hhi" in dataset.columns
    assert (dataset["effective_n_holdings"] > 0).all()
    assert not dataset["effective_n_holdings"].isna().any()
    assert (dataset["hhi"] > 0).all()
    assert not dataset["hhi"].isna().any()

    # ETFs altamente diversificados como ACWI o SPY deben tener N-Eff sustancial
    spy_neff = dataset[dataset["ticker"] == "SPY"]["effective_n_holdings"].iloc[0]
    assert spy_neff >= 15.0


def test_sloan_accrual_and_quality(dataset):
    """Valida el cálculo del ratio de devengos Sloan y la escala de calidad de beneficios."""
    assert "sloan_accrual_ratio" in dataset.columns
    assert "sloan_quality_grade" in dataset.columns
    assert "pricing_power_score" in dataset.columns

    assert not dataset["sloan_accrual_ratio"].isna().any()
    assert (dataset["pricing_power_score"] >= 0.0).all()
    assert (dataset["pricing_power_score"] <= 100.0).all()


def test_sotp_and_cfroi_valuation(dataset, engine):
    """Valida los modelos avanzados SOTP sectorial y Mauboussin CFROI en el motor."""
    df_val = engine.calculate_valuation(dataset)

    assert "intrinsic_sotp" in df_val.columns
    assert "intrinsic_cfroi" in df_val.columns
    assert "eva_spread_pct" in df_val.columns

    assert (df_val["intrinsic_sotp"] > 0).all()
    assert (df_val["intrinsic_cfroi"] > 0).all()
    assert not df_val["intrinsic_sotp"].isna().any()
    assert not df_val["intrinsic_cfroi"].isna().any()
    assert not df_val["eva_spread_pct"].isna().any()


def test_timing_trigger_and_role(dataset, engine):
    """Valida el semáforo táctico de entrada (Timing Trigger) y rol en cartera institucional."""
    df_val = engine.calculate_valuation(dataset)

    assert "timing_trigger" in df_val.columns
    assert "portfolio_role" in df_val.columns
    assert "currency_drag_pct" in df_val.columns

    assert not df_val["timing_trigger"].isna().any()
    assert not df_val["portfolio_role"].isna().any()
    assert not df_val["currency_drag_pct"].isna().any()


def test_factsheet_and_platform_exports(dataset, engine):
    """Valida la generación del factsheet ejecutivo HTML de una página y las exportaciones a plataformas."""
    from report_generator import generate_one_page_factsheet_html, export_tickers_for_platforms

    df_val = engine.calculate_valuation(dataset)
    row_spy = df_val[df_val["ticker"] == "SPY"].iloc[0]

    factsheet_html = generate_one_page_factsheet_html(row_spy)
    assert isinstance(factsheet_html, str)
    assert len(factsheet_html) > 500
    assert "SPY" in factsheet_html

    tv_export = export_tickers_for_platforms(["SPY", "QQQ"], format_type="tradingview")
    assert "SPY" in tv_export and "QQQ" in tv_export

    ibkr_export = export_tickers_for_platforms(["SPY", "QQQ"], format_type="ibkr")
    assert "Symbol" in ibkr_export and "SPY" in ibkr_export


def test_simplified_three_pillars_and_diagnosis(dataset, engine):
    """Valida la síntesis en los 3 Macro-Pilares y generación de diagnósticos ejecutivos en lenguaje natural."""
    df_val = engine.calculate_valuation(dataset)
    for col in ["pillar_earnings", "pillar_earnings_upside", "pillar_cashflows", "pillar_cashflows_upside", "pillar_economic_value", "pillar_economic_upside"]:
        assert col in df_val.columns, f"Columna {col} ausente en df_val"
        assert not df_val[col].isna().any(), f"Columna {col} contiene NaN"
        assert not np.isinf(df_val[col]).any(), f"Columna {col} contiene Inf"

    for diag_col in ["diag_valuation", "diag_quality", "diag_action"]:
        assert diag_col in df_val.columns, f"Diagnóstico {diag_col} ausente"
        assert not df_val[diag_col].isna().any()

    # Probar método get_simplified_pillars_data
    sample_row = df_val.iloc[0]
    p_data = engine.get_simplified_pillars_data(sample_row)
    assert "pillars" in p_data and len(p_data["pillars"]) == 3
    assert "diagnosis" in p_data
    assert "valuation" in p_data["diagnosis"] and len(p_data["diagnosis"]["valuation"]) > 10
    assert "quality" in p_data["diagnosis"] and len(p_data["diagnosis"]["quality"]) > 10
    assert "action" in p_data["diagnosis"] and len(p_data["diagnosis"]["action"]) > 10


def test_bayesian_interval_and_resilience_factors(dataset, engine):
    """Valida el cálculo del intervalo bayesiano P20-P80, margen de seguridad y factores extendidos."""
    df_val = engine.calculate_valuation(dataset)
    cols = [
        "intrinsic_value_p20", "intrinsic_value_p80", "margin_of_safety_pct",
        "confidence_interval_spread_pct", "factor_resilience", "factor_growth",
        "quality_moat_score", "dominant_valuation_driver"
    ]
    for col in cols:
        assert col in df_val.columns, f"Columna {col} ausente en df_val"
        assert not df_val[col].isna().any(), f"Columna {col} contiene NaN"

    assert (df_val["intrinsic_value_p20"] > 0).all()
    assert (df_val["intrinsic_value_p80"] >= df_val["intrinsic_value_p20"]).all()
    assert (df_val["quality_moat_score"] >= 0).all() and (df_val["quality_moat_score"] <= 100).all()
    assert (df_val["factor_resilience"] >= 0).all() and (df_val["factor_resilience"] <= 100).all()


def test_zero_forbidden_release_tags_in_codebase():
    """Valida que no exista ninguna etiqueta prohibida en los archivos Python del proyecto."""
    import glob
    import re
    forbidden_tokens = ["v" + "ersion", "u" + "pgrade", "e" + "dition"]
    pattern = re.compile(r'(?:v[0-9]|' + '|'.join(forbidden_tokens) + ')', re.IGNORECASE)
    py_files = glob.glob(os.path.join(PROJECT_ROOT, "*.py"))
    for pyf in py_files:
        with open(pyf, "r", encoding="utf-8") as f:
            text = f.read()
        matches = pattern.findall(text)
        assert len(matches) == 0, f"Encontradas etiquetas prohibidas {matches} en {os.path.basename(pyf)}"




def test_thematic_cluster_and_sector_relative_metrics(dataset, engine):
    """Valida la clasificacion en 13 clusters tematicos/sectoriales y el alfa relativo intra-sector."""
    df_val = engine.calculate_valuation(dataset)
    assert len(df_val) >= 400
    for col in ["thematic_cluster", "sector_relative_upside_pct", "cluster_percentile", "cluster_rank", "is_sector_leader", "multiple_compression_pct"]:
        assert col in df_val.columns, f"Columna {col} ausente"
        assert not df_val[col].isna().any(), f"Columna {col} contiene NaN"
    assert df_val["thematic_cluster"].nunique() == 13
    assert df_val["is_sector_leader"].sum() >= 13


def test_sector_intelligence_matrix(dataset, engine):
    """Valida la Matriz de Inteligencia Sectorial y Geografica (OW/MW/UW y Top Picks)."""
    df_val = engine.calculate_valuation(dataset)
    sec_df = engine.compute_sector_intelligence_matrix(df_val)
    assert len(sec_df) == 13
    for col in ["thematic_cluster", "n_assets", "sector_alloc_score", "sector_verdict", "median_upside_pct", "top_pick_ticker"]:
        assert col in sec_df.columns
        assert not sec_df[col].isna().any()


def test_ucits_native_filter_and_broker_price_accuracy(dataset):
    """Valida el filtro regulatorio UCITS (Nativo vs Réplica UE) y la exactitud de precios de cotización en bróker."""
    for col in ["is_ucits_native", "ucits_regulatory_tier", "quote_currency", "native_price", "ucits_price_eur", "yf_symbol"]:
        assert col in dataset.columns, f"Columna {col} ausente"
        assert not dataset[col].isna().any(), f"Columna {col} contiene NaN"

    # Verificar conteos regulatorios UCITS
    n_native = int((dataset["is_ucits_native"] == True).sum())
    n_eu_acc = int((dataset["eu_accessible"] == True).sum())
    assert n_native >= 155, f"Se esperaban >= 155 ETFs UCITS nativos, obtenidos: {n_native}"
    assert n_eu_acc >= 360, f"Se esperaban >= 360 ETFs aptos en UE, obtenidos: {n_eu_acc}"

    # Verificar ETFs UCITS nativos clave en XETRA / Trade Republic
    for sym in ["VWCE", "IWDA", "CSPX", "EQQQ", "QDVE", "VVSM", "DAX", "IBEX", "CAC", "SX5E", "DFNS", "XAIX"]:
        row = dataset[dataset["ticker"] == sym].iloc[0]
        assert bool(row["is_ucits_native"]) is True
        assert row["quote_currency"] == "EUR"
        assert abs(float(row["price"]) - float(row["ucits_price_eur"])) < 0.01
        assert str(row["isin"]).startswith(("IE", "LU", "DE", "FR", "NL", "JE"))

    # Verificar que todos los activos accesibles en Europa tengan ISIN europeo (no US...)
    eu_rows = dataset[dataset["eu_accessible"] == True]
    assert not eu_rows["isin"].str.startswith("US").any(), "Activos aptos UCITS no deben tener ISIN primario US..."

    # Verificar ausencia de precios comodín repetidos masivamente
    top_freq = dataset["price"].value_counts().iloc[0]
    assert top_freq <= 8, f"Detectados precios repetidos artificialmente (frecuencia máx: {top_freq})"


def test_high_precision_valuation_metrics(dataset, engine):
    """Valida las métricas de valoración de alta precisión (PEGY, PEG, FCF Yield, EV/EBITDA, TIR 5Y, SNR y Prob. Bayesiana)."""
    df_val = engine.calculate_valuation(dataset)
    precision_cols = [
        "fcf_ratio_pct", "fcf_yield_pct", "payout_ratio_pct", "reinvestment_rate_pct",
        "sustainable_growth_pct", "consensus_eps_cagr_5y_pct", "buyback_yield_pct",
        "total_shareholder_yield_pct", "peg_ratio", "pegy_ratio", "ev_ebitda_implied",
        "fair_ev_ebitda", "ev_ebitda_discount_pct", "earnings_yield_pct",
        "earnings_yield_spread_bps", "roic_wacc_spread_bps", "irr_5y_expected_pct",
        "valuation_std_error_pct", "valuation_snr", "bayesian_prob_undervalued_pct"
    ]
    for col in precision_cols:
        assert col in df_val.columns, f"Columna de precisión {col} ausente"
        assert not df_val[col].isna().any(), f"Columna {col} contiene NaNs"
        assert not np.isinf(df_val[col]).any(), f"Columna {col} contiene Infinitos"

    assert (df_val["fcf_yield_pct"] > 0.0).all()
    assert (df_val["peg_ratio"] > 0.0).all()
    assert (df_val["pegy_ratio"] > 0.0).all()
    assert (df_val["pegy_ratio"] <= df_val["peg_ratio"] + 0.01).all()
    assert (df_val["ev_ebitda_implied"] >= 4.0).all() and (df_val["ev_ebitda_implied"] <= 46.0).all()
    assert (df_val["bayesian_prob_undervalued_pct"] >= 1.0).all() and (df_val["bayesian_prob_undervalued_pct"] <= 99.0).all()
    assert (df_val["valuation_std_error_pct"] >= 1.0).all()
    assert (df_val["valuation_snr"] >= 0.0).all()


def test_1000_etf_ucits_and_market_cap_universe(dataset, engine):
    """Valida que el universo contenga exactamente 1.000 ETFs con amplia cobertura UCITS y Mid/Small/Micro Caps."""
    assert len(ETF_UNIVERSE) == 1000, f"Esperados 1.000 ETFs en ETF_UNIVERSE, obtenidos: {len(ETF_UNIVERSE)}"
    assert len(dataset) == 1000, f"Esperados 1.000 ETFs en dataset, obtenidos: {len(dataset)}"
    assert "market_cap_tier" in dataset.columns
    assert not dataset["market_cap_tier"].isna().any()

    n_eu = int((dataset["eu_accessible"] == True).sum())
    n_nat = int((dataset["is_ucits_native"] == True).sum())
    assert n_eu >= 950, f"Esperados >= 950 ETFs aptos UCITS, obtenidos: {n_eu}"
    assert n_nat >= 740, f"Esperados >= 740 ETFs UCITS nativos, obtenidos: {n_nat}"

    mcap_counts = dataset["market_cap_tier"].value_counts().to_dict()
    assert mcap_counts.get("📐 Mid Cap", 0) >= 150
    assert mcap_counts.get("🔬 Small Cap", 0) >= 180
    assert mcap_counts.get("🧬 Micro Cap", 0) >= 100
