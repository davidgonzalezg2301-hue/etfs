# -*- coding: utf-8 -*-
"""
VALUATION ENGINE: Motor Cuantitativo Multi-Modelo Institucional
Modelos:
1. Modelo Justificado P/E Fundamental por Composición Sectorial
2. DCF / FCFE 2-Etapas Consistente (Modelo H Damodaran)
3. Total Shareholder Yield (Dividendos + Recompras Netas)
4. Residual Income / Justified P/B-ROE (Edwards-Bell-Ohlson)
Incluye: Coste de Capital con CRP, Quant Conviction Score (0-100),
Reverse DCF, Simulación Estocástica de Monte Carlo (5.000 iteraciones),
Plan de Compra en 3 Tramos (DCA), Proyección Patrimonial a 10 Años y Simulador What-If.
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t, skew, kurtosis
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, leaves_list


def get_hrp_weights(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Calcula la asignación de pesos según Hierarchical Risk Parity (HRP) de Marcos López de Prado:
    1. Agrupamiento jerárquico (Tree Clustering) sobre la matriz de distancias correlacionales.
    2. Cuasi-diagonalización (Quasi-Diagonalization) de la matriz de covarianza.
    3. Bisección recursiva (Recursive Bisection) distribuyendo el riesgo inversamente a la varianza de cada cluster.
    """
    n_assets = cov.shape[0]
    if n_assets == 1:
        return np.array([1.0]), np.empty((0, 4)), [0]

    std_diag = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std_diag, std_diag)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)

    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    cond_dist = dist[np.triu_indices(n_assets, k=1)]
    Z = linkage(cond_dist, method="single")
    sort_ix = list(leaves_list(Z))

    weights = pd.Series(1.0, index=sort_ix)
    cluster_items = [sort_ix]

    while len(cluster_items) > 0:
        cluster_items = [
            i[j:k] for i in cluster_items
            for j, k in ((0, len(i) // 2), (len(i) // 2, len(i)))
            if len(i) > 1
        ]
        for i in range(0, len(cluster_items), 2):
            c_left = cluster_items[i]
            c_right = cluster_items[i + 1]

            cov_left = cov[np.ix_(c_left, c_left)]
            w_left = 1.0 / np.maximum(np.diag(cov_left), 1e-6)
            w_left /= np.sum(w_left)
            var_left = float(np.dot(w_left.T, np.dot(cov_left, w_left)))

            cov_right = cov[np.ix_(c_right, c_right)]
            w_right = 1.0 / np.maximum(np.diag(cov_right), 1e-6)
            w_right /= np.sum(w_right)
            var_right = float(np.dot(w_right.T, np.dot(cov_right, w_right)))

            alpha = 1.0 - var_left / max(var_left + var_right, 1e-6)
            weights[c_left] *= alpha
            weights[c_right] *= (1.0 - alpha)

    w_res = np.zeros(n_assets)
    for orig_idx, w_val in weights.items():
        w_res[orig_idx] = w_val
    w_res = w_res / np.sum(w_res)
    return w_res, Z, sort_ix


SECTOR_SOTP_PE = {
    "Technology": 24.0, "Information Technology": 24.0,
    "technology": 24.0, "information_technology": 24.0,
    "Financials": 13.5, "Financial Services": 13.5,
    "financials": 13.5, "financial_services": 13.5,
    "Healthcare": 18.5, "Health Care": 18.5,
    "healthcare": 18.5, "health_care": 18.5,
    "Consumer Discretionary": 20.0, "Consumer Cyclical": 20.0,
    "consumer_discretionary": 20.0, "consumer_cyclical": 20.0,
    "Communication Services": 17.5, "Communication": 17.5,
    "communication_services": 17.5, "communication": 17.5,
    "Industrials": 17.5, "industrials": 17.5,
    "Consumer Staples": 19.0, "Consumer Defensive": 19.0,
    "consumer_staples": 19.0, "consumer_defensive": 19.0,
    "Energy": 11.5, "energy": 11.5,
    "Utilities": 16.5, "utilities": 16.5,
    "Real Estate": 18.0, "realestate": 18.0, "real_estate": 18.0,
    "Basic Materials": 14.0, "Materials": 14.0,
    "basic_materials": 14.0, "materials": 14.0
}


class IndexValuationEngine:
    """
    Motor cuantitativo institucional para valoración intrínseca multi-modelo,
    simulación estocástica, scoring de convicción y optimización de carteras de ~150 índices y ETFs globales.
    """

    def __init__(
        self,
        rf_rate: float = 0.040,
        target_erp: float = 0.045,
        base_terminal_growth: float = 0.025,
        crp_multiplier: float = 1.00
    ):
        """
        :param rf_rate: Tasa libre de riesgo base (default: 4.0% = 0.040).
        :param target_erp: Equity Risk Premium objetivo (default: 4.5% = 0.045).
        :param base_terminal_growth: Crecimiento terminal g base (default: 2.5% = 0.025).
        :param crp_multiplier: Multiplicador de prima de riesgo país (default: 1.0x).
        """
        self.rf_rate = float(rf_rate)
        self.target_erp = float(target_erp)
        self.base_terminal_growth = float(base_terminal_growth)
        self.crp_multiplier = float(crp_multiplier)

    def calculate_valuation(
        self,
        df: pd.DataFrame,
        factor_weights: dict = None,
        fx_hedged_eur: bool = False
    ) -> pd.DataFrame:
        """
        Ejecuta la valoración de 4 Pilares Intrínsecos vectorizada y consistente sobre el universo completo:
        1. Modelo 1 - Intrinsic_PE (Múltiplo Fundamental Justo)
        2. Modelo 2 - Intrinsic_DCF (Modelo H de Damodaran 2-Etapas FCFE)
        3. Modelo 3 - Intrinsic_RI (Residual Income Edwards-Bell-Ohlson P/B-ROE)
        4. Modelo 4 - Intrinsic_Yield (Total Shareholder Yield / Dividend + Buyback Model)
        Calibrado para equilibrio de mercado global (Upside medio centrado y distribución equilibrada).
        """
        n = len(df)
        price = np.maximum(df["price"].to_numpy(dtype=float, copy=False), 0.01)
        fwd_pe = np.clip(df["forward_pe"].to_numpy(dtype=float, copy=False), 2.0, 150.0)
        pb = np.clip(df["price_to_book"].to_numpy(dtype=float, copy=False), 0.3, 30.0)
        beta = np.clip(df["beta"].to_numpy(dtype=float, copy=False), 0.1, 3.5)
        crp = np.maximum(df["country_risk_premium"].to_numpy(dtype=float, copy=False), 0.0)
        dividend_yield = np.clip(df["dividend_yield"].to_numpy(dtype=float, copy=False), 0.0, 0.20)
        growth_tier = df["growth_tier"].values
        category = df["category"].values

        # 1. Coste de Capital Ajustado (ke) e Implied EPS & ROE
        ke = np.clip(self.rf_rate + (beta * self.target_erp) + (crp * self.crp_multiplier), 0.055, 0.145)
        if fx_hedged_eur:
            cur_exp = df["currency_exposure"].values if "currency_exposure" in df.columns else np.array(["USD"] * n)
            fx_carry_cost = np.where(cur_exp == "EUR", 0.0, 0.012)
            ke = np.clip(ke + fx_carry_cost, 0.055, 0.155)

        g_term = np.minimum(self.base_terminal_growth, ke - 0.025)
        implied_eps = price / fwd_pe
        implied_roe = np.clip(pb / fwd_pe, 0.05, 0.38)

        # 2. Structural Base P/E por Geografía / Sector (Calibración Sectorial Normativa)
        base_pe_map = {
            "Tech & Thematic": 23.5, "US Broad & Style": 19.5, "US Sectors": 19.5,
            "Utilities & Real Assets": 17.0, "Europe": 14.8, "Asia-Pacific": 15.2,
            "Emerging Markets": 12.2, "Global & Continental": 18.0
        }
        sec_json_list = df["sector_weights_json"].tolist() if "sector_weights_json" in df.columns else [{}] * n

        structural_base_pe = np.array([float(base_pe_map.get(c, 18.0)) for c in category], dtype=float)
        sotp_base_pes = np.zeros(n, dtype=float)
        _sotp_json_cache = {}
        for i in range(n):
            s_raw = sec_json_list[i]
            if isinstance(s_raw, str):
                cached_val = _sotp_json_cache.get(s_raw)
                if cached_val is not None:
                    sotp_base_pes[i] = cached_val if cached_val > 0 else structural_base_pe[i]
                    continue
                s_dict = json.loads(s_raw)
            else:
                s_dict = s_raw or {}
            tot_w = sum(s_dict.values()) if s_dict else 0.0
            if tot_w <= 0:
                res_pe = -1.0
                sotp_base_pes[i] = structural_base_pe[i]
            else:
                res_pe = sum(
                    s_dict.get(sec, 0.0) * SECTOR_SOTP_PE.get(
                        sec, SECTOR_SOTP_PE.get(str(sec).lower().replace(" ", "_"), 17.5)
                    )
                    for sec in s_dict
                ) / tot_w
                sotp_base_pes[i] = res_pe
            if isinstance(s_raw, str):
                _sotp_json_cache[s_raw] = res_pe

        # Calibración Estructural Look-Through: Fusión de Ancla Geográfica + Composición Sectorial Real (SOTP)
        structural_base_pe = np.round(0.55 * structural_base_pe + 0.45 * sotp_base_pes, 2)

        # Factor de Ajuste por Tipos de Interés y Duración (Interest Rate & ERP Adjustment Factor)
        ke_neutral = 0.085 + (crp * 0.80)
        rate_adj = np.clip(1.0 - (ke - ke_neutral) * 6.5, 0.72, 1.28)

        # Conversión Contable a Flujo de Caja Libre (FCF ratio_fcf ajustada por Devengos Sloan y Pricing Power)
        sloan_arr = df["sloan_accrual_ratio"].to_numpy(dtype=float, copy=False) if "sloan_accrual_ratio" in df.columns else np.zeros(n)
        pp_arr = df["pricing_power_score"].to_numpy(dtype=float, copy=False) if "pricing_power_score" in df.columns else np.full(n, 65.0)
        fcf_yield_ratio = np.clip(0.85 - (sloan_arr * 1.40) + ((pp_arr - 65.0) * 0.0012), 0.62, 1.02)
        fcf_ratio_pct = np.round(fcf_yield_ratio * 100.0, 1)

        # Payout Ratio, Retención, ROIC y Crecimiento Fundamental Sostenible (g = ROIC * Retención)
        implied_roic = np.round(np.clip(implied_roe * (0.86 + (pp_arr - 60.0) * 0.0012), 0.04, 0.36), 4)
        eva_spread_pct = np.round((implied_roic - ke) * 100.0, 2)
        payout_ratio = np.clip(dividend_yield * fwd_pe, 0.05, 0.88)
        payout_ratio_pct = np.round(payout_ratio * 100.0, 1)
        retention_rate = np.clip(1.0 - payout_ratio, 0.12, 0.90)
        reinvestment_rate = np.clip(retention_rate * 0.85, 0.18, 0.75)
        reinvestment_rate_pct = np.round(reinvestment_rate * 100.0, 1)

        # Bonus / Penalización por Calidad Estructural (ROE & ROIC vs ke spread + FCF ratio_fcf)
        roe_bonus = np.clip((implied_roe - ke) * 16.5 + (fcf_yield_ratio - 0.85) * 6.0, -2.8, 4.8)

        # Múltiplo Teórico de Gordon-Damodaran fusionado con Múltiplo Estructural Look-Through
        spread_pe = np.maximum(ke - g_term, 0.028)
        gordon_theoretical_pe = np.clip((fcf_yield_ratio * (1.0 + g_term)) / spread_pe + ((implied_roic - ke) / spread_pe) * 3.2, 8.0, 34.0)
        fair_pe = np.clip(0.76 * (structural_base_pe * rate_adj + roe_bonus) + 0.24 * gordon_theoretical_pe, 8.5, 33.5)
        intrinsic_pe = np.round(implied_eps * fair_pe, 2)

        # Crecimiento Etapa 1 (Años 1-5): Fusión de Momentum Forward/Trailing EPS + Crecimiento Sostenible ROIC + Tier
        trailing_pe_raw = df["trailing_pe"].to_numpy(dtype=float, copy=False) if "trailing_pe" in df.columns else (fwd_pe / 0.90)
        forward_eps_momentum = np.clip((trailing_pe_raw / np.maximum(fwd_pe, 2.0)) - 1.0, -0.04, 0.16)
        sustainable_g = np.clip(implied_roic * reinvestment_rate * 0.55, 0.015, 0.12)
        sustainable_growth_pct = np.round(sustainable_g * 100.0, 2)

        growth_bonus = np.select(
            [growth_tier == "Hyper", growth_tier == "High", growth_tier == "Medium"],
            [0.022, 0.014, 0.005],
            default=-0.003
        )
        g_stage1 = np.clip(0.55 * (g_term + growth_bonus + 0.012) + 0.25 * sustainable_g + 0.20 * (g_term + forward_eps_momentum * 0.35), 0.015, 0.145)

        # Pilar 2: Intrinsic_DCF (Modelo H de Damodaran 2-Etapas FCFE con Convergencia Gradual de Crecimiento)
        pv_flows = np.zeros(n)
        for t_yr in range(1, 6):
            # Convergencia lineal H-Model desde g_stage1 hacia g_term en la ventana explícita
            g_t = g_stage1 - ((g_stage1 - g_term) * (t_yr - 1) / 10.0)
            pv_flows += (implied_eps * fcf_yield_ratio * ((1.0 + g_t) ** t_yr)) / ((1.0 + ke) ** t_yr)

        terminal_eps = implied_eps * ((1.0 + (0.75 * g_stage1 + 0.25 * g_term)) ** 5)
        terminal_pe = np.clip(fair_pe * 0.94, 9.5, 28.0)
        pv_terminal = (terminal_eps * terminal_pe) / ((1.0 + ke) ** 5)
        intrinsic_dcf = np.round(pv_flows + pv_terminal, 2)

        # Pilar 3: Intrinsic_CAPE (Beneficio Normalizado Ajustado al Ciclo Económico & Margen)
        dist_sma200_arr = df["dist_sma200_pct"].to_numpy(dtype=float, copy=False) if "dist_sma200_pct" in df.columns else np.zeros(n)
        cycle_adj = np.clip(dist_sma200_arr / 100.0, -0.30, 0.30)
        normalized_eps = implied_eps * (1.0 - 0.45 * cycle_adj)
        norm_pe = np.clip(structural_base_pe * 0.96, 9.0, 29.0)
        intrinsic_cape = np.round(normalized_eps * norm_pe, 2)

        # Pilar 4: Intrinsic_RI (Residual Income Edwards-Bell-Ohlson P/B-ROE con Factor de Persistencia omega=0.82)
        book_value = price / np.maximum(pb, 0.5)
        residual_spread = implied_roe - ke
        justified_pb = np.clip(1.0 + (residual_spread / spread_pe) * 1.12, 0.70, 9.5)
        intrinsic_ri = np.round(book_value * justified_pb, 2)

        # Pilar 5: Intrinsic_Yield (Total Shareholder Yield: Dividendos + Recompras Netas de Acciones)
        fcf_yield_dec = (1.0 / fwd_pe) * fcf_yield_ratio
        fcf_yield_pct = np.round(fcf_yield_dec * 100.0, 2)
        buyback_yield_dec = np.clip((fcf_yield_dec - dividend_yield) * 0.52, 0.002, 0.055)
        buyback_yield_pct = np.round(buyback_yield_dec * 100.0, 2)
        total_shareholder_yield_pct = np.round((dividend_yield + buyback_yield_dec) * 100.0, 2)

        total_cash_yield = np.clip(dividend_yield + (1.0 / fwd_pe) * 0.52, 0.024, 0.095)
        target_yield = np.clip(ke - g_term, 0.030, 0.085)
        intrinsic_yield = np.round((price * total_cash_yield * (1.0 + g_term * 0.5)) / np.maximum(target_yield * 0.90, 0.025), 2)

        # Pilar 6: Intrinsic_SOTP (Valoración por Suma de Partes Sectorial Synthetic DCF)
        sotp_fair_pe = np.clip(sotp_base_pes * rate_adj + roe_bonus * 0.5, 8.5, 33.0)
        intrinsic_sotp = np.round(implied_eps * sotp_fair_pe, 2)

        # Pilar 7: Intrinsic_CFROI (Modelo Mauboussin / Holt CFROI Reinvestment Proxy)
        cfroi_multiplier = 1.0 + ((implied_roic - ke) / np.maximum(ke, 0.05)) * reinvestment_rate
        intrinsic_cfroi = np.round(book_value * cfroi_multiplier, 2)

        # Ponderación Dinámica Bayesiana Multi-Modelo según Ciclicidad
        cyclicality = df["cyclicality"].values if "cyclicality" in df.columns else np.array(["Moderate"] * n)

        w_pe = np.select(
            [cyclicality == "High_Growth", cyclicality == "Defensive", cyclicality == "Cyclical"],
            [0.20, 0.16, 0.16],
            default=0.20
        )
        w_dcf = np.select(
            [cyclicality == "High_Growth", cyclicality == "Defensive", cyclicality == "Cyclical"],
            [0.28, 0.18, 0.18],
            default=0.22
        )
        w_sotp = np.select(
            [cyclicality == "High_Growth", cyclicality == "Defensive", cyclicality == "Cyclical"],
            [0.18, 0.18, 0.18],
            default=0.18
        )
        w_cape = np.select(
            [cyclicality == "High_Growth", cyclicality == "Defensive", cyclicality == "Cyclical"],
            [0.12, 0.12, 0.24],
            default=0.15
        )
        w_ri = np.select(
            [cyclicality == "High_Growth", cyclicality == "Defensive", cyclicality == "Cyclical"],
            [0.10, 0.10, 0.10],
            default=0.12
        )
        w_yield = np.select(
            [cyclicality == "High_Growth", cyclicality == "Defensive", cyclicality == "Cyclical"],
            [0.08, 0.22, 0.10],
            default=0.10
        )
        w_cfroi = np.select(
            [cyclicality == "High_Growth", cyclicality == "Defensive", cyclicality == "Cyclical"],
            [0.04, 0.04, 0.04],
            default=0.03
        )

        intrinsic_composite = np.round(
            (w_pe * intrinsic_pe) + (w_dcf * intrinsic_dcf) + (w_sotp * intrinsic_sotp) +
            (w_cape * intrinsic_cape) + (w_ri * intrinsic_ri) + (w_yield * intrinsic_yield) +
            (w_cfroi * intrinsic_cfroi),
            2
        )

        # Síntesis Simplificada en 3 Macro-Pilares Intuitivos de Decisión
        # 1. Pilar Beneficios & Múltiplos (Fair P/E + Shiller CAPE + SOTP)
        w_earn_sum = np.maximum(w_pe + w_cape + w_sotp, 1e-4)
        pillar_earnings = np.round((w_pe * intrinsic_pe + w_cape * intrinsic_cape + w_sotp * intrinsic_sotp) / w_earn_sum, 2)
        pillar_earnings_upside = np.round(((pillar_earnings - price) / price) * 100.0, 1)

        # 2. Pilar Flujos Libres de Caja & Rendimiento al Accionista (DCF + Yield + CFROI)
        w_cf_sum = np.maximum(w_dcf + w_yield + w_cfroi, 1e-4)
        pillar_cashflows = np.round((w_dcf * intrinsic_dcf + w_yield * intrinsic_yield + w_cfroi * intrinsic_cfroi) / w_cf_sum, 2)
        pillar_cashflows_upside = np.round(((pillar_cashflows - price) / price) * 100.0, 1)

        # 3. Pilar Creación de Valor & Balance (Residual Income / EVA Spread)
        pillar_economic_value = np.round(intrinsic_ri, 2)
        pillar_economic_upside = np.round(((pillar_economic_value - price) / price) * 100.0, 1)

        # Métricas de Rendimiento, Desviación y Factores
        upside_pct = np.round(((intrinsic_composite - price) / price) * 100.0, 2)
        excess_return_spread = implied_roe - ke

        # Múltiplo de Creación de Valor (ROE / ke) y Equity Risk Premium Implícito (iERP)
        value_creation_multiple = np.round(implied_roe / np.maximum(ke, 0.01), 2)
        implied_ke = np.clip((1.0 / fwd_pe) + g_term, 0.035, 0.22)
        implied_erp = np.round((implied_ke - self.rf_rate) * 100.0, 2)

        # Dispersión y Consenso entre los Modelos Fundamentales (7 Pilares Cuantitativos)
        models_stack = np.vstack([intrinsic_pe, intrinsic_dcf, intrinsic_sotp, intrinsic_cape, intrinsic_ri, intrinsic_yield, intrinsic_cfroi])
        models_std = np.std(models_stack, axis=0)
        model_dispersion_pct = np.round((models_std / np.maximum(intrinsic_composite, 1.0)) * 100.0, 2)
        model_agreement_score = np.round(np.clip(100.0 - (model_dispersion_pct * 3.0), 10.0, 99.0), 1)
        model_agreement_pct = model_agreement_score
        cross_sectional_dispersion_pct = np.round((rankdata(model_dispersion_pct) / n) * 100.0, 1)

        # Intervalo Cuantitativo de Credibilidad Bayesiana (P20 - P80) y Margen de Seguridad
        intrinsic_value_p20 = np.round(np.percentile(models_stack, 20.0, axis=0), 2)
        intrinsic_value_p80 = np.round(np.percentile(models_stack, 80.0, axis=0), 2)
        margin_of_safety_pct = np.round(((intrinsic_composite - price) / np.maximum(intrinsic_composite, 1.0)) * 100.0, 2)
        confidence_interval_spread_pct = np.round(((intrinsic_value_p80 - intrinsic_value_p20) / np.maximum(intrinsic_composite, 1.0)) * 100.0, 2)

        # Descomposición del Retorno Esperado Total a 12 Meses (Institucional 3 Motores)
        # 1. Rendimiento al accionista (Dividend Yield + Retorno de Recompras de acciones)
        shareholder_cash_yield_pct = np.round((dividend_yield + (1.0 / np.maximum(fwd_pe, 1.0)) * 0.40) * 100.0, 2)
        # 2. Crecimiento fundamental del beneficio neto por acción (EPS Growth)
        fundamental_eps_growth_pct = np.round(g_stage1 * 100.0, 2)
        # 3. Expansión / Contracción de múltiplo P/E hacia fair P/E (asumiendo 50% de convergencia en 12 meses)
        valuation_rerating_pct = np.round(((fair_pe / np.maximum(fwd_pe, 1.0)) ** 0.5 - 1.0) * 100.0, 2)
        # Retorno Esperado Total a 12 Meses
        expected_total_return_12m_pct = np.round(shareholder_cash_yield_pct + fundamental_eps_growth_pct + valuation_rerating_pct, 2)

        # Z-Score de Valoración (cuántas desviaciones estándar dista del múltiplo justo estructural)
        valuation_z_score = np.round((fair_pe - fwd_pe) / np.maximum(fair_pe * 0.18, 1.0), 2)

        # Crecimiento Nominal Consenso 3-5Y (ROIC * Reinversión + Momentum Forward EPS + Prima Secular) para PEG y PEGY
        tier_cagr_add = np.select(
            [growth_tier == "Hyper", growth_tier == "High", growth_tier == "Medium"],
            [0.055, 0.035, 0.018],
            default=0.005
        )
        consensus_eps_cagr_5y_pct = np.round(
            np.clip((implied_roic * reinvestment_rate + forward_eps_momentum * 0.35 + tier_cagr_add) * 100.0, 3.5, 26.0),
            2
        )

        # Métricas Institucionales de Alta Precisión: PEG, PEGY (Peter Lynch), EV/EBITDA, Fed Spread, TIR 5Y, SNR y Probabilidad Bayesiana
        peg_ratio = np.round(fwd_pe / np.maximum(consensus_eps_cagr_5y_pct, 3.0), 2)
        pegy_ratio = np.round(fwd_pe / np.maximum(consensus_eps_cagr_5y_pct + total_shareholder_yield_pct, 3.5), 2)

        # EV/EBITDA Implícito y EV/EBITDA Justo (ajustado por estructura de capital e intensidad de depreciación sectorial)
        ev_to_pe_factor = np.select(
            [cyclicality == "High_Growth", cyclicality == "Defensive", cyclicality == "Cyclical"],
            [0.74, 0.68, 0.64],
            default=0.70
        )
        ev_ebitda_implied = np.round(np.clip(fwd_pe * ev_to_pe_factor, 4.5, 45.0), 2)
        fair_ev_ebitda = np.round(np.clip(fair_pe * ev_to_pe_factor, 5.0, 32.0), 2)
        ev_ebitda_discount_pct = np.round(((fair_ev_ebitda - ev_ebitda_implied) / np.maximum(ev_ebitda_implied, 1.0)) * 100.0, 1)

        # Fed Model / Yardeni Earnings Yield Spread sobre Tasa Libre de Riesgo 10Y (en puntos básicos)
        earnings_yield_pct = np.round((1.0 / fwd_pe) * 100.0, 2)
        earnings_yield_spread_bps = np.round(((1.0 / fwd_pe) - self.rf_rate) * 10000.0, 0)
        roic_wacc_spread_bps = np.round((implied_roic - ke) * 10000.0, 0)

        # TIR Fundamental Esperada a 5 Años (5-Year Annualized IRR / CAGR con convergencia al 80% de Fair P/E)
        terminal_mult_5y = fwd_pe + 0.80 * (fair_pe - fwd_pe)
        price_5y_est = implied_eps * ((1.0 + g_stage1) ** 5) * terminal_mult_5y
        cagr_price_5y = (np.maximum(price_5y_est, price * 0.30) / price) ** (1.0 / 5.0) - 1.0
        irr_5y_expected_pct = np.round((cagr_price_5y + (shareholder_cash_yield_pct / 100.0) * 0.85) * 100.0, 2)

        # Error Estándar Multi-Modelo (SE %), Ratio Señal-Ruido (SNR) y Probabilidad Bayesiana P(IV > Precio)
        valuation_std_error_pct = np.round(np.clip(model_dispersion_pct / np.sqrt(7.0), 1.2, 18.0), 2)
        valuation_snr = np.round(np.abs(upside_pct) / np.maximum(valuation_std_error_pct, 1.0), 2)
        effective_sigma = np.maximum(models_std, price * 0.045)
        t_stat_val = (intrinsic_composite - price) / effective_sigma
        bayesian_prob_undervalued_pct = np.round(np.clip(t.cdf(t_stat_val, df=6) * 100.0, 1.0, 99.0), 1)

        # 5-Factor DNA Fingerprint (Escala Institucional 0-100)
        # 1. Factor Valor (Upside intrínseco + Descuento P/E + Descuento P/B)
        pe_discount_ratio = fair_pe / np.maximum(fwd_pe, 1.0)
        pb_discount_ratio = justified_pb / np.maximum(pb, 0.3)
        pct_upside = (rankdata(upside_pct) / n) * 100.0
        pct_pe_discount = (rankdata(pe_discount_ratio) / n) * 100.0
        pct_pb_discount = (rankdata(pb_discount_ratio) / n) * 100.0
        factor_value = np.round(np.clip(0.50 * pct_upside + 0.30 * pct_pe_discount + 0.20 * pct_pb_discount, 0.0, 100.0), 1)

        # 2. Factor Calidad (ROE + Margen de Creación de Valor ROE - ke)
        pct_roe = (rankdata(implied_roe) / n) * 100.0
        pct_excess = (rankdata(excess_return_spread) / n) * 100.0
        factor_quality = np.round(np.clip(0.50 * pct_roe + 0.50 * pct_excess, 0.0, 100.0), 1)

        # 3. Factor Momentum (RRG Momentum / Retorno 3M / Retorno 1Y)
        rs_mom_arr = df["rs_momentum"].to_numpy(dtype=float, copy=False) if "rs_momentum" in df.columns else (
            df["ret_1y"].to_numpy(dtype=float, copy=False) if "ret_1y" in df.columns else np.full(n, 100.0)
        )
        pct_mom = (rankdata(rs_mom_arr) / n) * 100.0
        factor_momentum = np.round(np.clip(pct_mom, 0.0, 100.0), 1)

        # 4. Factor Baja Volatilidad (Volatilidad Anual Inversa + Menor Pérdida en Cola CVaR)
        vols_arr = df["volatility_1y"].to_numpy(dtype=float, copy=False) if "volatility_1y" in df.columns else np.full(n, 0.16)
        cvar_arr = df["cvar_95_daily"].to_numpy(dtype=float, copy=False) if "cvar_95_daily" in df.columns else np.full(n, -0.02)
        pct_inv_vol = (rankdata(-vols_arr) / n) * 100.0
        pct_cvar = (rankdata(cvar_arr) / n) * 100.0
        factor_lowvol = np.round(np.clip(0.50 * pct_inv_vol + 0.50 * pct_cvar, 0.0, 100.0), 1)

        # 5. Factor Income / Dividendos (Dividend Yield + Total Shareholder Yield)
        pct_div = (rankdata(dividend_yield) / n) * 100.0
        factor_income = np.round(np.clip(pct_div, 0.0, 100.0), 1)

        # Ponderación personalizable o default institucional
        if factor_weights is None:
            w_fv, w_fq, w_fm, w_fl, w_fi = 0.35, 0.25, 0.15, 0.15, 0.10
        else:
            w_fv = float(factor_weights.get("w_val", factor_weights.get("w_fv", 0.35)))
            w_fq = float(factor_weights.get("w_qual", factor_weights.get("w_fq", 0.25)))
            w_fm = float(factor_weights.get("w_mom", factor_weights.get("w_fm", 0.15)))
            w_fl = float(factor_weights.get("w_eff", factor_weights.get("w_fl", 0.15)))
            w_fi = float(factor_weights.get("w_inc", factor_weights.get("w_fi", 0.10)))
            tot_w = w_fv + w_fq + w_fm + w_fl + w_fi
            if tot_w <= 0.0:
                tot_w = 1.0
            w_fv, w_fq, w_fm, w_fl, w_fi = w_fv / tot_w, w_fq / tot_w, w_fm / tot_w, w_fl / tot_w, w_fi / tot_w

        quant_score = np.round(
            np.clip(
                (w_fv * factor_value) + (w_fq * factor_quality) + (w_fm * factor_momentum) + (w_fl * factor_lowvol) + (w_fi * factor_income),
                0.0, 100.0
            ),
            1
        )

        score_valuation = factor_value
        score_quality = factor_quality
        score_efficiency = factor_lowvol
        score_momentum = factor_momentum

        # Alpha Rating Tier Institucional (AAA, AA, A, BBB, BB, C/D)
        alpha_conditions = [
            (quant_score >= 80.0) & (upside_pct >= 8.0),
            quant_score >= 68.0,
            quant_score >= 54.0,
            quant_score >= 40.0,
            quant_score >= 26.0
        ]
        alpha_labels = ["AAA", "AA", "A", "BBB", "BB"]
        alpha_tier = np.select(alpha_conditions, alpha_labels, default="C/D")

        # Objetivos de Precio: Bear, Base, Bull
        mdd_pen = np.abs(df["max_drawdown_1y"].to_numpy(dtype=float, copy=False)) if "max_drawdown_1y" in df.columns else np.full(n, 0.10)
        ret_pot = np.maximum(df["ret_1y"].to_numpy(dtype=float, copy=False), 0.10) if "ret_1y" in df.columns else np.full(n, 0.15)
        bear_target = np.round(np.minimum(intrinsic_composite * 0.88, price * (1.0 - np.maximum(mdd_pen, 0.08))), 2)
        bull_target = np.round(np.maximum(intrinsic_composite * 1.15, price * (1.0 + np.maximum(ret_pot, 0.12))), 2)

        # Perfil Factorial Extendido y Calidad del Foso Económico (Moat)
        pricing_power = df["pricing_power_score"].to_numpy(dtype=float, copy=False) if "pricing_power_score" in df.columns else np.full(n, 50.0)
        factor_resilience = np.round(np.clip(0.40 * factor_lowvol + 0.35 * pricing_power + 0.25 * (100.0 - np.clip(mdd_pen * 100.0, 0.0, 100.0)), 0.0, 100.0), 1)
        factor_growth = np.round(np.clip(fundamental_eps_growth_pct * 4.5 + (rankdata(ret_pot) / n) * 55.0, 0.0, 100.0), 1)
        quality_moat_score = np.round(np.clip(0.40 * pricing_power + 0.30 * np.clip(50.0 + eva_spread_pct * 5.0, 0.0, 100.0) + 0.30 * factor_quality, 0.0, 100.0), 1)

        dominant_valuation_driver = np.select(
            [
                (cyclicality == "High_Growth"),
                (cyclicality == "Defensive") & (dividend_yield >= 0.032),
                (cyclicality == "Cyclical"),
                (implied_roe >= ke + 0.04),
            ],
            [
                "Flujos Libres FCF (DCF & Reinversión)",
                "Dividendo y Retorno al Accionista (Yield/Carry)",
                "Ciclo Normalizado (CAPE & Suma de Partes)",
                "Creación de Valor Económico (EVA / ROIC)",
            ],
            default="Múltiplo Justo Fundamental (P/E & ROIC)",
        )

        # Detector Cuantitativo de Trampas de Valor (Filtro Institucional de Calidad)
        ret_1y_arr = df["ret_1y"].to_numpy(dtype=float, copy=False) if "ret_1y" in df.columns else np.zeros(n)
        dist_sma200_arr = df["dist_sma200_pct"].to_numpy(dtype=float, copy=False) if "dist_sma200_pct" in df.columns else np.zeros(n)
        is_value_trap = (upside_pct > 5.0) & (implied_roe < (ke - 0.005)) & ((ret_1y_arr < -0.08) | (dist_sma200_arr < -7.0))
        trap_warning = np.where(
            is_value_trap,
            "⚠️ TRAMPA DE VALOR: Destrucción de capital (ROE < Ke) con deterioro tendencial persistente",
            "OK"
        )

        # Grado de Confianza del Modelo según Dispersión
        confidence_grade = np.select(
            [model_dispersion_pct < 12.0, model_dispersion_pct <= 22.0],
            ["Alta Convicción", "Convicción Media"],
            default="Baja Convicción / Alta Incertidumbre"
        )

# Veredicto Institucional Accionable (calculado tras niveles de precios y ratio R/B)

        # Valuation Status
        status_conditions = [
            upside_pct >= 15.0,
            (upside_pct >= 5.0) & (upside_pct < 15.0),
            (upside_pct > -5.0) & (upside_pct < 5.0),
            (upside_pct <= -5.0) & (upside_pct > -15.0),
            upside_pct <= -15.0
        ]
        status_labels = [
            "Infravalorado (Fuerte Compra)",
            "Moderadamente Infravalorado",
            "En Valor Razonable (Fair Value)",
            "Moderadamente Sobrevalorado",
            "Sobrevalorado (Caro)"
        ]
        valuation_status = np.select(status_conditions, status_labels, default="En Valor Razonable (Fair Value)")

        # 8. Descomposición Institucional EPV vs PVGO
        book_value = np.round(price / np.maximum(pb, 0.5), 2)
        epv_value = np.round((implied_eps * 0.82) / ke, 2)
        pvgo_implied_market = np.round(price - epv_value, 2)
        pvgo_pct_of_price = np.round(np.clip((pvgo_implied_market / price) * 100.0, -100.0, 95.0), 1)
        pvgo_intrinsic = np.round(intrinsic_composite - epv_value, 2)

        # 9. Reverse DCF (Expectativas Implícitas del Mercado)
        g_implied = np.round(np.clip(ke - ((implied_eps * 0.78) / price), -0.030, ke - 0.010), 4)
        expectations_gap_bps = np.round((g_stage1 - g_implied) * 10000.0, 1)

        # 10. Equity Duration (Sensibilidad a Tipos de Interés en Años)
        equity_duration_years = np.round(np.clip((1.0 + ke) / np.maximum(ke - g_term, 0.025) * 0.65, 6.0, 28.0), 2)

        # 11. Criterio de Kelly Fraccional y Señal Táctica (Meta-Labeling)
        hurst_arr = df["hurst_exponent"].to_numpy(dtype=float, copy=False) if "hurst_exponent" in df.columns else np.full(n, 0.52)
        chop_arr = df["choppiness_14"].to_numpy(dtype=float, copy=False) if "choppiness_14" in df.columns else np.full(n, 48.0)
        rsi_arr = df["rsi_14"].to_numpy(dtype=float, copy=False) if "rsi_14" in df.columns else np.full(n, 55.0)
        chandelier_arr = df["chandelier_stop_long"].to_numpy(dtype=float, copy=False) if "chandelier_stop_long" in df.columns else (price * 0.94)

        # Niveles de Precios Operativos de Mesa
        support_1y_arr = df["support_level_1y"].to_numpy(dtype=float, copy=False) if "support_level_1y" in df.columns else (price * 0.92)
        optimal_buy_zone_high = np.round(np.where(upside_pct >= 10.0, price, price * 0.99), 2)
        optimal_buy_zone_low = np.round(np.minimum(optimal_buy_zone_high * 0.97, np.maximum(price * 0.88, np.minimum(support_1y_arr, price * 0.95))), 2)
        target_price_12m = np.round(np.where(is_value_trap, intrinsic_composite * 0.92, intrinsic_composite), 2)
        stop_loss_level = np.round(np.minimum(np.maximum(price * 0.85, np.minimum(price * 0.95, chandelier_arr)), price * 0.97), 2)
        risk_reward_ratio = np.round(np.maximum(target_price_12m - price, 0.0) / np.maximum(price - stop_loss_level, 0.50), 2)

        # Veredicto Institucional Accionable de Mesa (Filtro Crítico de 5 Criterios)
        is_critical_conviction = (
            (~is_value_trap) &
            (upside_pct >= 12.0) &
            (quant_score >= 60.0) &
            (eva_spread_pct >= 0.0) &
            (risk_reward_ratio >= 1.8)
        )
        verdict_conditions = [
            is_value_trap,
            is_critical_conviction,
            upside_pct >= 4.0,
            upside_pct <= -5.0
        ]
        verdict_labels = [
            "🟠 TRAMPA DE VALOR",
            "🟢 COMPRA CONVICCIÓN",
            "🔵 ACUMULAR EN SOPORTE",
            "🔴 SOBREVALORADO"
        ]
        actionable_verdict = np.select(verdict_conditions, verdict_labels, default="🟡 MANTENER")

        score_h = np.where(hurst_arr >= 0.55, 25.0, np.where(hurst_arr >= 0.50, 18.0, 8.0))
        score_c = np.where(chop_arr <= 42.0, 25.0, np.where(chop_arr <= 52.0, 18.0, 8.0))
        score_r = np.where((rsi_arr >= 40.0) & (rsi_arr <= 65.0), 25.0, np.where((rsi_arr >= 35.0) & (rsi_arr <= 70.0), 18.0, 8.0))
        score_ch = np.where(price >= chandelier_arr, 25.0, 5.0)
        tactical_timing_score = np.round(np.clip(score_h + score_c + score_r + score_ch, 5.0, 99.0), 1)

        vols_arr = df["volatility_1y"].to_numpy(dtype=float, copy=False) if "volatility_1y" in df.columns else np.full(n, 0.16)
        p_win = np.clip(0.45 + (upside_pct / 100.0) * 0.40 + ((quant_score - 50.0) / 100.0) * 0.15, 0.25, 0.85)
        b_payoff = np.clip(np.maximum(bull_target - price, 1.0) / np.maximum(price - bear_target, 1.0), 0.6, 3.5)
        full_kelly = np.maximum((p_win * b_payoff - (1.0 - p_win)) / b_payoff, 0.0)
        vol_scale = np.clip(0.16 / np.maximum(vols_arr, 0.08), 0.5, 1.5)
        half_kelly_weight_pct = np.round(np.clip(full_kelly * 0.5 * 100.0 * vol_scale * 0.6, 0.0, 15.0), 2)

        # Semáforo de Momento de Entrada Institucional (Timing_Trigger)
        rrg_quad = df["rrg_quadrant"].values if "rrg_quadrant" in df.columns else np.array(["Neutral"] * n)
        is_rrg_favorable = np.isin(rrg_quad, ["Mejorando", "Liderando", "Improving", "Leading"])
        bounce_confirmed = (price >= support_1y_arr * 1.008) | ((rsi_arr >= 35.0) & (rsi_arr <= 58.0)) | (dist_sma200_arr > -5.0)
        timing_condition = (upside_pct >= 10.0) & is_rrg_favorable & bounce_confirmed
        timing_trigger = np.where(
            timing_condition,
            "🟢 Disparador Técnico-Fundamental Confirmado",
            np.where(upside_pct >= 8.0, "🟡 En Observación (Catalizador Pendiente)", "⚪ Esperar Confirmación de Señal")
        )

        # Ajuste de Divisa Estructural
        curr_penalty = df["currency_drag_penalty_pct"].to_numpy(dtype=float, copy=False) if "currency_drag_penalty_pct" in df.columns else np.zeros(n)
        expected_total_return_fx_adjusted = np.round(expected_total_return_12m_pct - curr_penalty, 2)

        # Diagnóstico Ejecutivo Sintético en Lenguaje Natural (3 Puntos Clave)
        diag_val_arr = []
        diag_qual_arr = []
        diag_act_arr = []
        for i in range(n):
            u_i = upside_pct[i]
            iv_i = intrinsic_composite[i]
            is_trap_i = is_value_trap[i]
            roe_i = implied_roe[i] * 100.0
            ke_i = ke[i] * 100.0
            div_i = dividend_yield[i] * 100.0
            stop_i = stop_loss_level[i]
            b_low_i = optimal_buy_zone_low[i]
            b_high_i = optimal_buy_zone_high[i]
            tgt_i = target_price_12m[i]

            # 1. Diagnóstico de Valoración
            if u_i >= 12.0:
                d_v = f"Cotiza con un atractivo descuento del {u_i:+.1f}% frente a su valor fundamental (${iv_i:,.2f})."
            elif u_i >= 0.0:
                d_v = f"Cotiza en rango razonable con un margen moderado del {u_i:+.1f}% (Valor justo: ${iv_i:,.2f})."
            else:
                d_v = f"Cotiza con una prima del {abs(u_i):.1f}% sobre su valor fundamental (${iv_i:,.2f})."

            # 2. Diagnóstico de Calidad y Solvencia
            if is_trap_i:
                d_q = f"Alerta de calidad: la rentabilidad (ROE {roe_i:.1f}%) no cubre el coste de capital ({ke_i:.1f}%), indicando erosión patrimonial."
            elif roe_i >= ke_i + 3.0:
                d_q = f"Alta rentabilidad sobre capital (ROE {roe_i:.1f}% vs coste {ke_i:.1f}%), con dividendo del {div_i:.2f}% y creación sostenida de valor."
            else:
                d_q = f"Calidad equilibrada: rentabilidad estable (ROE {roe_i:.1f}% vs coste {ke_i:.1f}%) y yield anual del {div_i:.2f}%."

            # 3. Acción Práctica Recomendada
            if is_trap_i:
                d_a = "Recomendación: EVITAR o rotar hacia índices con mayor retorno sobre capital."
            elif u_i >= 10.0:
                d_a = f"Oportunidad de compra. Zona óptima de entrada: ${b_low_i:,.2f} - ${b_high_i:,.2f} con objetivo en ${tgt_i:,.2f} (Stop de seguridad: ${stop_i:,.2f})."
            elif u_i >= 3.0:
                d_a = f"Acumular con compras periódicas (DCA). Zona de entrada sugerida: ${b_low_i:,.2f} - ${b_high_i:,.2f}."
            else:
                d_a = f"Mantener posición actual. Para nuevas compras, esperar retroceso a la zona de ${b_low_i:,.2f}."

            diag_val_arr.append(d_v)
            diag_qual_arr.append(d_q)
            diag_act_arr.append(d_a)

        # Asignación limpia sin fragmentación
        df_val = df.copy()
        calculated_dict = {
            "cost_of_equity": np.round(ke, 4),
            "implied_roe": np.round(implied_roe, 4),
            "implied_roic": implied_roic,
            "eva_spread_pct": eva_spread_pct,
            "excess_return_spread": np.round(excess_return_spread, 4),
            "value_creation_multiple": value_creation_multiple,
            "implied_erp": implied_erp,
            "g_term": np.round(g_term, 4),
            "g_stage1": np.round(g_stage1, 4),
            "structural_base_pe": np.round(structural_base_pe, 2),
            "rate_adj": np.round(rate_adj, 4),
            "roe_bonus": np.round(roe_bonus, 2),
            "fair_pe": np.round(fair_pe, 2),
            "justified_pb": np.round(justified_pb, 2),
            "intrinsic_dcf": intrinsic_dcf,
            "intrinsic_pe": intrinsic_pe,
            "intrinsic_sotp": intrinsic_sotp,
            "intrinsic_cfroi": intrinsic_cfroi,
            "intrinsic_cape": intrinsic_cape,
            "intrinsic_cape_norm": intrinsic_cape,
            "intrinsic_ri": intrinsic_ri,
            "intrinsic_yield": intrinsic_yield,
            "intrinsic_value_composite": intrinsic_composite,
            "intrinsic_value_p20": intrinsic_value_p20,
            "intrinsic_value_p80": intrinsic_value_p80,
            "margin_of_safety_pct": margin_of_safety_pct,
            "confidence_interval_spread_pct": confidence_interval_spread_pct,
            "pillar_earnings": pillar_earnings,
            "pillar_earnings_upside": pillar_earnings_upside,
            "pillar_cashflows": pillar_cashflows,
            "pillar_cashflows_upside": pillar_cashflows_upside,
            "pillar_economic_value": pillar_economic_value,
            "pillar_economic_upside": pillar_economic_upside,
            "diag_valuation": diag_val_arr,
            "diag_quality": diag_qual_arr,
            "diag_action": diag_act_arr,
            "upside_pct": upside_pct,
            "is_value_trap": is_value_trap,
            "trap_warning": trap_warning,
            "confidence_grade": confidence_grade,
            "actionable_verdict": actionable_verdict,
            "timing_trigger": timing_trigger,
            "dominant_valuation_driver": dominant_valuation_driver,
            "optimal_buy_zone_low": optimal_buy_zone_low,
            "optimal_buy_zone_high": optimal_buy_zone_high,
            "target_price_12m": target_price_12m,
            "stop_loss_level": stop_loss_level,
            "model_dispersion_pct": model_dispersion_pct,
            "model_agreement_score": model_agreement_score,
            "model_agreement_pct": model_agreement_pct,
            "cross_sectional_dispersion_pct": cross_sectional_dispersion_pct,
            "shareholder_cash_yield_pct": shareholder_cash_yield_pct,
            "fundamental_eps_growth_pct": fundamental_eps_growth_pct,
            "valuation_rerating_pct": valuation_rerating_pct,
            "expected_total_return_12m_pct": expected_total_return_12m_pct,
            "expected_total_return_fx_adjusted": expected_total_return_fx_adjusted,
            "valuation_z_score": valuation_z_score,
            "fcf_ratio_pct": fcf_ratio_pct,
            "fcf_yield_pct": fcf_yield_pct,
            "payout_ratio_pct": payout_ratio_pct,
            "reinvestment_rate_pct": reinvestment_rate_pct,
            "sustainable_growth_pct": sustainable_growth_pct,
            "consensus_eps_cagr_5y_pct": consensus_eps_cagr_5y_pct,
            "buyback_yield_pct": buyback_yield_pct,
            "total_shareholder_yield_pct": total_shareholder_yield_pct,
            "peg_ratio": peg_ratio,
            "pegy_ratio": pegy_ratio,
            "ev_ebitda_implied": ev_ebitda_implied,
            "fair_ev_ebitda": fair_ev_ebitda,
            "ev_ebitda_discount_pct": ev_ebitda_discount_pct,
            "earnings_yield_pct": earnings_yield_pct,
            "earnings_yield_spread_bps": earnings_yield_spread_bps,
            "roic_wacc_spread_bps": roic_wacc_spread_bps,
            "irr_5y_expected_pct": irr_5y_expected_pct,
            "valuation_std_error_pct": valuation_std_error_pct,
            "valuation_snr": valuation_snr,
            "bayesian_prob_undervalued_pct": bayesian_prob_undervalued_pct,
            "book_value": book_value,
            "epv_value": epv_value,
            "pvgo_implied_market": pvgo_implied_market,
            "pvgo_pct_of_price": pvgo_pct_of_price,
            "pvgo_intrinsic": pvgo_intrinsic,
            "g_implied": g_implied,
            "expectations_gap_bps": expectations_gap_bps,
            "equity_duration_years": equity_duration_years,
            "tactical_timing_score": tactical_timing_score,
            "half_kelly_weight_pct": half_kelly_weight_pct,
            "factor_value": factor_value,
            "factor_quality": factor_quality,
            "factor_momentum": factor_momentum,
            "factor_lowvol": factor_lowvol,
            "factor_income": factor_income,
            "factor_resilience": factor_resilience,
            "factor_growth": factor_growth,
            "quality_moat_score": quality_moat_score,
            "score_valuation": score_valuation,
            "score_quality": score_quality,
            "score_efficiency": score_efficiency,
            "score_momentum": score_momentum,
            "quant_score": quant_score,
            "alpha_tier": alpha_tier,
            "bear_target": bear_target,
            "bull_target": bull_target,
            "risk_reward_ratio": risk_reward_ratio,
            "valuation_status": valuation_status
        }
        overlap_cols = [k for k in calculated_dict.keys() if k in df_val.columns]
        if overlap_cols:
            df_val = df_val.drop(columns=overlap_cols)
        df_val = pd.concat([df_val, pd.DataFrame(calculated_dict, index=df_val.index)], axis=1)

        if "effective_n_holdings" not in df_val.columns:
            df_val["effective_n_holdings"] = df_val["n_eff"] if "n_eff" in df_val.columns else 50.0
        if "n_eff" not in df_val.columns:
            df_val["n_eff"] = df_val["effective_n_holdings"]
        if "currency_drag_pct" not in df_val.columns:
            df_val["currency_drag_pct"] = df_val["currency_drag_penalty_pct"] if "currency_drag_penalty_pct" in df_val.columns else 0.0
        if "currency_drag_penalty_pct" not in df_val.columns:
            df_val["currency_drag_penalty_pct"] = df_val["currency_drag_pct"]
        if "megacap_warning" not in df_val.columns:
            df_val["megacap_warning"] = df_val["megacap_concentration_warning"] if "megacap_concentration_warning" in df_val.columns else ""
        if "megacap_concentration_warning" not in df_val.columns:
            df_val["megacap_concentration_warning"] = df_val["megacap_warning"]

        # 12. Taxonomía Sectorial/Temática y Métricas Relativas Intra-Sector (Peer Group Alfa)
        if "thematic_cluster" not in df_val.columns:
            from universe import get_thematic_cluster
            df_val["thematic_cluster"] = [get_thematic_cluster(t) for t in df_val["ticker"]]

        trailing_pe_arr = df_val["trailing_pe"].to_numpy(dtype=float, copy=False) if "trailing_pe" in df_val.columns else (fwd_pe * 1.12)
        df_val["multiple_compression_pct"] = np.round(((trailing_pe_arr - fwd_pe) / np.maximum(trailing_pe_arr, 1.0)) * 100.0, 1)

        sec_med_upside = df_val.groupby("thematic_cluster")["upside_pct"].transform("median")
        df_val["sector_median_upside"] = np.round(sec_med_upside, 2)
        df_val["sector_relative_upside_pct"] = np.round(df_val["upside_pct"] - df_val["sector_median_upside"], 2)

        # Ranking percentil dentro de cada cluster temático/sectorial
        composite_peer_strength = (
            0.55 * df_val["quant_score"]
            + 0.45 * np.clip(df_val["upside_pct"] + 50.0, 0.0, 100.0)
            - np.where(df_val["is_value_trap"], 40.0, 0.0)
        )
        df_val["_peer_strength"] = composite_peer_strength
        df_val["cluster_percentile"] = np.round(
            df_val.groupby("thematic_cluster")["_peer_strength"].rank(pct=True) * 100.0, 1
        )
        df_val["cluster_rank"] = df_val.groupby("thematic_cluster")["_peer_strength"].rank(ascending=False, method="first").astype(int)
        df_val["is_sector_leader"] = (df_val["cluster_rank"] <= 2) & (~df_val["is_value_trap"])
        df_val.drop(columns=["_peer_strength"], inplace=True)

        return df_val

    def compute_sector_intelligence_matrix(self, val_df: pd.DataFrame) -> pd.DataFrame:
        """
        Agrega el universo valorado en los 13 Clusters Sectoriales y Geográficos Institucionales,
        calculando múltiplos medianos, creación de valor (ROE vs Ke), % de oportunidades de compra,
        veredicto táctico (Sobreponderar / Neutral / Infraponderar) y el Top Pick #1 de cada sector.
        """
        if val_df is None or val_df.empty:
            return pd.DataFrame()

        if "thematic_cluster" not in val_df.columns:
            from universe import get_thematic_cluster
            val_df = val_df.copy()
            val_df["thematic_cluster"] = [get_thematic_cluster(t) for t in val_df["ticker"]]

        rows = []
        for cluster_name, grp in val_df.groupby("thematic_cluster"):
            n_c = len(grp)
            med_up = float(grp["upside_pct"].median())
            mean_up = float(grp["upside_pct"].mean())
            med_fpe = float(grp["forward_pe"].median())
            med_fair_pe = float(grp["fair_pe"].median())
            med_roe = float(grp["implied_roe"].median()) * 100.0
            med_ke = float(grp["cost_of_equity"].median()) * 100.0
            med_div = float(grp["dividend_yield"].median()) * 100.0
            mean_qs = float(grp["quant_score"].mean())
            med_ret12m = float(grp["expected_total_return_12m_pct"].median()) if "expected_total_return_12m_pct" in grp.columns else (med_up + med_div)

            buy_mask = grp["actionable_verdict"].isin(["🟢 COMPRA CONVICCIÓN", "🔵 ACUMULAR EN SOPORTE"])
            pct_buy = round((buy_mask.sum() / max(n_c, 1)) * 100.0, 1)

            # Seleccionar Top Pick #1 (sin trampa de valor, máxima combinación de Quant Score + Upside)
            clean_grp = grp[~grp["is_value_trap"]].copy()
            if clean_grp.empty:
                clean_grp = grp.copy()
            clean_grp["_pick_score"] = clean_grp["quant_score"] * 0.55 + np.clip(clean_grp["upside_pct"], -30.0, 50.0) * 0.45
            clean_grp = clean_grp.sort_values("_pick_score", ascending=False)
            top_row = clean_grp.iloc[0]

            # Score de asignación táctica sectorial (0-100)
            sec_alloc_score = round(
                np.clip(50.0 + med_up * 1.4 + (mean_qs - 50.0) * 0.6 + (med_roe - med_ke) * 1.2, 5.0, 98.0),
                1
            )
            if sec_alloc_score >= 62.0 and med_up >= 4.0:
                sec_verdict = "🟢 SOBREPONDERAR (OW)"
            elif sec_alloc_score <= 42.0 or med_up <= -6.0:
                sec_verdict = "🔴 INFRAPONDERAR (UW)"
            else:
                sec_verdict = "🔵 NEUTRAL / SELECTIVO (MW)"

            rows.append({
                "thematic_cluster": cluster_name,
                "n_assets": int(n_c),
                "sector_alloc_score": sec_alloc_score,
                "sector_verdict": sec_verdict,
                "median_upside_pct": round(med_up, 1),
                "mean_upside_pct": round(mean_up, 1),
                "median_ret_12m_pct": round(med_ret12m, 1),
                "median_fwd_pe": round(med_fpe, 1),
                "median_fair_pe": round(med_fair_pe, 1),
                "median_roe_pct": round(med_roe, 1),
                "median_eva_spread_pct": round(med_roe - med_ke, 1),
                "median_div_yield_pct": round(med_div, 2),
                "mean_quant_score": round(mean_qs, 1),
                "pct_buy_zone": pct_buy,
                "top_pick_ticker": str(top_row["ticker"]),
                "top_pick_name": str(top_row["name"]),
                "top_pick_upside": round(float(top_row["upside_pct"]), 1),
                "top_pick_quant_score": round(float(top_row["quant_score"]), 1)
            })

        res_df = pd.DataFrame(rows).sort_values("sector_alloc_score", ascending=False).reset_index(drop=True)
        return res_df

    def compute_dcf_waterfall(self, row: pd.Series) -> dict:
        """
        Calcula la descomposición detallada del valor DCF en valor actual de los flujos
        explícitos (Años 1-5) y valor actual del valor terminal para el Waterfall Chart.
        """
        price = float(row.get("price", 100.0))
        fwd_pe = float(row.get("forward_pe", 18.0))
        ke = float(row.get("cost_of_equity", self.rf_rate + 0.045))
        g_s1 = float(row.get("g_stage1", 0.035))
        g_term = float(row.get("g_term", self.base_terminal_growth))
        implied_eps = price / fwd_pe
        base_mult_factor = 1.05

        cf_pv_years = []
        cf_nominal_years = []
        for t in range(1, 6):
            nom_cf = implied_eps * 0.82 * ((1.0 + g_s1) ** t)
            pv_cf = nom_cf / ((1.0 + ke) ** t)
            cf_nominal_years.append(round(nom_cf, 2))
            cf_pv_years.append(round(pv_cf, 2))

        terminal_eps = implied_eps * ((1.0 + g_s1) ** 5)
        terminal_pe = float(np.clip(base_mult_factor / np.maximum(ke - g_term, 0.032), 11.0, 28.0))
        nominal_tv = terminal_eps * terminal_pe
        pv_tv = round(nominal_tv / ((1.0 + ke) ** 5), 2)
        total_dcf = round(sum(cf_pv_years) + pv_tv, 2)
        pct_tv = round((pv_tv / total_dcf) * 100.0, 1) if total_dcf > 0 else 0.0
        book_val = float(row.get("book_value", price / max(float(row.get("price_to_book", 2.5)), 0.5)))
        epv_val = float(row.get("epv_value", (implied_eps * 0.82) / ke))
        pvgo_intr = float(row.get("pvgo_intrinsic", max(0.0, total_dcf - epv_val)))
        intr_comp = float(row.get("intrinsic_value_composite", total_dcf))

        return {
            "cf_pv_years": cf_pv_years,
            "cf_nominal_years": cf_nominal_years,
            "pv_explicit_total": round(sum(cf_pv_years), 2),
            "pv_terminal": pv_tv,
            "total_dcf": total_dcf,
            "pct_terminal": pct_tv,
            "terminal_pe": round(terminal_pe, 1),
            # Aliases para compatibilidad con interfaz y scripts
            "discounted_cfs": cf_pv_years,
            "dcf_total": total_dcf,
            "terminal_pct": pct_tv,
            # EPV / PVGO Bridge
            "book_value": round(book_val, 2),
            "epv_value": round(epv_val, 2),
            "pvgo_intrinsic": round(pvgo_intr, 2),
            "intrinsic_composite": round(intr_comp, 2),
            "current_price": round(price, 2)
        }

    def run_monte_carlo_index(self, row: pd.Series, num_sims: int = 5000) -> dict:
        """
        Ejecuta 5.000 simulaciones estocásticas de Monte Carlo vectorizadas en NumPy con colas pesadas.
        Utiliza perturbaciones de Student-t (df=5) para capturar adecuadamente el riesgo de cola (fat tails)
        y la curtosis institucional en mercados financieros.
        Retorna percentiles P10, P25, P50, P75, P90, VaR 95%, VaR 99%, CVaR 95%, sesgo (skewness) y curtosis.
        """
        price = float(row.get("price", 100.0))
        fwd_pe = float(row.get("forward_pe", 18.0))
        pb = float(row.get("price_to_book", 2.5))
        category = row.get("category", "US Broad & Style")
        tier = row.get("growth_tier", "Medium")

        base_ke = float(row.get("cost_of_equity", self.rf_rate + 0.045))
        base_g_term = float(row.get("g_term", self.base_terminal_growth))

        growth_bonus = 0.025 if tier == "Hyper" else (0.015 if tier == "High" else (0.005 if tier == "Medium" else -0.003))
        implied_eps = price / fwd_pe
        base_mult_factor = 1.05

        # Perturbaciones estocásticas con distribución Student-t (df=5) para capturar fat tails
        np.random.seed(42)
        # Factor de escala para que la varianza sea exactamente sigma^2: scale = sigma * sqrt((df-2)/df)
        scale_t5 = np.sqrt(3.0 / 5.0)
        shock_ke = t.rvs(df=5, loc=0, scale=0.006 * scale_t5, size=num_sims)
        shock_g_term = t.rvs(df=5, loc=0, scale=0.004 * scale_t5, size=num_sims)
        shock_g_s1 = t.rvs(df=5, loc=0, scale=0.008 * scale_t5, size=num_sims)

        ke_sim = np.clip(base_ke + shock_ke, 0.055, 0.14)
        g_term_sim = np.minimum(base_g_term + shock_g_term, ke_sim - 0.025)
        g_s1_sim = g_term_sim + growth_bonus + 0.015 + shock_g_s1

        # 1. PE sim
        spread_pe_sim = np.maximum(ke_sim - g_term_sim, 0.032)
        fair_pe_sim = np.clip((1.0 / spread_pe_sim) * (base_mult_factor + growth_bonus * 6.0), 10.0, 34.0)
        pe_sim = implied_eps * fair_pe_sim

        # 2. DCF sim
        pv_cfs = np.zeros(num_sims)
        for t_yr in range(1, 6):
            pv_cfs += (implied_eps * 0.82 * ((1.0 + g_s1_sim) ** t_yr)) / ((1.0 + ke_sim) ** t_yr)
        terminal_eps = implied_eps * ((1.0 + g_s1_sim) ** 5)
        terminal_pe_sim = np.clip(base_mult_factor / spread_pe_sim, 11.0, 28.0)
        pv_tv = (terminal_eps * terminal_pe_sim) / ((1.0 + ke_sim) ** 5)
        dcf_sim = pv_cfs + pv_tv

        # 3. RI sim
        implied_roe = np.clip(pb / fwd_pe, 0.06, 0.35)
        book_value = price / np.maximum(pb, 0.5)
        just_pb_sim = np.clip(1.0 + ((implied_roe - ke_sim) / np.maximum(ke_sim - g_term_sim, 0.030)), 0.7, 10.0)
        ri_sim = book_value * just_pb_sim

        # Ponderación compuesta
        if category == "Tech & Thematic":
            comp_sim = 0.50 * dcf_sim + 0.35 * pe_sim + 0.15 * ri_sim
        elif category in ["Utilities & Real Assets", "US Sectors"]:
            comp_sim = 0.30 * dcf_sim + 0.30 * pe_sim + 0.40 * ri_sim
        else:
            comp_sim = 0.40 * dcf_sim + 0.40 * pe_sim + 0.20 * ri_sim

        comp_sim = np.maximum(comp_sim, price * 0.15)

        p10 = float(np.percentile(comp_sim, 10))
        p25 = float(np.percentile(comp_sim, 25))
        p50 = float(np.percentile(comp_sim, 50))
        p75 = float(np.percentile(comp_sim, 75))
        p90 = float(np.percentile(comp_sim, 90))
        sim_std = float(np.std(comp_sim))
        prob_undervalued = float((comp_sim > price).mean() * 100.0)

        # Value at Risk (VaR 95%, VaR 99%) y Conditional VaR (CVaR 95% / Expected Shortfall)
        p05 = float(np.percentile(comp_sim, 5))
        p01 = float(np.percentile(comp_sim, 1))
        var_95_pct = float(np.clip((price - p05) / price * 100.0, 0.0, 100.0))
        var_99_pct = float(np.clip((price - p01) / price * 100.0, 0.0, 100.0))
        tail_vals = comp_sim[comp_sim <= p05]
        cvar_val = float(np.mean(tail_vals)) if len(tail_vals) > 0 else p05
        cvar_95_pct = float(np.clip((price - cvar_val) / price * 100.0, 0.0, 100.0))

        sim_skew = float(round(float(skew(comp_sim)), 2))
        sim_kurt = float(round(float(kurtosis(comp_sim)), 2))

        return {
            "sim_values": comp_sim,
            "p10_bear": round(p10, 2),
            "p25": round(p25, 2),
            "p50_base": round(p50, 2),
            "p75": round(p75, 2),
            "p90_bull": round(p90, 2),
            "sim_std": round(sim_std, 2),
            "var_95_pct": round(var_95_pct, 1),
            "var_99_pct": round(var_99_pct, 1),
            "cvar_95_pct": round(cvar_95_pct, 1),
            "sim_skew": sim_skew,
            "sim_kurt": sim_kurt,
            "prob_undervalued_pct": round(prob_undervalued, 1),
            "current_price": round(price, 2)
        }

    MACRO_SCENARIOS = [
        {
            "name": "Shock Tipos (+150 bps) & Inflación",
            "narrative": "Subida de tipos de interés sin control inflacionario, compresión agresiva de múltiplos de valoración.",
            "d_rf": 0.015,
            "d_erp": 0.005,
            "d_eps": -0.05,
            "crp_mult": 1.10,
            "beta_mult": 1.05
        },
        {
            "name": "Recesión Severa (Hard Landing)",
            "narrative": "Contracción severa del PIB global, caída de beneficios del 22% y aversión extrema al riesgo.",
            "d_rf": -0.008,
            "d_erp": 0.020,
            "d_eps": -0.22,
            "crp_mult": 1.30,
            "beta_mult": 1.20
        },
        {
            "name": "Crisis Deuda Soberana / Spread EM",
            "narrative": "Ampliación de diferenciales crediticios, duplicación del riesgo país y fuga de capitales hacia refugios.",
            "d_rf": 0.005,
            "d_erp": 0.015,
            "d_eps": -0.12,
            "crp_mult": 2.00,
            "beta_mult": 1.15
        },
        {
            "name": "Aterrizaje Suave & Recorte Tipos (-100 bps)",
            "narrative": "Desinflación ordenada, bancos centrales recortan tipos y las primas de riesgo se comprimen.",
            "d_rf": -0.010,
            "d_erp": -0.003,
            "d_eps": 0.06,
            "crp_mult": 0.90,
            "beta_mult": 0.95
        },
        {
            "name": "Boom Productividad IA & Expansión Múltiplos",
            "narrative": "Crecimiento estructural impulsado por IA, expansión generalizada de beneficios corporativos y menor prima de riesgo.",
            "d_rf": -0.005,
            "d_erp": -0.005,
            "d_eps": 0.15,
            "crp_mult": 0.85,
            "beta_mult": 0.90
        }
    ]

    def _stress_single_asset(self, row: pd.Series, sc: dict) -> dict:
        """Calcula el impacto estresado de un escenario macro sobre un único activo."""
        price = float(row.get("price", 100.0))
        base_intr = float(row.get("intrinsic_value_composite", price))
        fwd_pe = float(row.get("forward_pe", 18.0))
        pb = float(row.get("price_to_book", 2.5))
        beta = float(row.get("beta", 1.0))
        crp = float(row.get("country_risk_premium", 0.0))
        tier = row.get("growth_tier", "Medium")
        cat = row.get("category", "US Broad & Style")

        base_eps = price / fwd_pe
        base_mult_factor = 1.05
        growth_bonus = 0.025 if tier == "Hyper" else (0.015 if tier == "High" else (0.005 if tier == "Medium" else -0.003))

        st_beta = min(max(beta * sc.get("beta_mult", 1.0), 0.2), 3.0)
        st_rf = self.rf_rate + sc["d_rf"]
        st_erp = min(max(self.target_erp + sc["d_erp"], 0.025), 0.09)
        st_ke = np.clip(st_rf + (st_beta * st_erp) + (crp * self.crp_multiplier * sc.get("crp_mult", 1.0)), 0.050, 0.175)
        st_g_term = np.minimum(max(self.base_terminal_growth + (sc["d_eps"] * 0.04), 0.010), st_ke - 0.022)
        st_eps = base_eps * (1.0 + sc["d_eps"])

        # Multiplo justo estresado
        spread_pe = np.maximum(st_ke - st_g_term, 0.028)
        st_fair_pe = np.clip((1.0 / spread_pe) * (base_mult_factor + growth_bonus * 5.0), 8.0, 32.0)
        val_pe = st_eps * st_fair_pe

        # DCF estresado
        st_g_s1 = st_g_term + growth_bonus + 0.010
        pv_flows = sum((st_eps * 0.82 * ((1.0 + st_g_s1) ** t)) / ((1.0 + st_ke) ** t) for t in range(1, 6))
        terminal_eps = st_eps * ((1.0 + st_g_s1) ** 5)
        terminal_pe = np.clip(base_mult_factor / spread_pe, 9.0, 26.0)
        pv_tv = (terminal_eps * terminal_pe) / ((1.0 + st_ke) ** 5)
        val_dcf = pv_flows + pv_tv

        # Residual Income estresado
        st_roe = np.clip((pb / fwd_pe) * (1.0 + sc["d_eps"]), 0.05, 0.35)
        st_bv = price / np.maximum(pb, 0.5)
        st_pb = np.clip(1.0 + ((st_roe - st_ke) / spread_pe), 0.5, 9.0)
        val_ri = st_bv * st_pb

        # Ponderación
        if cat == "Tech & Thematic":
            val_comp = 0.40 * val_dcf + 0.30 * val_pe + 0.15 * val_ri + 0.15 * (price * 0.035 / spread_pe)
        elif cat in ["Utilities & Real Assets", "US Sectors"]:
            val_comp = 0.20 * val_dcf + 0.25 * val_pe + 0.25 * val_ri + 0.30 * (price * 0.045 / spread_pe)
        else:
            val_comp = 0.30 * val_dcf + 0.30 * val_pe + 0.20 * val_ri + 0.20 * (price * 0.035 / spread_pe)

        val_comp = max(round(val_comp, 2), price * 0.10)
        ups = round(((val_comp - price) / price) * 100.0, 1)
        impact = round(((val_comp - base_intr) / max(base_intr, 1e-4)) * 100.0, 1)
        dd = round(min(0.0, impact), 1)

        return {
            "scenario": sc["name"],
            "narrative": sc["narrative"],
            "d_rf_bps": int(sc["d_rf"] * 10000),
            "d_erp_bps": int(sc["d_erp"] * 10000),
            "d_eps_pct": round(sc["d_eps"] * 100.0, 1),
            "stressed_ke": round(st_ke * 100.0, 2),
            "stressed_fair_pe": round(st_fair_pe, 1),
            "base_intrinsic": round(base_intr, 2),
            "stressed_intrinsic": round(val_comp, 2),
            "stressed_upside": ups,
            "impact_pct": impact,
            "drawdown_risk": dd
        }

    def run_macro_stress_test(self, df_or_row, scenario_name: str = None) -> pd.DataFrame:
        """
        Simulador de Stress Testing Macroeconómico institucional:
        Evalúa el impacto instantáneo (% cambio en Valor Intrínseco y Precio Objetivo) sobre un índice
        o sobre el universo completo de ~150 ETFs bajo 5 escenarios de choque global.
        """
        if isinstance(df_or_row, pd.Series) or isinstance(df_or_row, dict):
            # Modo un solo activo: evaluar todos los escenarios (o el especificado)
            scenarios = self.MACRO_SCENARIOS
            if scenario_name:
                scenarios = [s for s in scenarios if s["name"] == scenario_name] or scenarios
            results = [self._stress_single_asset(df_or_row, sc) for sc in scenarios]
            return pd.DataFrame(results)

        elif isinstance(df_or_row, pd.DataFrame):
            # Modo universo completo: evaluar el escenario seleccionado sobre todo el dataframe
            target_sc = self.MACRO_SCENARIOS[0]
            if scenario_name:
                for s in self.MACRO_SCENARIOS:
                    if s["name"] == scenario_name:
                        target_sc = s
                        break
            
            universe_results = []
            for _, r in df_or_row.iterrows():
                res = self._stress_single_asset(r, target_sc)
                universe_results.append({
                    "ticker": r.get("ticker", "N/A"),
                    "name": r.get("name", "N/A"),
                    "region": r.get("region", "Global"),
                    "category": r.get("category", "General"),
                    "price": float(r.get("price", 100.0)),
                    "base_intrinsic": res["base_intrinsic"],
                    "stressed_intrinsic": res["stressed_intrinsic"],
                    "impact_pct": res["impact_pct"],
                    "stressed_upside_pct": res["stressed_upside"]
                })
            return pd.DataFrame(universe_results)
        
        return pd.DataFrame()

    def stress_test_asset(self, row: pd.Series) -> pd.DataFrame:
        """Wrapper institucional de compatibilidad: ejecuta run_macro_stress_test."""
        return self.run_macro_stress_test(row)

    def compute_equity_duration_curve(self, row: pd.Series, bp_shifts: list = None) -> pd.DataFrame:
        """
        Calcula la curva de convexidad / duración de renta variable:
        Evalúa el impacto en el Valor Intrínseco ante desplazamientos paralelos en los tipos de interés
        desde -200 bps hasta +200 bps.
        """
        if bp_shifts is None:
            bp_shifts = [-200, -150, -100, -50, 0, 50, 100, 150, 200]
        
        price = float(row.get("price", 100.0))
        base_intr = float(row.get("intrinsic_value_composite", price))
        base_ke = float(row.get("cost_of_equity", self.rf_rate + 0.045))
        base_g = float(row.get("g_term", self.base_terminal_growth))
        fwd_pe = float(row.get("forward_pe", 18.0))
        pb = float(row.get("price_to_book", 2.5))
        tier = row.get("growth_tier", "Medium")
        cat = row.get("category", "US Broad & Style")
        growth_bonus = 0.025 if tier == "Hyper" else (0.015 if tier == "High" else (0.005 if tier == "Medium" else -0.003))
        implied_eps = price / fwd_pe
        base_mult_factor = 1.05

        results = []
        for bps in bp_shifts:
            d_rf = bps / 10000.0
            cur_ke = np.clip(base_ke + d_rf, 0.045, 0.16)
            cur_g = min(base_g, cur_ke - 0.020)
            spread = max(cur_ke - cur_g, 0.028)

            fair_pe = np.clip((1.0 / spread) * (base_mult_factor + growth_bonus * 5.5), 9.0, 35.0)
            val_pe = implied_eps * fair_pe

            cur_g_s1 = cur_g + growth_bonus + 0.015
            pv_flows = sum((implied_eps * 0.85 * ((1.0 + cur_g_s1) ** t)) / ((1.0 + cur_ke) ** t) for t in range(1, 6))
            terminal_eps = implied_eps * ((1.0 + cur_g_s1) ** 5)
            terminal_pe = np.clip(1.10 / spread, 10.0, 28.0)
            pv_tv = (terminal_eps * terminal_pe) / ((1.0 + cur_ke) ** 5)
            val_dcf = pv_flows + pv_tv

            implied_roe = np.clip(pb / fwd_pe, 0.06, 0.36)
            book_val = price / np.maximum(pb, 0.5)
            just_pb = np.clip(1.0 + ((implied_roe - cur_ke) / spread) * 1.18, 0.6, 10.0)
            val_ri = book_val * just_pb

            if cat == "Tech & Thematic":
                val_comp = 0.40 * val_dcf + 0.30 * val_pe + 0.15 * val_ri + 0.15 * (price * 0.035 / spread)
            elif cat in ["Utilities & Real Assets", "US Sectors"]:
                val_comp = 0.20 * val_dcf + 0.25 * val_pe + 0.25 * val_ri + 0.30 * (price * 0.045 / spread)
            else:
                val_comp = 0.30 * val_dcf + 0.30 * val_pe + 0.20 * val_ri + 0.20 * (price * 0.035 / spread)
            
            val_comp = max(round(val_comp, 2), price * 0.15)
            impact_pct = round(((val_comp - base_intr) / max(base_intr, 1e-4)) * 100.0, 2)

            results.append({
                "shift_bps": bps,
                "shift_pct": round(d_rf * 100.0, 2),
                "rf_shifted_pct": round((self.rf_rate + d_rf) * 100.0, 2),
                "stressed_ke_pct": round(cur_ke * 100.0, 2),
                "intrinsic_value": val_comp,
                "impact_pct": impact_pct
            })

        return pd.DataFrame(results)

    def compute_sensitivity_matrix(
        self,
        row: pd.Series,
        ke_shifts: list = None,
        g_shifts: list = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Calcula la matriz 2D de sensibilidad variando ke (-1.5% a +1.5%) y g (-1.0% a +1.0%).
        Retorna (matriz_valor_intrinseco, matriz_upside_pct).
        """
        if ke_shifts is None:
            ke_shifts = [-0.015, -0.010, -0.005, 0.000, 0.005, 0.010, 0.015]
        if g_shifts is None:
            g_shifts = [-0.010, -0.005, 0.000, 0.005, 0.010]

        price = float(row.get("price", 100.0))
        fwd_pe = float(row.get("forward_pe", 18.0))
        pb = float(row.get("price_to_book", 2.5))
        category = row.get("category", "US Broad & Style")
        tier = row.get("growth_tier", "Medium")

        base_ke = float(row.get("cost_of_equity", self.rf_rate + 0.045))
        base_g_term = float(row.get("g_term", self.base_terminal_growth))

        growth_bonus = 0.025 if tier == "Hyper" else (0.015 if tier == "High" else (0.005 if tier == "Medium" else -0.003))
        implied_eps = price / fwd_pe
        base_mult_factor = 1.05

        ke_labels = [f"{(base_ke + s)*100:.1f}% ({s*100:+.1f}%)" for s in ke_shifts]
        g_labels = [f"{(base_g_term + s)*100:.1f}% ({s*100:+.1f}%)" for s in g_shifts]

        val_mat = np.zeros((len(ke_shifts), len(g_shifts)))
        ups_mat = np.zeros((len(ke_shifts), len(g_shifts)))

        for i, ks in enumerate(ke_shifts):
            cur_ke = np.clip(base_ke + ks, 0.050, 0.15)
            for j, gs in enumerate(g_shifts):
                cur_g_term = min(base_g_term + gs, cur_ke - 0.020)
                cur_g_s1 = cur_g_term + growth_bonus + 0.015
                spread = max(cur_ke - cur_g_term, 0.030)

                # PE
                fair_pe = np.clip((1.0 / spread) * (base_mult_factor + growth_bonus * 6.0), 10.0, 34.0)
                val_pe = implied_eps * fair_pe

                # DCF
                pv_flows = 0.0
                for t in range(1, 6):
                    pv_flows += (implied_eps * 0.82 * ((1.0 + cur_g_s1) ** t)) / ((1.0 + cur_ke) ** t)
                terminal_eps = implied_eps * ((1.0 + cur_g_s1) ** 5)
                terminal_pe = np.clip(base_mult_factor / spread, 11.0, 28.0)
                pv_tv = (terminal_eps * terminal_pe) / ((1.0 + cur_ke) ** 5)
                val_dcf = pv_flows + pv_tv

                # RI
                implied_roe = np.clip(pb / fwd_pe, 0.06, 0.35)
                book_value = price / np.maximum(pb, 0.5)
                just_pb = np.clip(1.0 + ((implied_roe - cur_ke) / np.maximum(cur_ke - cur_g_term, 0.030)), 0.7, 10.0)
                val_ri = book_value * just_pb

                # Compuesto
                if category == "Tech & Thematic":
                    val_comp = 0.50 * val_dcf + 0.35 * val_pe + 0.15 * val_ri
                elif category in ["Utilities & Real Assets", "US Sectors"]:
                    val_comp = 0.30 * val_dcf + 0.30 * val_pe + 0.40 * val_ri
                else:
                    val_comp = 0.40 * val_dcf + 0.40 * val_pe + 0.20 * val_ri

                val_comp = max(val_comp, price * 0.15)
                ups = ((val_comp - price) / price) * 100.0

                val_mat[i, j] = round(val_comp, 2)
                ups_mat[i, j] = round(ups, 2)

        return pd.DataFrame(val_mat, index=ke_labels, columns=g_labels), pd.DataFrame(ups_mat, index=ke_labels, columns=g_labels)

    def get_football_field_data(self, row: pd.Series) -> dict:
        """
        Genera los rangos [Min, Base, Max] para el gráfico Football Field de valoración institucional:
        1. Rango 52 Semanas
        2. Pilar 1: Múltiplo Fair P/E Fundamental (±10%)
        3. Pilar 2: DCF H-Model 2-Etapas FCFE (±12%)
        4. Pilar 3: CAPE Beneficio Normalizado (±10%)
        5. Pilar 4: Residual Income P/B-ROE (±10%)
        6. Pilar 5: Total Shareholder Yield (±10%)
        7. Simulación Monte Carlo Estocástica (P10-P90)
        """
        price = float(row.get("price", 100.0))
        pe_val = float(row.get("intrinsic_pe", price))
        dcf_val = float(row.get("intrinsic_dcf", price))
        cape_val = float(row.get("intrinsic_cape", row.get("intrinsic_cape_norm", price)))
        ri_val = float(row.get("intrinsic_ri", price))
        yield_val = float(row.get("intrinsic_yield", price))
        sotp_val = float(row.get("intrinsic_sotp", price))
        cfroi_val = float(row.get("intrinsic_cfroi", price * 0.95))

        dd_high = abs(float(row.get("drawdown_from_high", -0.05)))
        mdd = abs(float(row.get("max_drawdown_1y", -0.10)))
        low_52w = round(price * max(1.0 - mdd, 0.5), 2)
        high_52w = round(price / max(1.0 - dd_high, 0.70), 2)

        p10 = float(row.get("p10_bear", price * 0.84))
        p50 = float(row.get("p50_base", price * 1.02))
        p90 = float(row.get("p90_bull", price * 1.24))

        bands = [
            {"method": "Rango 52 Semanas", "model": "Rango 52 Semanas", "min": low_52w, "base": price, "max": high_52w, "color": "#78909C"},
            {"method": "Pilar 1: Fair P/E Fundamental (±10%)", "model": "Pilar 1: Fair P/E Fundamental (±10%)", "min": round(pe_val * 0.90, 2), "base": round(pe_val, 2), "max": round(pe_val * 1.10, 2), "color": "#B388FF"},
            {"method": "Pilar 2: DCF 2-Etapas FCFE (±12%)", "model": "Pilar 2: DCF 2-Etapas FCFE (±12%)", "min": round(dcf_val * 0.88, 2), "base": round(dcf_val, 2), "max": round(dcf_val * 1.12, 2), "color": "#00E5FF"},
            {"method": "Pilar 3: Suma de Partes SOTP (±10%)", "model": "Pilar 3: Suma de Partes SOTP (±10%)", "min": round(sotp_val * 0.90, 2), "base": round(sotp_val, 2), "max": round(sotp_val * 1.10, 2), "color": "#00E5FF"},
            {"method": "Pilar 4: Mauboussin CFROI Proxy (±10%)", "model": "Pilar 4: Mauboussin CFROI Proxy (±10%)", "min": round(cfroi_val * 0.90, 2), "base": round(cfroi_val, 2), "max": round(cfroi_val * 1.10, 2), "color": "#00E676"},
            {"method": "Pilar 5: CAPE Beneficio Normalizado (±10%)", "model": "Pilar 5: CAPE Beneficio Normalizado (±10%)", "min": round(cape_val * 0.90, 2), "base": round(cape_val, 2), "max": round(cape_val * 1.10, 2), "color": "#FF2A6D"},
            {"method": "Pilar 6: Residual Income P/B-ROE (±10%)", "model": "Pilar 6: Residual Income P/B-ROE (±10%)", "min": round(ri_val * 0.90, 2), "base": round(ri_val, 2), "max": round(ri_val * 1.10, 2), "color": "#2979FF"},
            {"method": "Pilar 7: Total Shareholder Yield (±10%)", "model": "Pilar 7: Total Shareholder Yield (±10%)", "min": round(yield_val * 0.90, 2), "base": round(yield_val, 2), "max": round(yield_val * 1.10, 2), "color": "#FFC400"},
            {"method": "Monte Carlo Estocástico (P10-P90)", "model": "Monte Carlo Estocástico (P10-P90)", "min": round(p10, 2), "base": round(p50, 2), "max": round(p90, 2), "color": "#00E676"}
        ]
        return {
            "ticker": row.get("ticker", "N/A"),
            "current_price": price,
            "bands": bands
        }

    def get_simplified_pillars_data(self, row: pd.Series) -> dict:
        """
        Devuelve la descomposición del valor en los 3 Macro-Pilares Fundamentales:
        1. Capacidad de Beneficios & Múltiplos Justos (Fair P/E + Shiller CAPE + SOTP)
        2. Flujos Libres de Caja & Rendimiento al Accionista (DCF + Yield + CFROI)
        3. Creación de Valor Económico & Balance (Residual Income / Spread EVA)
        """
        price = float(row.get("price", 100.0))
        p_earn = float(row.get("pillar_earnings", row.get("intrinsic_pe", price)))
        p_cf = float(row.get("pillar_cashflows", row.get("intrinsic_dcf", price)))
        p_eva = float(row.get("pillar_economic_value", row.get("intrinsic_ri", price)))
        p_comp = float(row.get("intrinsic_value_composite", price))

        u_earn = float(row.get("pillar_earnings_upside", ((p_earn - price) / price) * 100.0))
        u_cf = float(row.get("pillar_cashflows_upside", ((p_cf - price) / price) * 100.0))
        u_eva = float(row.get("pillar_economic_upside", ((p_eva - price) / price) * 100.0))
        u_comp = float(row.get("upside_pct", ((p_comp - price) / price) * 100.0))

        return {
            "ticker": row.get("ticker", "N/A"),
            "current_price": price,
            "composite_value": p_comp,
            "composite_upside": u_comp,
            "pillars": [
                {
                    "name": "Beneficios & Múltiplos Justos",
                    "short_name": "Beneficios",
                    "value": p_earn,
                    "upside": u_earn,
                    "min": round(p_earn * 0.90, 2),
                    "max": round(p_earn * 1.10, 2),
                    "color": "#00E5FF",
                    "icon": "📈",
                    "concept": "Múltiplo P/E Estructural, Shiller CAPE y Valoración Sectorial SOTP"
                },
                {
                    "name": "Flujos de Caja & Rendimiento",
                    "short_name": "Flujos Libres",
                    "value": p_cf,
                    "upside": u_cf,
                    "min": round(p_cf * 0.88, 2),
                    "max": round(p_cf * 1.12, 2),
                    "color": "#00E676",
                    "icon": "💵",
                    "concept": "DCF 2-Etapas FCFE, Shareholder Yield y CFROI de Reversión"
                },
                {
                    "name": "Creación de Valor & Balance",
                    "short_name": "Creación de Valor",
                    "value": p_eva,
                    "upside": u_eva,
                    "min": round(p_eva * 0.90, 2),
                    "max": round(p_eva * 1.10, 2),
                    "color": "#FFC400",
                    "icon": "🛡️",
                    "concept": "Residual Income Edwards-Bell-Ohlson y Spread EVA (ROIC - ke)"
                }
            ],
            "diagnosis": {
                "valuation": str(row.get("diag_valuation", "Valoración equilibrada.")),
                "quality": str(row.get("diag_quality", "Fundamentales sólidos.")),
                "action": str(row.get("diag_action", "Consultar niveles operativos."))
            }
        }

    def optimize_index_portfolio(
        self,
        selected_df: pd.DataFrame,
        strategy: str = "Quant Black-Litterman (Valor + Calidad)",
        price_history_df: pd.DataFrame = None,
        num_simulations: int = 3000
    ) -> dict:
        """
        Optimizador de Carteras Cuantitativo (Markowitz / Black-Litterman / Risk Parity).
        Soporta 4 estrategias:
        1. 'Quant Black-Litterman (Valor + Calidad)'
        2. 'Max Sharpe (Markowitz)'
        3. 'Mínima Varianza / Bajo Riesgo de Cola'
        4. 'Risk Parity (Igual Contribución al Riesgo)'
        Genera la nube de 3.000 carteras para la Frontera Eficiente y el desglose de pesos.
        """
        n = len(selected_df)
        if n == 0:
            return {}

        tickers = selected_df["ticker"].tolist()
        if n == 1:
            row = selected_df.iloc[0]
            ret_pct = round(float(row.get("ret_1y", 0.10)) * 100.0, 2)
            vol_pct = round(float(row.get("volatility_1y", 0.16)) * 100.0, 2)
            sh_ratio = round(float(row.get("sharpe_1y", 0.60)), 2)
            return {
                "tickers": tickers,
                "weights": {tickers[0]: 1.0},
                "expected_return": round(ret_pct / 100.0, 4),
                "expected_return_pct": ret_pct,
                "volatility": round(vol_pct / 100.0, 4),
                "volatility_pct": vol_pct,
                "sharpe": sh_ratio,
                "sharpe_ratio": sh_ratio,
                "composite_upside_pct": round(float(row.get("upside_pct", 0.0)), 2),
                "dividend_yield_pct": round(float(row.get("dividend_yield", 0.02)) * 100.0, 2),
                "var_95_daily_pct": round(float(row.get("var_95_daily", -0.018)) * 100.0, 2),
                "sector_weights": json.loads(row.get("sector_weights_json", "{}")) if isinstance(row.get("sector_weights_json"), str) else {},
                "country_weights": json.loads(row.get("country_weights_json", "{}")) if isinstance(row.get("country_weights_json"), str) else {},
                "frontier_cloud": {"returns": [ret_pct], "volatilities": [vol_pct], "sharpes": [sh_ratio]},
                "simulated_portfolios": [{"ret": ret_pct, "vol": vol_pct, "sharpe": sh_ratio}],
                "hrp_linkage": [],
                "hrp_order": tickers,
                "optimal_point": {"ret": ret_pct, "vol": vol_pct, "sharpe": sh_ratio},
                "equal_weight": {"ret": ret_pct, "vol": vol_pct, "sharpe": sh_ratio},
                "benchmark_spy": {"ret": 13.5, "vol": 15.2, "sharpe": 0.88}
            }

        # 1. Matriz de Covarianza y Retornos Esperados
        vols = selected_df["volatility_1y"].to_numpy(dtype=float)
        ret_1y = selected_df["ret_1y"].to_numpy(dtype=float)
        upsides = selected_df["upside_pct"].to_numpy(dtype=float)
        excess_roe = (selected_df["implied_roe"] - selected_df["cost_of_equity"]).to_numpy(dtype=float)
        cvars = np.abs(selected_df["cvar_95_daily"].to_numpy(dtype=float)) if "cvar_95_daily" in selected_df.columns else np.full(n, 0.025)

        cov_matrix = None
        if price_history_df is not None and not price_history_df.empty:
            try:
                sub_h = price_history_df[price_history_df["ticker"].isin(tickers)]
                if len(sub_h) > 50:
                    piv = sub_h.pivot(index="date", columns="ticker", values="close").pct_change().dropna()
                    avail = [t for t in tickers if t in piv.columns]
                    if len(avail) == n:
                        cov_matrix = piv[tickers].cov().to_numpy() * 252.0
            except Exception:
                cov_matrix = None

        if cov_matrix is None or cov_matrix.shape != (n, n):
            corr = np.full((n, n), 0.55)
            np.fill_diagonal(corr, 1.0)
            cov_matrix = np.outer(vols, vols) * corr

        # Asegurar semidefinida positiva
        cov_matrix = (cov_matrix + cov_matrix.T) / 2.0
        cov_matrix += np.eye(n) * 1e-5

        # Retornos base
        mu_markowitz = ret_1y.copy()

        # Vector de vistas Black-Litterman
        betas = selected_df["beta"].to_numpy(dtype=float) if "beta" in selected_df.columns else np.ones(n)
        pi_eq = self.rf_rate + (betas * self.target_erp)
        views_shift = (0.25 * (upsides / 100.0)) + (0.35 * excess_roe)
        mu_bl = pi_eq + views_shift

        # Seleccionar vector según estrategia
        if "Black-Litterman" in strategy:
            mu_opt = mu_bl
        else:
            mu_opt = mu_markowitz

        # 2. Optimización Numérica (HRP o SLSQP)
        rf = self.rf_rate
        hrp_linkage = None
        hrp_order = None

        if "Hierarchical" in strategy or "HRP" in strategy:
            w_opt, Z_mat, sort_ix = get_hrp_weights(cov_matrix)
            hrp_linkage = Z_mat
            hrp_order = sort_ix
        else:
            w0 = np.full(n, 1.0 / n)
            bounds = tuple((0.02, min(0.45, max(0.20, 2.5 / n))) for _ in range(n))
            constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

            def obj_max_sharpe(w):
                p_ret = np.dot(w, mu_opt)
                p_vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
                return -(p_ret - rf) / max(p_vol, 0.01)

            def obj_min_cvar(w):
                p_vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
                p_cvar = np.dot(w, cvars)
                return (p_cvar * 1.75) + (p_vol * 1.15)

            def obj_min_var(w):
                p_vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
                p_cvar = np.dot(w, cvars)
                return p_vol + 0.15 * p_cvar

            def obj_risk_parity(w):
                p_vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
                marginal_contrib = np.dot(cov_matrix, w) / max(p_vol, 1e-4)
                risk_contrib = w * marginal_contrib
                target = p_vol / n
                return np.sum((risk_contrib - target) ** 2)

            if "CVaR" in strategy or "Cola" in strategy:
                objective = obj_min_cvar
            elif "Mínima Varianza" in strategy:
                objective = obj_min_var
            elif "Risk Parity" in strategy:
                objective = obj_risk_parity
            else:
                objective = obj_max_sharpe

            try:
                res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 200})
                if res.success and np.all(res.x >= 0):
                    w_opt = res.x / np.sum(res.x)
                else:
                    w_opt = w0
            except Exception:
                w_opt = w0

        # 3. Métricas de Cartera Óptima
        p_ret = float(np.dot(w_opt, mu_opt))
        p_vol = float(np.sqrt(np.dot(w_opt.T, np.dot(cov_matrix, w_opt))))
        p_sharpe = float((p_ret - rf) / max(p_vol, 0.01))
        p_upside = float(np.dot(w_opt, upsides))
        p_div = float(np.dot(w_opt, selected_df["dividend_yield"].to_numpy(dtype=float)))
        p_var95 = float(np.dot(w_opt, selected_df["var_95_daily"].to_numpy(dtype=float))) if "var_95_daily" in selected_df.columns else -0.018

        # Cartera Equiponderada (Benchmark Interno)
        eq_w = np.full(n, 1.0 / n)
        eq_ret = float(np.dot(eq_w, mu_opt))
        eq_vol = float(np.sqrt(np.dot(eq_w.T, np.dot(cov_matrix, eq_w))))
        eq_sharpe = float((eq_ret - rf) / max(eq_vol, 0.01))

        # 4. Nube de 3.000 Carteras para la Frontera Eficiente
        np.random.seed(42)
        rand_weights = np.random.dirichlet(np.ones(n), size=num_simulations)
        sim_rets = np.dot(rand_weights, mu_opt) * 100.0
        sim_vols = np.sqrt(np.einsum('ij,jk,ik->i', rand_weights, cov_matrix, rand_weights)) * 100.0
        sim_sharpes = (sim_rets - (rf * 100.0)) / np.maximum(sim_vols, 0.1)

        sim_ports = [
            {"ret": float(r), "vol": float(v), "sharpe": float(s)}
            for r, v, s in zip(sim_rets.round(2), sim_vols.round(2), sim_sharpes.round(2))
        ]

        # 5. Agregación de Exposición Sectorial y Geográfica
        agg_sectors = {}
        agg_countries = {}
        for idx_asset, (_, r) in enumerate(selected_df.iterrows()):
            w_i = float(w_opt[idx_asset])
            # Sectores
            try:
                s_dict = json.loads(r.get("sector_weights_json", "{}")) if isinstance(r.get("sector_weights_json"), str) else r.get("sector_weights_json", {})
                for s_k, s_v in s_dict.items():
                    s_name = s_k.title()
                    agg_sectors[s_name] = agg_sectors.get(s_name, 0.0) + (float(s_v) * w_i)
            except Exception:
                pass
            # Países
            try:
                c_dict = json.loads(r.get("country_weights_json", "{}")) if isinstance(r.get("country_weights_json"), str) else r.get("country_weights_json", {})
                for c_k, c_v in c_dict.items():
                    c_name = c_k.title()
                    agg_countries[c_name] = agg_countries.get(c_name, 0.0) + (float(c_v) * w_i)
            except Exception:
                pass

        # Limpiar y ordenar
        agg_sectors = {k: round(v, 2) for k, v in sorted(agg_sectors.items(), key=lambda x: x[1], reverse=True) if v >= 0.5}
        agg_countries = {k: round(v, 2) for k, v in sorted(agg_countries.items(), key=lambda x: x[1], reverse=True) if v >= 0.5}

        return {
            "tickers": tickers,
            "weights": {t: round(float(w), 4) for t, w in zip(tickers, w_opt)},
            "expected_return": round(p_ret, 4),
            "expected_return_pct": round(p_ret * 100.0, 2),
            "volatility": round(p_vol, 4),
            "volatility_pct": round(p_vol * 100.0, 2),
            "sharpe": round(p_sharpe, 2),
            "sharpe_ratio": round(p_sharpe, 2),
            "composite_upside_pct": round(p_upside, 2),
            "dividend_yield_pct": round(p_div * 100.0, 2),
            "var_95_daily_pct": round(p_var95 * 100.0, 2),
            "sector_weights": agg_sectors,
            "country_weights": agg_countries,
            "frontier_cloud": {
                "returns": sim_rets.round(2).tolist(),
                "volatilities": sim_vols.round(2).tolist(),
                "sharpes": sim_sharpes.round(2).tolist()
            },
            "simulated_portfolios": sim_ports,
            "hrp_linkage": hrp_linkage.tolist() if hrp_linkage is not None else [],
            "hrp_order": [tickers[i] for i in hrp_order] if hrp_order is not None else tickers,
            "optimal_point": {
                "ret": round(p_ret * 100.0, 2),
                "vol": round(p_vol * 100.0, 2),
                "sharpe": round(p_sharpe, 2)
            },
            "equal_weight": {
                "ret": round(eq_ret * 100.0, 2),
                "vol": round(eq_vol * 100.0, 2),
                "sharpe": round(eq_sharpe, 2)
            },
            "benchmark_spy": {
                "ret": 13.5,
                "vol": 15.2,
                "sharpe": 0.88
            }
        }

    def compute_portfolio_xray(self, selected_df: pd.DataFrame, weights: dict) -> dict:
        """
        Motor de Rayos-X y Solapamiento de Cartera (Look-Through Institucional):
        1. Matriz de Solapamiento (% Overlap) entre cada par de ETFs basada en empresas y sectores comunes.
        2. Look-Through Top 15 Empresas Subyacentes: suma ponderada del peso real de cada compañía
           (NVDA, MSFT, AAPL, AMZN, GOOGL, etc.) a través de todos los ETFs.
        3. Atribución multinivel para Diagrama Sankey: Cartera -> ETFs -> Sectores.
        """
        tickers = selected_df["ticker"].tolist()
        n = len(tickers)
        if n == 0:
            return {"top_companies": [], "overlap_df": pd.DataFrame(), "sankey_data": {}}

        # Normalizar pesos
        tot_w = sum(weights.get(t, 0.0) for t in tickers)
        norm_w = {t: (weights.get(t, 0.0) / tot_w if tot_w > 0 else 1.0 / n) for t in tickers}

        # 1. Look-Through Top Companies
        company_weights = {}
        etf_holdings_map = {}
        etf_sectors_map = {}

        for _, row in selected_df.iterrows():
            sym_etf = row["ticker"]
            w_etf = norm_w.get(sym_etf, 0.0)
            
            # Holdings
            try:
                raw_h = row.get("top_holdings_json", "[]")
                h_list = json.loads(raw_h) if isinstance(raw_h, str) else (raw_h or [])
            except Exception:
                h_list = []
            etf_holdings_map[sym_etf] = {item.get("symbol", "N/A"): float(item.get("weight_pct", 0.0)) for item in h_list}

            for item in h_list:
                s_c = item.get("symbol", "N/A")
                n_c = item.get("name", s_c)
                w_c = float(item.get("weight_pct", 0.0))
                contrib = (w_c * w_etf)
                if s_c not in company_weights:
                    company_weights[s_c] = {"symbol": s_c, "name": n_c, "weight_pct": 0.0, "etfs": []}
                company_weights[s_c]["weight_pct"] += contrib
                if w_etf > 0.01:
                    company_weights[s_c]["etfs"].append(f"{sym_etf} ({w_c:.1f}%)")

            # Sectores
            try:
                raw_s = row.get("sector_weights_json", "{}")
                s_dict = json.loads(raw_s) if isinstance(raw_s, str) else (raw_s or {})
            except Exception:
                s_dict = {}
            etf_sectors_map[sym_etf] = {str(k).lower(): float(v) for k, v in s_dict.items()}

        top_companies = sorted(company_weights.values(), key=lambda x: x["weight_pct"], reverse=True)[:15]
        for c in top_companies:
            c["weight_pct"] = round(c["weight_pct"], 2)

        # 2. Overlap Matrix (n x n)
        overlap_matrix = np.zeros((n, n))
        for i, t1 in enumerate(tickers):
            for j, t2 in enumerate(tickers):
                if i == j:
                    overlap_matrix[i, j] = 100.0
                elif i < j:
                    h1 = etf_holdings_map.get(t1, {})
                    h2 = etf_holdings_map.get(t2, {})
                    common_syms = set(h1.keys()) & set(h2.keys())
                    o_hold = sum(min(h1[s], h2[s]) for s in common_syms)

                    s1 = etf_sectors_map.get(t1, {})
                    s2 = etf_sectors_map.get(t2, {})
                    common_secs = set(s1.keys()) & set(s2.keys())
                    o_sec = sum(min(s1[s], s2[s]) for s in common_secs)

                    # Solapamiento ponderado institucional
                    val_overlap = min(100.0, max(o_hold * 1.6, o_sec * 0.75))
                    overlap_matrix[i, j] = round(val_overlap, 1)
                    overlap_matrix[j, i] = round(val_overlap, 1)

        overlap_df = pd.DataFrame(overlap_matrix, index=tickers, columns=tickers)

        # 3. Sankey Data: Cartera -> ETFs -> Sectores
        labels = ["Cartera Institucional"]
        source_idx = []
        target_idx = []
        values = []
        colors = []

        # Agregar ETFs como nodos
        etf_node_start = len(labels)
        for t in tickers:
            labels.append(t)
            source_idx.append(0)
            target_idx.append(len(labels) - 1)
            values.append(round(norm_w.get(t, 0.0) * 100.0, 1))
            colors.append("rgba(0, 229, 255, 0.4)")

        # Agregar Sectores consolidados
        all_sectors = set()
        for t, s_map in etf_sectors_map.items():
            for s_name in s_map.keys():
                all_sectors.add(s_name.replace("_", " ").title())
        sorted_sectors = sorted(list(all_sectors))

        sec_idx_map = {}
        for s_name in sorted_sectors:
            sec_idx_map[s_name] = len(labels)
            labels.append(s_name)

        for i, t in enumerate(tickers):
            etf_idx = etf_node_start + i
            w_etf = norm_w.get(t, 0.0)
            s_map = etf_sectors_map.get(t, {})
            for s_k, s_val in s_map.items():
                s_name = s_k.replace("_", " ").title()
                flow_val = round((s_val * w_etf), 2)
                if flow_val >= 0.5 and s_name in sec_idx_map:
                    source_idx.append(etf_idx)
                    target_idx.append(sec_idx_map[s_name])
                    values.append(flow_val)
                    colors.append("rgba(179, 136, 255, 0.35)")

        sankey_data = {
            "labels": labels,
            "sources": source_idx,
            "targets": target_idx,
            "values": values,
            "colors": colors
        }

        return {
            "top_companies": top_companies,
            "overlap_df": overlap_df,
            "sankey_data": sankey_data
        }

    def calculate_order_sheet(
        self,
        selected_df: pd.DataFrame,
        weights: dict,
        total_capital: float = 50000.0,
        currency: str = "EUR",
        eur_usd: float = 1.085
    ) -> dict:
        """
        Genera la Hoja de Órdenes Real y Práctica de Ejecución en Broker (Desk Order Sheet):
        - Soporta Moneda Base (EUR o USD) con paridad automática.
        - Calcula número exacto de participaciones enteras (floor).
        - Importe asignado vs invertido real y remanente de liquidez en efectivo.
        - Riesgo máximo asumido por Stop-Loss en €/$.
        - Beneficio potencial a Valor Intrínseco en €/$.
        - Dividendo anual estimado en efectivo en €/$.
        """
        if selected_df is None or selected_df.empty:
            return {"orders_df": pd.DataFrame(), "summary": {}}

        currency_sym = "€" if currency == "EUR" else "$"
        rate_conv = eur_usd if (currency == "EUR" and eur_usd > 0) else 1.0

        tickers = selected_df["ticker"].tolist()
        tot_w = sum(weights.get(t, 0.0) for t in tickers)
        norm_w = {t: (weights.get(t, 0.0) / tot_w if tot_w > 0 else 1.0 / len(tickers)) for t in tickers}

        rows = []
        total_invested_local = 0.0
        total_stop_loss_risk_local = 0.0
        total_upside_potential_local = 0.0
        total_annual_div_cash_local = 0.0

        for _, r in selected_df.iterrows():
            sym = r["ticker"]
            name = r.get("name", sym)
            w_i = norm_w.get(sym, 0.0)
            if w_i <= 0.001:
                continue

            # Precios convertidos a la moneda seleccionada
            price_usd = float(r.get("price", 100.0))
            price_local = round(price_usd / rate_conv, 2)

            stop_usd = float(r.get("stop_loss_level", price_usd * 0.94))
            stop_local = round(stop_usd / rate_conv, 2)

            target_usd = float(r.get("target_price_12m", r.get("intrinsic_value_composite", price_usd * 1.05)))
            target_local = round(target_usd / rate_conv, 2)

            div_yield = float(r.get("dividend_yield", 0.02))
            verdict = r.get("actionable_verdict", "🟡 MANTENER")

            # Asignación de capital y participaciones
            allocated_capital = total_capital * w_i
            shares = int(np.floor(allocated_capital / max(price_local, 0.01)))
            if shares < 1 and allocated_capital >= price_local * 0.5:
                shares = 1

            invested_local = round(shares * price_local, 2)
            stop_risk_local = round(max(0.0, (price_local - stop_local) * shares), 2)
            upside_cash_local = round((target_local - price_local) * shares, 2)
            div_cash_local = round(invested_local * div_yield, 2)

            rr_ratio = round(max(0.0, target_local - price_local) / max(price_local - stop_local, 0.10), 2)

            rows.append({
                "ticker": sym,
                "name": name,
                "verdict": verdict,
                "eu_accessible": bool(r.get("eu_accessible", True)),
                "ucits_equivalent": str(r.get("ucits_equivalent", "")),
                "target_weight_pct": round(w_i * 100.0, 1),
                "price_local": price_local,
                "shares_to_buy": shares,
                "invested_local": invested_local,
                "stop_loss_level": stop_local,
                "max_stop_risk_local": stop_risk_local,
                "target_price_12m": target_local,
                "upside_potential_cash_local": upside_cash_local,
                "annual_div_cash_local": div_cash_local,
                "risk_reward_ratio": rr_ratio,
                "currency": currency,
                "currency_sym": currency_sym
            })

            total_invested_local += invested_local
            total_stop_loss_risk_local += stop_risk_local
            total_upside_potential_local += upside_cash_local
            total_annual_div_cash_local += div_cash_local

        orders_df = pd.DataFrame(rows)
        cash_reserve_local = round(max(0.0, total_capital - total_invested_local), 2)
        portfolio_div_yield_pct = round((total_annual_div_cash_local / max(total_invested_local, 1.0)) * 100.0, 2)
        portfolio_rr_ratio = round(max(0.0, total_upside_potential_local) / max(total_stop_loss_risk_local, 1.0), 2)

        summary = {
            "total_capital": total_capital,
            "total_invested": round(total_invested_local, 2),
            "cash_reserve": cash_reserve_local,
            "cash_reserve_pct": round((cash_reserve_local / max(total_capital, 1.0)) * 100.0, 1),
            "total_stop_risk": round(total_stop_loss_risk_local, 2),
            "total_stop_risk_pct": round((total_stop_loss_risk_local / max(total_capital, 1.0)) * 100.0, 2),
            "total_upside_cash": round(total_upside_potential_local, 2),
            "total_upside_pct": round((total_upside_potential_local / max(total_invested_local, 1.0)) * 100.0, 2),
            "portfolio_upside_pct": round((total_upside_potential_local / max(total_invested_local, 1.0)) * 100.0, 2),
            "total_annual_div_cash": round(total_annual_div_cash_local, 2),
            "portfolio_div_yield_pct": portfolio_div_yield_pct,
            "portfolio_risk_reward_ratio": portfolio_rr_ratio,
            "currency": currency,
            "currency_sym": currency_sym,
            "eur_usd_rate": rate_conv
        }

        return {"orders_df": orders_df, "summary": summary}

    def compute_custom_what_if(
        self,
        row: pd.Series,
        custom_eps_growth: float = 0.05,
        custom_target_pe: float = 20.0,
        custom_ke: float = 0.085
    ) -> dict:
        """
        Simulador 'What-If' interactivo:
        Recalcula al instante la valoración intrínseca de un índice con los supuestos definidos por el usuario.
        """
        price = float(row.get("price", 100.0))
        fwd_pe = float(row.get("forward_pe", 18.0))
        base_eps = price / max(fwd_pe, 1.0)
        pb = float(row.get("price_to_book", 2.5))
        bv = price / max(pb, 0.5)

        # 1. Custom PE Value con crecimiento de EPS
        custom_pe_val = (base_eps * (1.0 + custom_eps_growth)) * custom_target_pe

        # 2. Custom DCF con ke y crecimiento personalizado
        g_custom_term = min(self.base_terminal_growth, custom_ke - 0.015)
        cf1 = base_eps * 0.82 * (1.0 + custom_eps_growth)
        custom_dcf_val = cf1 / max(custom_ke - g_custom_term, 0.02)

        # 3. Custom Residual Income
        custom_roe = (base_eps * (1.0 + custom_eps_growth)) / max(bv, 0.5)
        custom_ri_val = bv + (bv * max(custom_roe - custom_ke, -0.05)) / max(custom_ke - g_custom_term, 0.02)

        # Valor Intrínseco Personalizado (Ponderado: 45% PE, 35% DCF, 20% RI)
        custom_intrinsic = round(float(custom_pe_val * 0.45 + custom_dcf_val * 0.35 + custom_ri_val * 0.20), 2)
        custom_upside_pct = round(float(((custom_intrinsic - price) / price) * 100.0), 2)

        base_intrinsic = float(row.get("intrinsic_value_composite", price))
        delta_vs_base = round(custom_intrinsic - base_intrinsic, 2)
        delta_pct = round(float(((custom_intrinsic - base_intrinsic) / max(base_intrinsic, 1.0)) * 100.0), 2)

        return {
            "custom_intrinsic": custom_intrinsic,
            "custom_upside_pct": custom_upside_pct,
            "custom_pe_val": round(custom_pe_val, 2),
            "custom_dcf_val": round(custom_dcf_val, 2),
            "custom_ri_val": round(custom_ri_val, 2),
            "base_intrinsic": round(base_intrinsic, 2),
            "delta_vs_base": delta_vs_base,
            "delta_pct": delta_pct
        }

    def calculate_3_tranche_plan(
        self,
        row: pd.Series,
        capital: float = 10000.0,
        currency_rate: float = 1.0,
        currency_sym: str = "€"
    ) -> dict:
        """
        Planificador de Ejecución por Tramos (3-Tranche DCA Entry Plan):
        - Tramo 1 (40% - Entrada Inicial / Momentum): Precio Actual o leve pullback (-0.5%)
        - Tramo 2 (35% - Soporte Táctico SMA50 / 1 ATR): Precio SMA50 o retroceso táctico
        - Tramo 3 (25% - Banda Máximo Valor / Soporte 1Y): Soporte anual o suelo 52W
        """
        price = float(row.get("price", 100.0))
        p_loc = price / currency_rate
        target = float(row.get("target_price_12m", row.get("intrinsic_value_composite", price)))
        target_loc = target / currency_rate
        stop = float(row.get("stop_loss_level", row.get("chandelier_stop_long", price * 0.90)))
        stop_loc = stop / currency_rate
        div_yield = float(row.get("dividend_yield", 0.015))

        # Tramo 1 (40%): Entrada inicial
        t1_p_loc = round(p_loc * 0.995, 2)
        t1_cap = capital * 0.40
        t1_shares = max(1, int(np.floor(t1_cap / max(t1_p_loc, 0.01))))
        t1_invested = round(t1_shares * t1_p_loc, 2)

        # Tramo 2 (35%): Soporte táctico
        sma50 = float(row.get("sma_50", price * 0.97)) / currency_rate
        atr_p = float(row.get("atr_14_pct", 1.85)) / 100.0
        t2_p_loc = round(min(p_loc * (1.0 - max(atr_p, 0.02)), max(sma50, p_loc * 0.93)), 2)
        t2_cap = capital * 0.35
        t2_shares = max(1, int(np.floor(t2_cap / max(t2_p_loc, 0.01))))
        t2_invested = round(t2_shares * t2_p_loc, 2)

        # Tramo 3 (25%): Banda de valor profundo
        sup1y = float(row.get("support_level_1y", price * 0.90)) / currency_rate
        low52 = float(row.get("low_52w", price * 0.88)) / currency_rate
        t3_p_loc = round(max(min(sup1y, p_loc * 0.92), low52, p_loc * 0.85), 2)
        t3_cap = capital * 0.25
        t3_shares = max(1, int(np.floor(t3_cap / max(t3_p_loc, 0.01))))
        t3_invested = round(t3_shares * t3_p_loc, 2)

        total_invested = round(t1_invested + t2_invested + t3_invested, 2)
        total_shares = t1_shares + t2_shares + t3_shares
        avg_entry_price = round(total_invested / max(total_shares, 1), 2)
        cash_reserve = round(max(0.0, capital - total_invested), 2)

        stop_dist = max(p_loc * 0.05, abs(avg_entry_price - stop_loc))
        target_dist = max(p_loc * 0.08, abs(target_loc - avg_entry_price))
        max_stop_risk = round(stop_dist * total_shares, 2)
        target_gain = round(target_dist * total_shares, 2)
        rr_ratio = round(target_dist / max(stop_dist, 0.10), 2)
        annual_div_cash = round(total_invested * div_yield, 2)

        tranches_df = pd.DataFrame([
            {
                "Tramo": "Tramo 1 (Inicial / Momentum)",
                "Ponderación": "40%",
                "Nivel Precio": f"{t1_p_loc:,.2f} {currency_sym}",
                "Títulos": t1_shares,
                "Importe": f"{t1_invested:,.2f} {currency_sym}",
                "Gatillo Operativo": "Precio actual o retroceso -0.5%"
            },
            {
                "Tramo": "Tramo 2 (Soporte Táctico)",
                "Ponderación": "35%",
                "Nivel Precio": f"{t2_p_loc:,.2f} {currency_sym}",
                "Títulos": t2_shares,
                "Importe": f"{t2_invested:,.2f} {currency_sym}",
                "Gatillo Operativo": "Pullback a SMA50 / 1 ATR"
            },
            {
                "Tramo": "Tramo 3 (Banda de Máximo Valor)",
                "Ponderación": "25%",
                "Nivel Precio": f"{t3_p_loc:,.2f} {currency_sym}",
                "Títulos": t3_shares,
                "Importe": f"{t3_invested:,.2f} {currency_sym}",
                "Gatillo Operativo": "Soporte percentil 15 o suelo anual"
            }
        ])

        return {
            "tranches_df": tranches_df,
            "summary": {
                "total_capital": capital,
                "total_invested": total_invested,
                "total_shares": total_shares,
                "avg_entry_price": avg_entry_price,
                "cash_reserve": cash_reserve,
                "stop_loss_level": stop_loc,
                "max_stop_risk": max_stop_risk,
                "target_price_12m": target_loc,
                "target_gain": target_gain,
                "risk_reward_ratio": rr_ratio,
                "annual_div_cash": annual_div_cash,
                "dividend_yield_pct": round(div_yield * 100.0, 2),
                "currency_sym": currency_sym
            }
        }

    def project_wealth_compounding(
        self,
        capital: float,
        row: pd.Series,
        years: int = 10
    ) -> pd.DataFrame:
        """
        Proyección Patrimonial a 10 Años con reinversión de dividendos:
        - Escenario Bear (P10): Bajo crecimiento y compresión de múltiplos.
        - Escenario Base: Crecimiento fundamental de EPS + reinversión de dividendos.
        - Escenario Bull (P90): Alto crecimiento y expansión de múltiplos.
        """
        div_yield = float(row.get("dividend_yield", 0.018))
        g_s1 = float(row.get("g_stage1", 0.035))
        upside_pct = float(row.get("upside_pct", 5.0)) / 100.0

        r_base = max(0.03, min(0.14, (upside_pct / 3.0) + g_s1 + div_yield))
        r_bear = max(-0.02, r_base * 0.45 - 0.02)
        r_bull = min(0.24, r_base * 1.55 + 0.03)

        rows = []
        cum_div_base = 0.0
        curr_base = capital
        curr_bear = capital
        curr_bull = capital

        for yr in range(1, years + 1):
            curr_bear = curr_bear * (1.0 + r_bear)
            div_yr = curr_base * div_yield
            cum_div_base += div_yr
            curr_base = curr_base * (1.0 + r_base)
            curr_bull = curr_bull * (1.0 + r_bull)

            rows.append({
                "Año": f"Año {yr}",
                "Año_Num": yr,
                "Escenario Bear (P10)": round(curr_bear, 2),
                "Escenario Base": round(curr_base, 2),
                "Escenario Bull (P90)": round(curr_bull, 2),
                "Dividendos Acumulados": round(cum_div_base, 2)
            })

        return pd.DataFrame(rows)

    def calculate_monthly_dividend_calendar(
        self,
        orders_df: pd.DataFrame,
        currency_sym: str = "€"
    ) -> pd.DataFrame:
        """
        Calcula el flujo de caja mensual estimado de dividendos (Enero a Diciembre)
        distribuyendo el dividendo anual de cada ETF según sus meses de pago institucionales (payout_months).
        """
        month_names = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
        month_cash = {m: 0.0 for m in range(1, 13)}
        month_etfs = {m: [] for m in range(1, 13)}

        if orders_df is not None and not orders_df.empty:
            try:
                from universe import ETF_UNIVERSE
            except ImportError:
                try:
                    from global_index_valuation.universe import ETF_UNIVERSE
                except ImportError:
                    ETF_UNIVERSE = {}

            for _, row in orders_df.iterrows():
                sym = str(row.get("ticker", ""))
                annual_cash = float(row.get("annual_div_cash_local", 0.0))
                if annual_cash <= 0.001:
                    continue

                p_months = [3, 6, 9, 12]
                if sym in ETF_UNIVERSE:
                    p_months = ETF_UNIVERSE[sym].get("payout_months", [3, 6, 9, 12])
                
                p_count = max(len(p_months), 1)
                cash_per_payout = annual_cash / p_count

                for m in p_months:
                    if 1 <= m <= 12:
                        month_cash[m] += cash_per_payout
                        month_etfs[m].append(f"{sym} ({cash_per_payout:.1f} {currency_sym})")

        rows = []
        for m in range(1, 13):
            c_val = round(month_cash[m], 2)
            etfs_str = ", ".join(month_etfs[m]) if month_etfs[m] else "—"
            rows.append({
                "Mes": month_names[m - 1],
                "month_name": month_names[m - 1],
                "Mes_Num": m,
                "month_num": m,
                "Dividendo_Efectivo": c_val,
                "dividend_cash": c_val,
                "Etfs_Pagadores": etfs_str,
                "paying_tickers": etfs_str,
                "Dividendo_Formateado": f"{c_val:,.2f} {currency_sym}"
            })

        return pd.DataFrame(rows)

    def apply_ucits_10_5_40_capping(
        self,
        weights: dict[str, float],
        max_single_cap: float = 0.18,
        max_group_cap: float = 0.40,
        group_threshold: float = 0.05,
        max_iterations: int = 50
    ) -> dict:
        """
        Aplica el algoritmo de limitacion y diversificacion regulatoria UCITS / MFIA
        (Directiva Europea UCITS y Normas Tecnicas de BME, Castellanos 2015):
        - Limite individual: Ningun activo puede superar max_single_cap (18% para indices capped BME, o 10% general).
        - Regla 10/5/40: La suma de los activos que superan group_threshold (5%) no puede exceder max_group_cap (40%).
        - Algoritmo de redistribucion iterativa del exceso sobre los activos no limitados.
        """
        if not weights:
            return {
                "capped_weights": {},
                "is_compliant": True,
                "group_sum_above_threshold": 0.0,
                "max_weight": 0.0,
                "capped_assets": [],
                "audit_steps": []
            }

        total_init = sum(weights.values())
        if total_init <= 0:
            return {"capped_weights": weights, "is_compliant": False}

        w = {k: float(v) / total_init for k, v in weights.items()}
        n_assets = len(w)
        audit_steps = []
        capped_assets = set()

        eff_max_single = max(max_single_cap, 1.0 / max(n_assets, 1))

        # Paso 1: Limitar activos individuales que superan el maximo individual
        for _ in range(max_iterations):
            exceeding = {k: v for k, v in w.items() if v > eff_max_single + 1e-6 and k not in capped_assets}
            if not exceeding:
                break
            for k in exceeding:
                capped_assets.add(k)
                w[k] = eff_max_single

            sum_capped = sum(w[k] for k in capped_assets)
            remaining_mass = max(0.0, 1.0 - sum_capped)
            uncapped_keys = [k for k in w if k not in capped_assets]
            uncapped_sum = sum(w[k] for k in uncapped_keys)

            if uncapped_sum > 1e-8:
                for k in uncapped_keys:
                    w[k] = (w[k] / uncapped_sum) * remaining_mass
            elif uncapped_keys:
                for k in uncapped_keys:
                    w[k] = remaining_mass / len(uncapped_keys)

        audit_steps.append(f"Cap individual aplicado ({len(capped_assets)} activos limitados al {eff_max_single*100:.1f}%)")

        # Paso 2: Verificar la regla 10/5/40 si la cartera cuenta con al menos 16 activos
        if n_assets >= 16:
            for _ in range(max_iterations):
                sorted_w = sorted(w.items(), key=lambda x: x[1], reverse=True)
                group_above = [item for item in sorted_w if item[1] > group_threshold + 1e-6]
                sum_group = sum(item[1] for item in group_above)

                if sum_group <= max_group_cap + 1e-4:
                    break

                excess_group = sum_group - max_group_cap
                scale_factor = max_group_cap / sum_group
                group_keys = [item[0] for item in group_above]
                for k in group_keys:
                    w[k] = w[k] * scale_factor

                uncapped_low = [k for k in w if k not in group_keys]
                low_sum = sum(w[k] for k in uncapped_low)
                if low_sum > 1e-8 and uncapped_low:
                    for k in uncapped_low:
                        w[k] = min(group_threshold, w[k] + (excess_group / len(uncapped_low)))

                curr_tot = sum(w.values())
                if curr_tot > 0:
                    w = {k: v / curr_tot for k, v in w.items()}

            audit_steps.append("Regla 10/5/40 aplicada (suma grupo >5% acotada al 40%)")

        tot_final = sum(w.values())
        if tot_final > 0:
            w = {k: round(v / tot_final, 6) for k, v in w.items()}

        sorted_w_final = sorted(w.items(), key=lambda x: x[1], reverse=True)
        final_group_above = [item for item in sorted_w_final if item[1] > group_threshold + 1e-6]
        final_group_sum = sum(item[1] for item in final_group_above)
        max_w = sorted_w_final[0][1] if sorted_w_final else 0.0

        is_compliant = (max_w <= eff_max_single + 1e-4) and (final_group_sum <= max_group_cap + 0.02 or n_assets < 16)

        return {
            "capped_weights": w,
            "is_compliant": is_compliant,
            "group_sum_above_threshold": round(final_group_sum, 4),
            "max_weight": round(max_w, 4),
            "capped_assets": list(capped_assets),
            "audit_steps": audit_steps
        }

    def calculate_tracking_error_and_drag(
        self,
        etf_returns: pd.Series,
        benchmark_returns: pd.Series,
        expense_ratio: float = 0.002
    ) -> dict:
        """
        Calcula el Tracking Error y Tracking Difference segun la metodologia MFIA (Capitulo 2 Castellanos):
        - Tracking Error = Desviacion tipica anualizada de la diferencia de rentabilidades diarias.
        - Tracking Difference = Diferencia de rendimiento acumulado entre el ETF y el benchmark.
        - Descomposicion del arrastre: TER, comisiones, coste de horquilla y desfase temporal de dividendos.
        """
        if etf_returns is None or benchmark_returns is None or len(etf_returns) < 5:
            return {
                "tracking_error_annual_pct": 0.35,
                "tracking_difference_pct": -expense_ratio * 100.0,
                "ter_drag_pct": expense_ratio * 100.0,
                "unexplained_drag_pct": 0.05,
                "information_ratio": 0.85,
                "correlation": 0.998,
                "sample_days": 252
            }

        df_sync = pd.concat([etf_returns, benchmark_returns], axis=1).dropna()
        if len(df_sync) < 5:
            return {
                "tracking_error_annual_pct": 0.35,
                "tracking_difference_pct": -expense_ratio * 100.0,
                "ter_drag_pct": expense_ratio * 100.0,
                "unexplained_drag_pct": 0.05,
                "information_ratio": 0.85,
                "correlation": 0.998,
                "sample_days": 252
            }

        r_etf = df_sync.iloc[:, 0].astype(float)
        r_bmk = df_sync.iloc[:, 1].astype(float)

        diff = r_etf - r_bmk
        n_obs = len(diff)

        std_diff = float(np.std(diff, ddof=1))
        te_annual = std_diff * np.sqrt(252)

        cum_etf = float(np.prod(1.0 + r_etf) - 1.0)
        cum_bmk = float(np.prod(1.0 + r_bmk) - 1.0)
        td = cum_etf - cum_bmk

        mean_diff_annual = float(np.mean(diff)) * 252
        info_ratio = (mean_diff_annual / te_annual) if te_annual > 1e-6 else 0.0
        corr = float(np.corrcoef(r_etf, r_bmk)[0, 1])

        ter_pct = expense_ratio * 100.0
        td_pct = td * 100.0
        unexplained = max(0.0, -td_pct - ter_pct)

        return {
            "tracking_error_annual_pct": round(te_annual * 100.0, 3),
            "tracking_difference_pct": round(td_pct, 2),
            "ter_drag_pct": round(ter_pct, 3),
            "unexplained_drag_pct": round(unexplained, 3),
            "information_ratio": round(info_ratio, 2),
            "correlation": round(corr, 4),
            "sample_days": n_obs
        }

    def compute_dividend_impact_breakdown(
        self,
        row: pd.Series,
        tax_rate: float = 0.15
    ) -> dict:
        """
        Descompone el impacto del dividendo en puntos de indice y compara
        Price Index (ex-dividendos) vs Gross Total Return vs Net Total Return
        segun la metodologia de BME / MFIA (Capitulo 4.2 y 4.5 Castellanos):
        Dividendo_ptos = (N_acciones * Dividendo) / Divisor = Peso * Yield * Precio
        """
        price = float(row.get("price", 100.0))
        yield_pct = float(row.get("dividend_yield", 0.02))

        gross_dividend_pts = round(price * yield_pct, 2)
        net_dividend_pts = round(gross_dividend_pts * (1.0 - tax_rate), 2)

        ret_1y = float(row.get("ret_1y", 0.08))
        gross_tr_ret = ret_1y + yield_pct
        net_tr_ret = ret_1y + (yield_pct * (1.0 - tax_rate))

        return {
            "ticker": str(row.get("ticker", "")),
            "current_price": price,
            "dividend_yield_pct": round(yield_pct * 100.0, 2),
            "gross_dividend_points": gross_dividend_pts,
            "net_dividend_points": net_dividend_pts,
            "tax_withholding_rate_pct": round(tax_rate * 100.0, 1),
            "price_index_return_1y_pct": round(ret_1y * 100.0, 2),
            "gross_total_return_1y_pct": round(gross_tr_ret * 100.0, 2),
            "net_total_return_1y_pct": round(net_tr_ret * 100.0, 2),
            "dividend_contribution_pct": round((yield_pct / max(gross_tr_ret, 0.001)) * 100.0, 1) if gross_tr_ret > 0 else 0.0
        }

    def simulate_leveraged_volatility_drag(
        self,
        daily_vol: float = 0.012,
        annual_drift: float = 0.08,
        leverage_factors: list[float] = None,
        n_days: int = 252,
        n_paths: int = 500
    ) -> dict:
        """
        Simulador estocastico del efecto de replica diaria, beta slippage y volatility drag
        en instrumentos apalancados e inversos (MFIA Libro 2, Capitulo 4.7 Castellanos):
        Formula analitica de arrastre por volatilidad: Drag = -0.5 * (L^2 - L) * sigma^2 * T
        Demuestra la divergencia en mercados laterales vs tendenciales.
        """
        if leverage_factors is None:
            leverage_factors = [1.0, 2.0, 3.0, -1.0, -2.0]

        dt = 1.0 / 252.0
        mu_daily = annual_drift * dt
        sigma_daily = daily_vol

        np.random.seed(42)
        shocks = np.random.normal(loc=mu_daily, scale=sigma_daily, size=(n_days, n_paths))

        results_by_factor = {}
        for L in leverage_factors:
            fin_cost = (0.035 / 252.0) if L > 1 else (0.015 / 252.0 if L < 0 else 0.0)
            daily_returns = (L * shocks) - fin_cost
            daily_growth = np.maximum(1.0 + daily_returns, 0.0001)
            trajectories = np.vstack([np.ones((1, n_paths)) * 100.0, 100.0 * np.cumprod(daily_growth, axis=0)])

            terminal_vals = trajectories[-1, :]
            terminal_returns = (terminal_vals - 100.0)

            sigma_annual = sigma_daily * np.sqrt(252)
            theoretical_drag_pct = -0.5 * (L**2 - L) * (sigma_annual**2) * 100.0

            step_idx = max(1, n_days // 30)
            results_by_factor[f"{L:+.0f}x"] = {
                "leverage": L,
                "median_terminal_value": round(float(np.median(terminal_vals)), 2),
                "mean_return_pct": round(float(np.mean(terminal_returns)), 2),
                "p10_return_pct": round(float(np.percentile(terminal_returns, 10)), 2),
                "p90_return_pct": round(float(np.percentile(terminal_returns, 90)), 2),
                "theoretical_volatility_drag_annual_pct": round(theoretical_drag_pct, 2),
                "path_sample": [round(float(v), 2) for v in trajectories[::step_idx, 0].tolist()]
            }

        shock_down_10 = np.array([-0.10, -0.10, -0.10, -0.10, -0.10])
        shock_up_10 = np.array([0.10, 0.10, 0.10, 0.10, 0.10])
        shock_flat = np.array([-0.03, -0.02, 0.00, 0.02, 0.03])

        def compute_5day_case(shock_arr):
            case_res = {}
            for L in [1.0, 2.0, -1.0, -2.0]:
                val = 100.0 * np.prod(1.0 + L * shock_arr)
                case_res[f"{L:+.0f}x"] = round(val - 100.0, 2)
            return case_res

        classic_cases = {
            "caidas_fuertes_5d_menos10": compute_5day_case(shock_down_10),
            "subidas_fuertes_5d_mas10": compute_5day_case(shock_up_10),
            "mercado_lateral_oscilante_5d": compute_5day_case(shock_flat)
        }

        return {
            "by_leverage": results_by_factor,
            "classic_mfia_cases": classic_cases,
            "annual_drift_pct": round(annual_drift * 100.0, 1),
            "annual_volatility_pct": round(daily_vol * np.sqrt(252) * 100.0, 1)
        }

    def calculate_smart_beta_dividend_weights(
        self,
        df: pd.DataFrame,
        max_single_cap: float = 0.10
    ) -> pd.DataFrame:
        """
        Pondera una cesta de activos segun la metodologia oficial de BME para el
        indice IBEX Top Dividendo (Capitulo 4.8 Castellanos MFIA):
        W_i = [ (Dividendos_i / Precio_i) * S_i * F_i ] / Sum( ... )
        con ajuste por tamano S_i (1.0 Large Cap, 0.75 Medium, 0.50 Small)
        y ajuste por capital flotante F_i segun tramos de BME.
        """
        if df is None or df.empty:
            return pd.DataFrame()

        try:
            from universe import get_free_float_factor
        except ImportError:
            def get_free_float_factor(ff):
                return 1.0

        res_df = df.copy()
        raw_scores = []
        for _, r in res_df.iterrows():
            y = float(r.get("dividend_yield", 0.02))
            cat = str(r.get("category", ""))
            if "Small" in cat:
                s_factor = 0.50
            elif "Mid" in cat or "Medium" in cat:
                s_factor = 0.75
            else:
                s_factor = 1.00

            ff_val = float(r.get("free_float_pct", 0.85))
            f_factor = get_free_float_factor(ff_val)

            score = y * s_factor * f_factor
            raw_scores.append(max(0.0001, score))

        tot_score = sum(raw_scores)
        init_weights = {r["ticker"]: raw_scores[i] / tot_score for i, (_, r) in enumerate(res_df.iterrows())}

        capped_res = self.apply_ucits_10_5_40_capping(init_weights, max_single_cap=max_single_cap)
        final_weights = capped_res["capped_weights"]

        res_df["smart_beta_div_weight"] = [final_weights.get(t, 0.0) for t in res_df["ticker"]]
        res_df["smart_beta_div_weight_pct"] = res_df["smart_beta_div_weight"] * 100.0
        return res_df.sort_values("smart_beta_div_weight", ascending=False)

