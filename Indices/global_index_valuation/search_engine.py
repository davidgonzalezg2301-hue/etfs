# -*- coding: utf-8 -*-
"""
UNIVERSAL SMART SEARCH ENGINE
GLOBAL INDEX & ETF QUANT TERMINAL
Motor de Busqueda Universal Inteligente sobre el Universo Institucional de ~150 Indices y ETFs:
- Busqueda por fragmentos de texto (substring token search).
- Normalizacion linguistica (sin tildes, minusculas, caracteres especiales).
- Sinonimos y alias bilingues (Espanol / Ingles, sectores, paises, tematicas).
- Tolerancia a erratas mediante concordancia difusa (difflib.SequenceMatcher >= 0.72).
- Ranking por relevancia cuantitativa y puntuacion ponderada.
- Formateo enriquecido para selectores desplegables institucionales.
"""

import re
import difflib
import unicodedata
import pandas as pd


def normalize_text(text: str) -> str:
    """
    Normaliza texto eliminando acentos, diacriticos, mayusculas y caracteres no alfanumericos.
    Ejemplo: 'Espana (Bolsas & Mercados)' -> 'espana bolsas mercados'
    """
    if not text:
        return ""
    text = str(text).lower()
    text = unicodedata.normalize("NFKD", text).encode("ASCII", "ignore").decode("utf-8")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


# Diccionario Bilingue y Tematico de Sinonimos y Alias Institucionales
SYNONYM_DICTIONARY = {
    # Geografias y Paises (con prefijos y variantes comunes)
    "esp": ["espana", "ibex", "madrid", "spain", "spanish", "santander", "bbva", "inditex", "ewp"],
    "espana": ["ibex", "madrid", "spain", "spanish", "santander", "bbva", "inditex", "ewp"],
    "spain": ["espana", "ibex", "madrid", "spanish", "ewp"],
    "ger": ["alemania", "dax", "frankfurt", "german", "germany", "sap", "siemens", "ewg"],
    "alemania": ["dax", "germany", "german", "frankfurt", "sap", "siemens", "ewg"],
    "germany": ["alemania", "dax", "frankfurt", "german", "ewg"],
    "fra": ["francia", "cac", "paris", "french", "france", "lvmh", "totalenergies", "ewq"],
    "francia": ["cac", "france", "french", "paris", "lvmh", "totalenergies", "ewq"],
    "france": ["francia", "cac", "paris", "french", "ewq"],
    "uk": ["reino unido", "united kingdom", "ftse", "london", "londres", "british", "ewu"],
    "reino unido": ["uk", "united kingdom", "ftse", "londres", "london", "british", "ewu"],
    "united kingdom": ["reino unido", "uk", "ftse", "london", "ewu"],
    "us": ["estados unidos", "usa", "america", "sp500", "spy", "nasdaq", "dow", "russell"],
    "usa": ["estados unidos", "us", "america", "sp500", "spy", "nasdaq", "dow", "russell"],
    "estados unidos": ["usa", "us", "america", "sp500", "spy", "nasdaq", "dow", "russell"],
    "america": ["estados unidos", "usa", "us", "sp500", "spy", "nasdaq"],
    "jp": ["japon", "japan", "japanese", "nikkei", "topix", "tokyo", "yen", "ewj"],
    "jap": ["japon", "japan", "nikkei", "topix", "tokyo", "yen", "ewj"],
    "japon": ["japan", "japanese", "nikkei", "topix", "tokyo", "yen", "ewj"],
    "japan": ["japon", "nikkei", "topix", "tokyo", "yen", "ewj"],
    "chin": ["china", "chinese", "csi300", "hang seng", "msci china", "chinext", "fxi", "mchi", "kweb"],
    "china": ["chinese", "csi300", "hang seng", "msci china", "chinext", "fxi", "mchi", "kweb", "tencent", "alibaba"],
    "ind": ["india", "indian", "nifty", "sensex", "mumbai", "inda"],
    "india": ["indian", "nifty", "sensex", "mumbai", "inda"],
    "taiwan": ["taiwanes", "tsmc", "semiconductors", "ewt"],
    "corea": ["korea", "south korea", "kospi", "samsung", "ewy"],
    "korea": ["corea", "south korea", "kospi", "samsung", "ewy"],
    "bra": ["brasil", "brazil", "bovespa", "valle", "petrobras", "ewz"],
    "brasil": ["brazil", "bovespa", "valle", "petrobras", "ewz"],
    "brazil": ["brasil", "bovespa", "ewz"],
    "mex": ["mexico", "ipc", "mexican", "femsa", "amx", "eww"],
    "mexico": ["ipc", "mexican", "femsa", "amx", "eww"],
    "suiza": ["swiss", "switzerland", "smi", "zurich", "nestle", "roche", "novartis", "ewl"],
    "switzerland": ["suiza", "swiss", "smi", "zurich", "ewl"],
    "italia": ["italy", "italian", "ftse mib", "milan", "enel", "eni", "ewi"],
    "italy": ["italia", "italian", "ftse mib", "milan", "ewi"],
    "paises bajos": ["netherlands", "holanda", "holland", "aex", "amsterdam", "asml", "ewn"],
    "netherlands": ["paises bajos", "holanda", "aex", "asml", "ewn"],
    "eu": ["europa", "europe", "european", "stoxx", "eurostoxx", "vgk", "ezu", "ucits"],
    "europa": ["europe", "european", "stoxx", "eurostoxx", "vgk", "ezu", "ucits"],
    "europe": ["europa", "stoxx", "eurostoxx", "vgk", "ezu", "ucits"],
    "em": ["emergentes", "emerging", "brics", "eem", "vwo", "iemg"],
    "emergentes": ["emerging", "em", "brics", "eem", "vwo", "iemg"],
    "emerging": ["emergentes", "eem", "vwo", "iemg"],

    # Sectores y Tematicas
    "tech": ["tecnologia", "technology", "software", "hardware", "chips", "ia", "ai", "cloud", "semis", "qqq", "xlk", "igv"],
    "tecnologia": ["technology", "tech", "software", "hardware", "chips", "ia", "ai", "cloud", "semis", "qqq", "xlk", "igv"],
    "technology": ["tecnologia", "tech", "software", "chips", "ai", "cloud", "xlk", "qqq"],
    "semic": ["semiconductores", "semiconductors", "semis", "chips", "hardware", "smh", "soxx", "nvda", "asml", "tsmc"],
    "semi": ["semiconductores", "semiconductors", "semis", "chips", "hardware", "smh", "soxx"],
    "semis": ["semiconductores", "semiconductors", "chips", "smh", "soxx"],
    "semiconductores": ["semiconductors", "semis", "chips", "hardware", "smh", "soxx", "nvda", "asml", "tsmc"],
    "semiconductors": ["semiconductores", "semis", "chips", "smh", "soxx"],
    "chips": ["semiconductores", "semiconductors", "smh", "soxx", "hardware"],
    "ia": ["inteligencia artificial", "ai", "artificial intelligence", "robotica", "robotics", "botz", "robo"],
    "ai": ["ia", "inteligencia artificial", "artificial intelligence", "robotics", "botz"],
    "ciber": ["ciberseguridad", "cybersecurity", "cyber", "security", "firewall", "cibr", "hack"],
    "ciberseguridad": ["cybersecurity", "cyber", "security", "firewall", "cibr", "hack"],
    "cybersecurity": ["ciberseguridad", "cibr", "hack"],
    "nube": ["cloud", "cloud computing", "saas", "skyy", "wcld"],
    "cloud": ["nube", "cloud computing", "saas", "skyy", "wcld"],
    "salud": ["healthcare", "health", "pharma", "farmacia", "biotech", "biotecnologia", "xlv", "xbi", "ibb", "vht"],
    "health": ["salud", "healthcare", "pharma", "biotech", "farmaceutica", "xlv"],
    "healthcare": ["salud", "pharma", "biotech", "farmaceutica", "xlv", "vht"],
    "bio": ["biotech", "biotecnologia", "xbi", "ibb"],
    "biotecnologia": ["biotech", "biotechnology", "xbi", "ibb"],
    "biotech": ["biotecnologia", "xbi", "ibb"],
    "fin": ["financiero", "financials", "finance", "banks", "bancos", "banca", "seguros", "insurance", "xlf", "kre"],
    "financiero": ["financials", "finance", "banks", "bancos", "banca", "seguros", "insurance", "xlf", "kre"],
    "financials": ["financiero", "finance", "banks", "bancos", "xlf"],
    "bancos": ["banks", "banking", "financials", "financiero", "xlf", "kre"],
    "banks": ["bancos", "banca", "financials", "financiero", "xlf", "kre"],
    "ener": ["energia", "energy", "petroleo", "oil", "gas", "combustibles", "xle", "xop"],
    "energia": ["energy", "petroleo", "oil", "gas", "combustibles", "xle", "xop"],
    "energy": ["energia", "oil", "gas", "petroleo", "xle"],
    "petroleo": ["oil", "crude", "energy", "energia", "xle"],
    "oil": ["petroleo", "energy", "energia", "xle"],
    "renov": ["renovables", "clean energy", "green energy", "solar", "wind", "icln", "tan"],
    "renovables": ["clean energy", "green energy", "solar", "wind", "icln", "tan"],
    "clean": ["clean energy", "renovables", "solar", "icln"],
    "clean energy": ["renovables", "energia limpia", "solar", "icln"],
    "solar": ["renovables", "clean energy", "tan"],
    "uran": ["uranio", "uranium", "nuclear", "energia nuclear", "ura", "urnm"],
    "uranio": ["uranium", "nuclear", "energia nuclear", "ura", "urnm", "nucl"],
    "uranium": ["uranio", "nuclear", "ura", "nucl"],
    "nuclear": ["uranio", "uranium", "nucl", "ura", "urnm"],
    "def": ["defensa", "defense", "aerospace", "aeroespacial", "militar", "dfns", "nato", "armr", "ita", "xar"],
    "defensa": ["defense", "aerospace", "aeroespacial", "militar", "dfns", "nato", "armr", "ita", "xar"],
    "defense": ["defensa", "aerospace", "militar", "dfns", "nato", "armr", "ita"],
    "nato": ["defensa", "defense", "otan", "dfns", "armr"],
    "otan": ["nato", "defensa", "defense", "dfns", "armr"],
    "mat": ["materias primas", "commodities", "metals", "metales", "mineras", "mining", "gld", "slv", "copx", "gdx", "icom", "roll"],
    "materias primas": ["commodities", "metals", "metales", "mineras", "mining", "gld", "slv", "copx", "gdx", "icom", "roll"],
    "commodities": ["materias primas", "gld", "slv", "copx", "icom", "roll"],
    "oro": ["gold", "metal precioso", "precious metals", "gld", "sgld", "gdx", "gdxj", "gldw"],
    "gold": ["oro", "gld", "sgld", "gdx", "gdxj", "gldw"],
    "mineras": ["gold miners", "mining", "gdx", "gdxj", "gldw", "copx", "sxpp"],
    "plata": ["silver", "slv", "phag"],
    "silver": ["plata", "slv", "phag"],
    "platino": ["platinum", "phpt"],
    "cobre": ["copper", "copx"],
    "copper": ["cobre", "copx"],
    "agua": ["water", "hydro", "ih2o", "watc"],
    "water": ["agua", "hydro", "ih2o", "watc"],
    "lujo": ["luxury", "glux", "sxqp", "lvmh"],
    "luxury": ["lujo", "glux", "sxqp"],
    "inmo": ["inmobiliario", "real estate", "reits", "socimi", "vivienda", "propiedades", "xlre", "vnq", "iwdp", "iprp", "tret"],
    "inmobiliario": ["real estate", "reits", "socimi", "vivienda", "propiedades", "xlre", "vnq", "iwdp", "iprp", "tret"],
    "real estate": ["inmobiliario", "reits", "socimi", "xlre", "vnq", "iwdp", "iprp", "tret"],
    "reits": ["real estate", "inmobiliario", "vnq", "xlre", "iwdp", "iprp", "tret"],
    "reit": ["real estate", "inmobiliario", "vnq", "xlre", "iwdp", "iprp", "tret"],
    "util": ["utilities", "electricas", "servicios publicos", "agua", "gas", "defensivo", "xlu", "vpu", "sx6p", "wuti", "iuus", "infr"],
    "utilities": ["electricas", "servicios publicos", "agua", "gas", "defensivo", "xlu", "vpu", "sx6p", "wuti", "iuus", "infr"],
    "electricas": ["utilities", "servicios publicos", "xlu", "sx6p", "wuti", "iuus"],
    "div": ["dividendos", "dividends", "dividend", "dividend yield", "rentas", "aristocratas", "aristocrats", "income", "schd", "vym", "vhyl", "fusd", "spyd", "eudv", "fgqi", "ggrw", "qgrw", "hdlv", "emdv"],
    "dividendos": ["dividend", "dividends", "dividend yield", "rentas", "aristocratas", "aristocrats", "income", "schd", "vym", "vhyl", "fusd", "spyd", "eudv", "fgqi"],
    "dividends": ["dividendos", "dividend", "rentas", "income", "schd", "vym", "vhyl", "fusd", "spyd", "eudv"],
    "rentas": ["dividendos", "dividends", "income", "schd", "vym", "vhyl", "fusd", "spyd", "eudv"],
    "qual": ["calidad", "quality", "moat", "alta rentabilidad roe", "iwqu", "euq", "moat", "tswe", "qgrw", "ggrw"],
    "calidad": ["quality", "moat", "qual", "alta rentabilidad roe", "iwqu", "euq", "moat", "tswe"],
    "quality": ["calidad", "moat", "qual", "iwqu", "euq", "moat", "tswe"],
    "moat": ["wide moat", "ventaja competitiva", "moat", "tswe", "qual"],
    "val": ["valor", "value", "deep value", "descuento", "ive", "vtv", "iwvl", "euvl", "zprv", "emvl", "cowz"],
    "valor": ["value", "deep value", "descuento", "ive", "vtv", "iwvl", "euvl", "zprv", "emvl", "cowz"],
    "value": ["valor", "ive", "vtv", "iwvl", "euvl", "zprv", "emvl"],
    "grow": ["growth", "crecimiento", "secular growth", "ivw", "vug", "eqqq", "qdve", "wtec"],
    "growth": ["crecimiento", "grow", "secular growth", "ivw", "vug", "eqqq", "qdve", "wtec"],
    "crecimiento": ["growth", "secular growth", "ivw", "vug", "eqqq", "qdve", "wtec"],
    "small": ["small cap", "smallcap", "pequenas empresas", "russell 2000", "s&p 600", "sdax", "iwm", "iusn", "wsml", "eusc", "smlk", "zprv", "zprx", "avws", "avsv", "iems", "isjp"],
    "smallcap": ["small cap", "pequenas empresas", "russell 2000", "s&p 600", "iusn", "zprv", "zprx", "avws"],
    "mid": ["mid cap", "midcap", "medianas", "medianas empresas", "s&p 400", "mdax", "ftse 250", "cemr", "vmid", "sp4u", "wldm", "glmd", "eumd"],
    "midcap": ["mid cap", "medianas", "s&p 400", "mdax", "ftse 250", "cemr", "vmid", "sp4u", "wldm", "eumd"],
    "mid cap": ["midcap", "medianas", "s&p 400", "mdax", "ftse 250", "cemr", "vmid", "sp4u", "wldm", "eumd"],
    "medianas": ["mid cap", "midcap", "s&p 400", "mdax", "ftse 250", "cemr", "vmid", "wldm"],
    "micro": ["micro cap", "microcap", "microempresas", "nano cap", "russell microcap", "rmic", "aimc", "usmcc", "eumcc", "glmcc", "mcrb", "mcrt", "mcrm"],
    "microcap": ["micro cap", "microempresas", "rmic", "aimc", "usmcc", "eumcc", "glmcc", "mcrb", "mcrt"],
    "micro cap": ["microcap", "microempresas", "rmic", "aimc", "usmcc", "eumcc", "glmcc", "mcrb", "mcrt"],
    "microempresas": ["micro cap", "microcap", "rmic", "aimc", "usmcc", "eumcc", "glmcc"],
    "small cap": ["pequenas empresas", "russell 2000", "iwm", "wsml", "eusc", "smlk", "zprv", "eroz"],
    "pequenas empresas": ["small cap", "small caps", "russell 2000", "iwm", "wsml", "eusc", "smlk"],
    "ibex": ["ibex 35", "espana", "spain", "ibex", "ewp"],
    "stoxx": ["euro stoxx", "stoxx 600", "sx5e", "stoxx", "ezu", "fez", "vgk"],
    "world": ["msci world", "all world", "vwce", "iwda", "fwra", "webn", "acwi", "vt", "urth"],
    "global": ["msci world", "all world", "vwce", "iwda", "fwra", "webn", "acwi", "vt"],

    # Normativa Europea y Brokeres Retail
    "ucits": ["priips", "europa", "european", "trade republic", "scalable", "degiro", "etf europeo"],
    "priips": ["ucits", "kid", "mifid", "trade republic", "scalable", "degiro"],
    "trade republic": ["ucits", "priips", "escalable", "scalable", "degiro", "europa"],
    "scalable": ["ucits", "priips", "trade republic", "degiro", "europa"],
    "degiro": ["ucits", "priips", "trade republic", "scalable", "europa"],

    # Renta Fija, Bonos Soberanos, Corporativos y Deuda
    "bono": ["bonos", "bonds", "treasury", "renta fija", "fixed income", "tlt", "ief", "shy", "ib01", "deuda", "bund", "soberano", "letras", "cash", "tips", "corporate", "high yield", "eunh", "euna", "ieac", "ihyg", "iei", "ibgs", "ibgm", "semb"],
    "bonos": ["bono", "bonds", "treasury", "renta fija", "fixed income", "tlt", "ief", "shy", "ib01", "deuda", "bund", "soberano", "letras", "cash", "tips", "corporate", "high yield", "eunh", "euna", "ieac", "ihyg", "iei", "ibgs", "ibgm", "semb"],
    "bonds": ["bonos", "bono", "treasury", "renta fija", "fixed income", "tlt", "ief", "ib01", "deuda", "bund", "eunh", "euna", "ieac"],
    "bond": ["bonos", "bono", "bonds", "treasury", "renta fija", "fixed income", "tlt", "ief", "ib01", "deuda", "bund"],
    "treasury": ["bonos", "bono", "treasuries", "tlt", "ief", "shy", "ib01", "iei", "t bills", "soberano", "eeuu"],
    "treasuries": ["bonos", "bono", "treasury", "tlt", "ief", "shy", "ib01", "iei", "soberano"],
    "renta fija": ["bonos", "bono", "bonds", "fixed income", "deuda", "tlt", "ief", "eunh", "euna", "ieac", "ib01", "ibgs"],
    "fixed income": ["bonos", "bono", "renta fija", "bonds", "tlt", "ief", "eunh", "euna", "ieac", "ib01"],
    "deuda": ["bonos", "bono", "soberano", "renta fija", "corporate", "eunh", "tlt", "ief", "euna", "ieac"],
    "bund": ["alemania", "bono aleman", "ibgm", "eunh", "deuda soberana", "germany"],
    "letras": ["t bills", "cash", "ib01", "shy", "corto plazo", "bonos", "liquidez"],
    "tbills": ["t bills", "letras", "cash", "ib01", "shy", "bonos"],
    "t bills": ["tbills", "letras", "cash", "ib01", "shy", "bonos"],
    "tips": ["inflacion", "inflation", "itps", "xg7s", "bonos", "proteccion inflacion"]
}


def expand_query_with_synonyms(query: str) -> list[str]:
    """
    Expande los terminos de busqueda con sinonimos bilingues, alias sectoriales
    y concordancia de prefijos para fragmentos cortos.
    """
    tokens = normalize_text(query).split()
    expanded = set(tokens)

    norm_q = normalize_text(query)
    if norm_q in SYNONYM_DICTIONARY:
        expanded.update(SYNONYM_DICTIONARY[norm_q])
    elif len(norm_q) >= 3:
        for k, syns in SYNONYM_DICTIONARY.items():
            if k.startswith(norm_q) or norm_q.startswith(k):
                expanded.update(syns)
                expanded.add(k)

    for token in tokens:
        if token in SYNONYM_DICTIONARY:
            expanded.update(SYNONYM_DICTIONARY[token])
        elif len(token) >= 3:
            for k, syns in SYNONYM_DICTIONARY.items():
                if k.startswith(token) or token.startswith(k):
                    expanded.update(syns)
                    expanded.add(k)

    return list(expanded)


def calculate_match_score(
    row: dict,
    query_tokens: list[str],
    expanded_tokens: list[str],
    raw_query_norm: str
) -> float:
    """
    Calcula la puntuacion de relevancia para un registro del universo.
    Devuelve > 0 si hay coincidencia relevante, 0.0 si no coincide.
    """
    ticker_raw = str(row.get("ticker", "")).upper()
    ticker_norm = normalize_text(ticker_raw)
    name_norm = normalize_text(row.get("name", ""))
    cat_norm = normalize_text(row.get("category", ""))
    reg_norm = normalize_text(row.get("region", ""))
    cur_norm = normalize_text(row.get("currency_exposure", ""))
    ucits_eq_norm = normalize_text(row.get("ucits_equivalent", ""))

    search_tags_raw = row.get("search_tags", "")
    tags_norm = normalize_text(search_tags_raw) if search_tags_raw else ""
    full_text = f"{ticker_norm} {name_norm} {cat_norm} {reg_norm} {cur_norm} {ucits_eq_norm} {tags_norm}"

    score = 0.0
    matched = False

    isin_norm = normalize_text(str(row.get("isin", "")))
    isin_ucits_norm = normalize_text(str(row.get("isin_ucits", "")))
    isin_us_norm = normalize_text(str(row.get("isin_us", "")))
    wkn_norm = normalize_text(str(row.get("wkn", "")))

    # 1. Coincidencia Exacta de Ticker o Código ISIN / WKN
    if raw_query_norm == ticker_norm:
        return 500.0
    if raw_query_norm and len(raw_query_norm) >= 4:
        if raw_query_norm in (isin_norm, isin_ucits_norm, isin_us_norm, wkn_norm):
            return 500.0

    # 1.1 Coincidencia de ticker UCITS equivalente
    if raw_query_norm and ucits_eq_norm:
        ucits_tokens = ucits_eq_norm.split()
        if raw_query_norm in ucits_tokens:
            return 450.0

    # 2. Prefijo de Ticker
    if ticker_norm.startswith(raw_query_norm) and len(raw_query_norm) >= 2:
        score += 250.0
        matched = True

    # 3. Substring directo en Ticker
    elif raw_query_norm in ticker_norm and len(raw_query_norm) >= 2:
        score += 150.0
        matched = True

    # 4. Evaluacion de Tokens de Consulta Directa
    for q_tok in query_tokens:
        if len(q_tok) < 2:
            continue

        if q_tok == ticker_norm:
            score += 150.0
            matched = True
        elif q_tok in ticker_norm:
            score += 80.0
            matched = True

        if f" {q_tok} " in f" {full_text} ":
            score += 90.0
            matched = True
        elif q_tok in full_text:
            score += 55.0
            matched = True
        else:
            words = full_text.split()
            max_ratio = 0.0
            for w in words:
                if abs(len(w) - len(q_tok)) <= 2:
                    ratio = difflib.SequenceMatcher(None, q_tok, w).ratio()
                    if ratio > max_ratio:
                        max_ratio = ratio
            if max_ratio >= 0.72:
                score += 45.0 * max_ratio
                matched = True

    # 5. Evaluacion de Sinonimos Expandidos
    for s_tok in expanded_tokens:
        if s_tok in query_tokens or len(s_tok) < 2:
            continue
        if f" {s_tok} " in f" {full_text} ":
            score += 40.0
            matched = True
        elif s_tok in full_text:
            score += 25.0
            matched = True

    if not matched:
        return 0.0

    # Ponderacion adicional por calidad del activo (Upside & Quant Score)
    upside = float(row.get("upside_pct", 0.0))
    quant_score = float(row.get("quant_score", 50.0))
    score += (quant_score * 0.15) + (max(0.0, upside) * 0.20)

    return round(score, 2)


def smart_search_indices(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """
    Filtra y ordena el DataFrame de indices segun la busqueda inteligente multi-token.
    - Soporta busqueda por ticker, nombre, sector, pais, divisa o tematica.
    - Bilingue (ingles/espanol).
    - Tolerante a erratas.
    - Retorna el DataFrame filtrado ordenado por relevancia y potencial.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    query_str = (query or "").strip()
    if not query_str:
        return df

    raw_norm = normalize_text(query_str)
    query_tokens = raw_norm.split()
    if not query_tokens:
        return df

    expanded_tokens = expand_query_with_synonyms(query_str)

    records = df.to_dict("records")
    scores = [calculate_match_score(row, query_tokens, expanded_tokens, raw_norm) for row in records]

    df_copy = df.copy()
    df_copy["_search_score"] = scores

    sort_cols = ["_search_score"]
    sort_asc = [False]
    if "upside_pct" in df_copy.columns:
        sort_cols.append("upside_pct")
        sort_asc.append(False)
    if "quant_score" in df_copy.columns:
        sort_cols.append("quant_score")
        sort_asc.append(False)

    matched_df = df_copy[df_copy["_search_score"] > 0.0].sort_values(
        by=sort_cols,
        ascending=sort_asc
    )

    return matched_df.drop(columns=["_search_score"])


def format_single_option(row) -> str:
    """
    Formatea una fila individual para mostrar en selectores institucionales:
    'TICKER — Nombre del Activo | 🇪🇺 UCITS / 🇺🇸 US · Region · Categoria | Upside: +XX.X%'
    """
    t = str(row.get("ticker", "")).strip()
    name = str(row.get("name", t)).strip()
    reg = str(row.get("region", "Global")).strip()
    cat = str(row.get("category", "")).strip()
    u = float(row.get("upside_pct", 0.0))
    eu = bool(row.get("eu_accessible", True))
    is_nat = bool(row.get("is_ucits_native", False))
    p_val = float(row.get("price", 100.0))
    cur_s = str(row.get("active_cur_sym", "€" if is_nat else "$"))
    tr_sym = str(row.get("trade_republic_symbol", t)).strip()
    ucits_p = float(row.get("ucits_price_eur", p_val))
    if is_nat:
        eu_tag = f"🏛️ UCITS ({p_val:,.2f}€)"
    elif eu:
        eu_tag = f"🇪🇺 UCITS ({p_val:,.2f}{cur_s} · TR {tr_sym}: {ucits_p:,.2f}€)" if cur_s != "€" or abs(p_val - ucits_p) > 0.05 else f"🇪🇺 UCITS ({tr_sym}: {ucits_p:,.2f}€)"
    else:
        eu_tag = f"🇺🇸 US ({p_val:,.2f}{cur_s})"
    sgn = "+" if u >= 0 else ""
    return f"{t} — {name} | {eu_tag} · {reg} · {cat} | Upside: {sgn}{u:.1f}%"


def get_formatted_selector_options(df: pd.DataFrame) -> list[str]:
    """
    Genera la lista de opciones formateadas para el selector de la terminal:
    'TICKER — Nombre del Activo | 🇪🇺 UCITS / 🇺🇸 US · Region · Categoria | Upside: +XX.X%'
    """
    if df is None or df.empty:
        return []
    return [format_single_option(r) for r in df.to_dict("records")]


def get_ticker_to_option_map(df: pd.DataFrame) -> dict[str, str]:
    """
    Crea un mapeo {ticker: opcion_formateada} para busqueda instantanea y format_func de Streamlit.
    """
    if df is None or df.empty:
        return {}
    res = {}
    for r in df.to_dict("records"):
        t = str(r.get("ticker", "")).strip()
        if t:
            res[t] = format_single_option(r)
    return res


def get_ticker_from_selector_option(option_str: str) -> str:
    """
    Extrae de forma segura el simbolo (ticker) a partir de una opcion formateada del selector.
    """
    if not option_str:
        return ""
    if " — " in option_str:
        return option_str.split(" — ")[0].strip()
    return option_str.split()[0].strip()


def search_ticker_candidates(
    df: pd.DataFrame,
    query: str = "",
    current_tickers: list[str] = None
) -> list[str]:
    """
    Retorna una lista ordenada de tickers para multiselectores:
    - Las coincidencias de busqueda inteligente aparecen primero.
    - Los tickers actualmente seleccionados se preservan siempre para evitar que el multiselect los pierda.
    - Si la consulta esta vacia, devuelve todos los tickers disponibles en df.
    """
    if df is None or df.empty:
        return current_tickers or []

    all_valid = df["ticker"].tolist()
    if not query or not query.strip():
        cand_list = all_valid
    else:
        matched_df = smart_search_indices(df, query)
        cand_list = matched_df["ticker"].tolist()

    # Preservar los actualmente seleccionados al frente o en la lista
    selected = current_tickers or []
    # Orden: primero los seleccionados que no estan en matched, luego los matched, luego el resto
    result = []
    for t in selected:
        if t in all_valid and t not in result:
            result.append(t)
    for t in cand_list:
        if t not in result:
            result.append(t)
    for t in all_valid:
        if t not in result:
            result.append(t)

    return result
