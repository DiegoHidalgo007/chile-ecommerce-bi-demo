# -*- coding: utf-8 -*-
"""
Modulo Reutilizable de Normalizacion Ortografica Preventiva (E-commerce Chile)
y Experimento Empirico "Antes vs. Despues" sobre Reglas, NLP y Modelo de Riesgo.

Filosofia (Capa 1 + Capa 2):
  - Capa 1 (Limpieza Preventiva Auditada): Corrige errores reales de tipeo y
    palabras truncadas por exportacion usando un diccionario auditado manualmente
    (CERO falsos positivos tipo 'toallas->ollas' o 'bocina->cocina').
  - Capa 2 (Resiliencia en Inferencia): El modelo NLP conserva char n-grams
    (char_wb 3-5) para tolerar errores NUEVOS que nunca existieron en el historico.

Uso como modulo:
    from src.text_normalizer import normalize_text, audit_typo_candidates

Uso como experimento completo:
    python src/text_normalizer.py
"""

import re
import unicodedata
from collections import Counter
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
CHARTS_DIR = ROOT / "assets" / "charts"
OUT_AUDIT_CSV = DATA_DIR / "auditoria_correcciones_ortograficas.csv"

RANDOM_STATE = 42

SPANISH_STOPWORDS = [
    "de", "la", "el", "en", "y", "a", "los", "las", "del", "con", "para",
    "por", "un", "una", "al", "lo", "su", "sin", "sobre", "entre", "x",
]

# =============================================================================
# 1. DICCIONARIO AUDITADO DE ERRORES REALES (100% VERIFICADO EN CATALOGO)
# =============================================================================
# Claves en minusculas sin tildes -> reemplazo canonico sin tildes.
TYPO_DICTIONARY = {
    # --- A) Errores reales de escritura / tipeo ---
    "girnalda": "guirnalda",
    "picina": "piscina",
    "pisicina": "piscina",
    "pisicna": "piscina",
    "eletrico": "electrico",
    "balanco": "blanco",
    "bkanco": "blanco",
    "blcanco": "blanco",
    "muticolor": "multicolor",
    "depiladorsa": "depiladora",
    "depildora": "depiladora",
    "dpiladora": "depiladora",
    "depiladopr": "depilador",
    "cirstal": "cristal",
    "baterua": "bateria",
    "carapa": "carpa",
    "etrellas": "estrellas",
    "licuadroa": "licuadora",
    "reutilzable": "reutilizable",
    "vampolleta": "ampolleta",
    "alumino": "aluminio",
    "picdor": "picador",
    "bicileta": "bicicleta",
    "inalamabrica": "inalambrica",
    "multiudso": "multiuso",
    "rectractil": "retractil",
    "retractril": "retractil",
    "uniodades": "unidades",
    "microfno": "microfono",
    "paralnte": "parlante",
    "profsional": "profesional",
    "maleeta": "maleta",
    "naraja": "naranja",
    "masajedor": "masajeador",
    "reparcicon": "reparacion",
    "limpiaviddrios": "limpiavidrios",
    "collegue": "college",
    "lazer": "laser",
    "bluetooh": "bluetooth",
    "trapiador": "trapeador",
    "megra": "negra",
    "almoadilla": "almohadilla",
    "almoadil": "almohadilla",
    "almoadill": "almohadilla",
    "rgn": "rgb",
    # --- B) Prefijos pegados por omision de espacio (ej. '2 xlampara', 'cmaleta') ---
    "xlampara": "lampara",
    "xcortina": "cortina",
    "xcepillo": "cepillo",
    "xbarra": "barra",
    "xcargador": "cargador",
    "xtendedero": "tendedero",
    "xguirnaldas": "guirnaldas",
    "cmaleta": "con maleta",
    # --- C) Palabras truncadas por limite de caracteres en exportaciones ---
    "lampar": "lampara",
    "portati": "portatil",
    "organizad": "organizador",
    "ortinas": "cortinas",
    "contro": "control",
    "soport": "soporte",
    "recargab": "recargable",
    "exterio": "exterior",
    "plegabl": "plegable",
    "masajeado": "masajeador",
    "multicolo": "multicolor",
    "inalambric": "inalambrico",
    "celula": "celular",
    "impiador": "limpiador",
    "limpiado": "limpiador",
    "inteligent": "inteligente",
    "impermeabl": "impermeable",
    "maquilla": "maquillaje",
    "microfo": "microfono",
    "microfon": "microfono",
    "automovi": "automovil",
    "noteboo": "notebook",
    "inoxidab": "inoxidable",
    "inoxidabl": "inoxidable",
    "volant": "volante",
    "anguera": "manguera",
    "faci": "facial",
}

# Falsos positivos peligrosos detectados por fuzzy matching ciego y RECHAZADOS
# explicitamente durante la auditoria humana (documentados con fines pedagogicos).
REJECTED_FALSE_POSITIVES = [
    ("toallas", "ollas"),
    ("vinagre", "vintage"),
    ("bocina", "cocina"),
    ("electronico", "electrico"),
    ("electronica", "electrica"),
    ("pinzas", "piezas"),
    ("pizzas", "piezas"),
    ("amarra", "camara"),
    ("corset", "closet"),
    ("elastico", "plastico"),
    ("palanca", "plancha"),
    ("olores", "colores"),
    ("calidad", "calida"),
    ("contadora", "cortadora"),
    ("limador", "limpiador"),
    ("revolvedor", "removedor"),
    ("precision", "presion"),
    ("fritas", "frutas"),
]

# Pre-compilar regex de limites de palabra para reemplazo rapido y seguro
_TYPO_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(TYPO_DICTIONARY.keys(), key=len, reverse=True)) + r")\b"
)


def strip_accents(text: str) -> str:
    """Elimina tildes/diacriticos manteniendo caracteres ASCII limpios."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text))
        if unicodedata.category(c) != "Mn"
    )


def normalize_text(text: str, title_case: bool = False) -> str:
    """
    Aplica limpieza canonica (sin tildes, minusculas, espacios colapsados)
    y reemplaza unicamente typos auditados respetando limites de palabra.
    """
    clean = re.sub(r"\s+", " ", strip_accents(text).lower()).strip()
    fixed = _TYPO_PATTERN.sub(lambda m: TYPO_DICTIONARY[m.group(1)], clean)
    fixed = re.sub(r"\s+", " ", fixed).strip()
    return fixed.title() if title_case else fixed


def normalize_text_with_diff(text: str):
    """Retorna (texto_normalizado, lista_de_cambios 'antes->despues')."""
    clean = re.sub(r"\s+", " ", strip_accents(text).lower()).strip()
    changes = []

    def _repl(match):
        old_w = match.group(1)
        new_w = TYPO_DICTIONARY[old_w]
        changes.append(f"{old_w}->{new_w}")
        return new_w

    fixed = _TYPO_PATTERN.sub(_repl, clean)
    fixed = re.sub(r"\s+", " ", fixed).strip()
    return fixed, changes


def audit_typo_candidates(titles, min_canon_freq: int = 10, cutoff: float = 0.84) -> pd.DataFrame:
    """
    Herramienta auditable (Human-in-the-Loop) para detectar posibles typos en
    catalogos nuevos de proveedores sin aplicarlos automaticamente a ciegas.
    """
    tokens = []
    for t in titles:
        tokens.extend(re.findall(r"[a-z]{5,}", strip_accents(t).lower()))
    freq = Counter(tokens)
    canon_vocab = [w for w, c in freq.items() if c >= min_canon_freq]
    rare_words = [w for w, c in freq.items() if c <= 4]

    rows = []
    for rw in sorted(rare_words):
        if rw in TYPO_DICTIONARY:
            continue
        matches = get_close_matches(rw, canon_vocab, n=1, cutoff=cutoff)
        if matches and matches[0] != rw:
            cand = matches[0]
            # Ignorar plural simple
            if rw == cand + "s" or cand == rw + "s":
                continue
            rows.append({
                "palabra_rara": rw,
                "frecuencia": freq[rw],
                "sugerencia_canonica": cand,
                "frecuencia_canonica": freq[cand],
            })
    return pd.DataFrame(rows).sort_values("frecuencia", ascending=False) if rows else pd.DataFrame()


# =============================================================================
# 2. REGLAS DETERMINISTAS DE CATEGORIZACION (IDENTICAS AL ETL BASE)
# =============================================================================
CATEGORY_RULES = [
    ("Navidad y Estacional", [
        "navidad", "naviden", "pascuero", "pascuerit", "arbol de navidad", "guirnalda",
        "pesebre", "reno", "copo de nieve", "santa", "papa noel", "halloween"
    ]),
    ("Belleza y Cuidado Personal", [
        "depilador", "depiladora", "ceja", "vello", "rasuradora", "afeitadora",
        "maquillaje", "espejo", "secador de pelo", "cepillo secador", "alisador",
        "plancha pelo", "rizador", "manicure", "pedicure", "irrigador", "bucal",
        "masajeador", "facial", "pestana", "brocha", "peluqueria", "cortapelo"
    ]),
    ("Cocina y Electrodomésticos", [
        "juego de ollas", "set de ollas", "sarten", "wafl", "licuadora", "tostador", "tostadora", "exprimidor",
        "batidora", "picador", "rallador", "cuchillo", "especiero", "condiment",
        "sacacorcho", "hervidor", "termo", "lonchera", "cafetera", "capsula",
        "dolce gusto", "centrifuga", "purificador agua", "filtro purificador",
        "dispensador", "cocina", "molinillo", "freidora", "horno", "sellador",
        "vaso", "botella", "plato", "platito", "cubierto", "colador", "tabla",
        "molde", "hornear", "descorchador", "taza", "pelador"
    ]),
    ("Iluminación y Decoración", [
        "led", "luz", "luces", "lampara", "foco", "aplique", "soquete", "ampolleta",
        "reflector", "linterna", "vela", "cascada", "proyector", "neon",
        "reloj de pared", "cuadro", "florero", "decoracion", "cortina", "alfombra",
        "espejo pared"
    ]),
    ("Automóvil y Moto", [
        "auto", "vehiculo", "moto", "asiento auto", "cubre asiento", "volante",
        "quitasol", "parasol", "retrovisor", "punto ciego", "parabrisas",
        "compresor aire", "gata", "arrancador", "cargador auto", "refri de auto",
        "maleta para moto", "casco moto", "soporte celular auto", "limpiaparabrisas"
    ]),
    ("Mascotas", [
        "perro", "gato", "mascota", "potty", "pet", "collar perro", "cama mascota",
        "bebedero", "comedero", "arenero", "correa", "arnes", "juguete perro",
        "rascador"
    ]),
    ("Librería y Escolar", [
        "cuaderno", "collegue", "college", "hojas", "lapiz", "lapices", "rotulador",
        "plumon", "marcador", "mochila", "estuche", "carpeta", "pizarra", "regla",
        "tarjetas reloj", "agenda", "libreta", "oficina", "papel", "calculadora"
    ]),
    ("Deporte y Fitness", [
        "gym", "yoga", "pilates", "abdominales", "bosu", "fitness", "mancuerna",
        "banda elastica", "tubo elastico", "colchoneta", "mat ", "bicicleta",
        "cuerda saltar", "guante gym", "pesa", "deporte", "entrenamiento",
        "rodillo abdominal", "flexion", "natacion"
    ]),
    ("Infantil y Juguetes", [
        "nino", "nina", "bebe", "juguete", "titanic", "construccion", "bloques",
        "lego", "nutria", "peluche", "muneca", "pista", "carro", "dinosaurio",
        "rompecabezas", "didactico", "infantil", "escolar"
    ]),
    ("Jardín y Exterior", [
        "hamaca", "piscina", "playa", "jardin", "riego", "fuente de agua",
        "aspersor", "regadera", "solar", "camping", "carpa", "parrilla",
        "quincho", "toldo", "quitasol playa", "silla playa", "pesca", "macetero",
        "manguera", "exterior", "patio", "terraza"
    ]),
    ("Tecnología y Electrónica", [
        "consola", "microfono", "audifono", "parlante", "bluetooth", "smartwatch",
        "reloj inteligente", "camara", "wifi", "tv", "soporte tv", "control remoto",
        "usb", "cargador", "cable", "adaptador", "teclado", "mouse", "tablet",
        "celular", "tripode", "aro de luz", "proyector", "router", "ssd",
        "video portero", "citofono", "timbre", "detector de metal", "sensor",
    ]),
    ("Herramientas y Ferretería", [
        "sierra", "taladro", "destornillador", "llave", "alicate", "martillo",
        "herramienta", "soldador", "medidor", "huincha", "nivel laser",
        "kit reparacion", "reparacion", "pegamento", "cinta", "candado",
        "cerradura", "balanza", "pesa 40kg", "malla", "engrapadora", "pistola silicona"
    ]),
    ("Hogar y Organización", [
        "zapatero", "organizador", "estante", "repisa", "esquinero", "ducha",
        "bano", "cesto", "ropa", "funda", "cobertor", "sofa", "sillon", "sabana",
        "toalla", "limpia vidrios", "limpiavidrios", "mopa", "trapeador", "escobilla",
        "escoba", "aspiradora", "ventilador", "aire acondicionado", "calefactor",
        "humidificador", "plancha", "colgador", "gancho", "bolsa", "caja",
        "maleta", "roller", "bambu", "persiana", "cortina", "almohada", "cojin",
        "perchero", "tendedero", "lavadora", "secadora", "mata mosquitos", "insectos"
    ]),
]


def infer_category_rules(clean_title: str) -> str:
    txt = strip_accents(clean_title).lower()
    for cat, kws in CATEGORY_RULES:
        for kw in kws:
            if kw in txt:
                return cat
    return "Otros"


# =============================================================================
# 3. EVALUADORES COMPARATIVOS (NLP & RIESGO EVERGREEN: ANTES vs. DESPUES)
# =============================================================================
def evaluate_nlp_pipeline(texts_arr, y_arr, use_char_ngrams: bool):
    X_tr, X_te, y_tr, y_te = train_test_split(
        texts_arr, y_arr, test_size=0.20, stratify=y_arr, random_state=RANDOM_STATE
    )
    if use_char_ngrams:
        feats = FeatureUnion([
            ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000, sublinear_tf=True, stop_words=SPANISH_STOPWORDS)),
            ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=5000, sublinear_tf=True)),
        ])
    else:
        feats = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000, sublinear_tf=True, stop_words=SPANISH_STOPWORDS)

    pipe = Pipeline([
        ("tfidf", feats),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=0.8, class_weight="balanced", random_state=RANDOM_STATE),
            method="sigmoid",
            cv=3,
        )),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro")
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    return {
        "pipe": pipe,
        "cv_macro_f1": float(cv_f1.mean()),
        "test_acc": float(accuracy_score(y_te, preds)),
        "test_macro_f1": float(f1_score(y_te, preds, average="macro")),
    }


def evaluate_return_risk_evergreen(df_merged: pd.DataFrame, title_col: str, cat_col: str):
    """Replica exacta del clasificador Evergreen de ml_return_risk_classifier.py."""
    reliable = ["Falabella", "Cencosud", "Walmart"]
    seasonal_cats = {"Navidad y Estacional", "Librería y Escolar"}
    seasonal_regex = r"navidad|naviden|pascuero|guirnalda|piscina|playa|hamaca|cuaderno|escolar|ventilador|aire acondicionado"

    sub = df_merged[(df_merged["canal"].isin(reliable)) & (df_merged["estado_orden"] != "SIN_DATOS")].copy()
    txt = sub[title_col].fillna("").apply(lambda x: strip_accents(x).lower())
    is_seas = sub[cat_col].isin(seasonal_cats) | txt.str.contains(seasonal_regex, regex=True)
    sub["regimen"] = np.where(is_seas, "Estacional", "Evergreen")

    n_estacional = int((sub["regimen"] == "Estacional").sum())
    ev = sub[sub["regimen"] == "Evergreen"].copy()
    txt_ev = ev[title_col].fillna("").apply(lambda x: strip_accents(x).lower())

    ev["titulo_clean"] = txt_ev
    ev["mes_sin"] = np.sin(2 * np.pi * ev["mes"] / 12.0)
    ev["mes_cos"] = np.cos(2 * np.pi * ev["mes"] / 12.0)
    ev["es_temp_alta"] = ev["mes"].isin([1, 2, 5, 10, 11, 12]).astype(int)
    ev["longitud_titulo"] = txt_ev.str.len().astype(float)
    ev["flag_voluminoso"] = txt_ev.str.contains(r"roller|cortina|bicicleta|estante|zapatero|mueble|mancuerna|colchoneta|silla|240|220|180", regex=True).astype(int)
    ev["flag_fragil"] = txt_ev.str.contains(r"dispensador|vidrio|olla|sarten|lampara|foco|espejo|porcelana|termo|piedras|jarro|vaso|plato", regex=True).astype(int)
    ev["flag_electrico"] = txt_ev.str.contains(r"\bled\b|\busb\b|solar|electric|recargable|wifi|bluetooth|bateria|camara|video portero|celular", regex=True).astype(int)
    ev["flag_pack_set"] = txt_ev.str.contains(r"\bpack\b|\bset\b|\bkit\b|pcs|pzs|piezas", regex=True).astype(int)

    flags_total = int(ev[["flag_voluminoso", "flag_fragil", "flag_electrico"]].sum().sum())
    y = ev["es_incidencia"].astype(int).values
    tr_df, te_df, y_tr, y_te = train_test_split(ev, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    valid_tr = tr_df[(tr_df["es_valida"] == 1) & (tr_df["venta_bruta_clp"] > 0)]
    sku_med = valid_tr.groupby(title_col)["venta_bruta_clp"].median().to_dict()
    cat_med = valid_tr.groupby(cat_col)["venta_bruta_clp"].median().to_dict()
    gl_med = float(valid_tr["venta_bruta_clp"].median())

    for part in (tr_df, te_df):
        part["precio_catalogo_clp"] = [sku_med.get(p, cat_med.get(c, gl_med)) for p, c in zip(part[title_col], part[cat_col])]
        part["log_precio_catalogo"] = np.log1p(part["precio_catalogo_clp"])

    num_cols = [
        "log_precio_catalogo", "unidades_pack", "mes_sin", "mes_cos", "es_temp_alta",
        "longitud_titulo", "flag_voluminoso", "flag_fragil", "flag_electrico", "flag_pack_set",
    ]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["canal", cat_col]),
        ("txt", TfidfVectorizer(max_features=45, ngram_range=(1, 2), min_df=5, stop_words=["de", "con", "para", "en", "la", "el", "y", "los", "las", "del"]), "titulo_clean"),
    ])
    pipe_rf = Pipeline([
        ("prep", prep),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=8,
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(pipe_rf, tr_df, y_tr, cv=cv, scoring="roc_auc")
    pipe_rf.fit(tr_df, y_tr)
    prob = pipe_rf.predict_proba(te_df)[:, 1]
    return {
        "n_estacional": n_estacional,
        "n_evergreen": len(ev),
        "flags_activadas": flags_total,
        "cv_roc_auc": float(cv_auc.mean()),
        "test_roc_auc": float(roc_auc_score(y_te, prob)),
        "test_pr_auc": float(average_precision_score(y_te, prob)),
    }


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    d_prd = pd.read_csv(DATA_DIR / "dim_producto_anon.csv")
    fact = pd.read_csv(DATA_DIR / "fact_ventas_anon.csv")
    d_cal = pd.read_csv(DATA_DIR / "dim_calendario.csv")
    d_can = pd.read_csv(DATA_DIR / "dim_canal.csv")

    ord_by_sku = fact.groupby("sk_producto")["venta_id"].count().to_dict()

    # 1. Aplicar normalizador a todos los SKUs y auditar diferencias exactas
    d_prd["titulo_antes_clean"] = d_prd["producto_normalizado"].apply(lambda x: re.sub(r"\s+", " ", strip_accents(x).lower()).strip())
    res_norm = d_prd["producto_normalizado"].apply(normalize_text_with_diff)
    d_prd["titulo_despues_clean"] = [r[0] for r in res_norm]
    d_prd["cambios_lista"] = [r[1] for r in res_norm]
    d_prd["cambios_str"] = [", ".join(r[1]) for r in res_norm]
    d_prd["fue_corregido"] = d_prd["cambios_lista"].apply(lambda lst: len(lst) > 0)
    d_prd["titulo_despues_title"] = d_prd["titulo_despues_clean"].str.title()
    d_prd["ordenes_afectadas"] = d_prd["sk_producto"].map(ord_by_sku).fillna(0).astype(int)

    # 2. Reglas deterministas Antes vs. Despues
    d_prd["cat_reglas_antes"] = d_prd["titulo_antes_clean"].apply(infer_category_rules)
    d_prd["cat_reglas_despues"] = d_prd["titulo_despues_clean"].apply(infer_category_rules)
    d_prd["rescatado_de_otros"] = (d_prd["cat_reglas_antes"] == "Otros") & (d_prd["cat_reglas_despues"] != "Otros")

    skus_corregidos = int(d_prd["fue_corregido"].sum())
    tokens_corregidos = int(d_prd["cambios_lista"].apply(len).sum())
    ordenes_afectadas = int(d_prd.loc[d_prd["fue_corregido"], "ordenes_afectadas"].sum())

    uniq_antes = int(d_prd["titulo_antes_clean"].nunique())
    uniq_despues = int(d_prd["titulo_despues_clean"].nunique())
    skus_deduplicados = uniq_antes - uniq_despues

    otros_reglas_antes = int((d_prd["cat_reglas_antes"] == "Otros").sum())
    otros_reglas_despues = int((d_prd["cat_reglas_despues"] == "Otros").sum())
    rescatados_reglas = int(d_prd["rescatado_de_otros"].sum())
    ordenes_rescatadas_reglas = int(d_prd.loc[d_prd["rescatado_de_otros"], "ordenes_afectadas"].sum())

    if skus_corregidos == 0:
        print("=== VERIFICACION DE HIGIENE ORTOGRAFICA (CAPA 1 APLICADA EN ETL RAIZ) ===")
        print(f"  Catalogo actual: {len(d_prd):,} SKUs | 0 errores pendientes del diccionario auditado ({len(TYPO_DICTIONARY)} reglas).")
        print(f"  Auditoria historica preservada en: {OUT_AUDIT_CSV}")
        print(f"  Grafico Antes vs. Despues preservado en: {CHARTS_DIR / '13_ml_text_normalization_impact.png'}")
        # Correr prueba de estres de produccion sobre el modelo entrenado en catalogo limpio
        df_lab = d_prd[d_prd["categoria_inferida"] != "Otros"].copy().reset_index(drop=True)
        y_nlp = df_lab["categoria_inferida"].to_numpy(dtype=object)
        X_clean = df_lab["titulo_despues_clean"].to_numpy(dtype=object)
        nlp_wc = evaluate_nlp_pipeline(X_clean, y_nlp, use_char_ngrams=True)
        print(f"\n  NLP Word+Char sobre catalogo limpio: Test Acc={nlp_wc['test_acc']*100:.2f}% | Macro-F1={nlp_wc['test_macro_f1']:.4f} | CV={nlp_wc['cv_macro_f1']:.4f}")
        stress_titles = [
            ("kit depilacion lazer sin dolor recargable usb", "Belleza y Cuidado Personal"),
            ("mopa trapiador giratoria con balde escurridor", "Hogar y Organización"),
            ("audifonos inalambricos bluetooh gamer con microfno", "Tecnología y Electrónica"),
            ("picina inflable patio verano exterior 90 cm", "Jardín y Exterior"),
            ("masajedor cervical electrico recargable", "Belleza y Cuidado Personal"),
            ("bicileta aro 29 aluminio freno disco", "Deporte y Fitness"),
        ]
        pipe_prod = nlp_wc["pipe"]
        hits = 0
        print("\n=== PRUEBA DE ESTRES EN PRODUCCION (CAPA 1 + CAPA 2) ===")
        for raw_t, expected in stress_titles:
            t_fix = normalize_text(raw_t)
            pr = pipe_prod.predict_proba([t_fix])[0]
            pred_c, conf = pipe_prod.classes_[pr.argmax()], pr.max() * 100
            hits += int(pred_c == expected)
            print(f"  '{raw_t}' -> {pred_c:26s} ({conf:4.1f}%)")
        print(f"  Aciertos prueba de estres: {hits}/{len(stress_titles)}")
        return

    # Exportar CSV de auditoria 100% transparente
    audit_df = d_prd[d_prd["fue_corregido"]][[
        "sk_producto", "producto_normalizado", "titulo_despues_title",
        "cambios_str", "categoria_inferida", "cat_reglas_antes",
        "cat_reglas_despues", "rescatado_de_otros", "ordenes_afectadas",
    ]].rename(columns={
        "producto_normalizado": "titulo_antes",
        "titulo_despues_title": "titulo_despues",
        "cambios_str": "correcciones_aplicadas",
        "categoria_inferida": "categoria_dataset_original",
    }).sort_values(["rescatado_de_otros", "ordenes_afectadas"], ascending=[False, False])
    audit_df.to_csv(OUT_AUDIT_CSV, index=False, encoding="utf-8-sig")

    print("=== 1. AUDITORIA DE HIGIENE DEL CATALOGO (n=2,266 SKUs) ===")
    print(f"  Diccionario auditado:      {len(TYPO_DICTIONARY)} typos/truncamientos reales ({len(REJECTED_FALSE_POSITIVES)} falsos positivos rechazados)")
    print(f"  SKUs corregidos:           {skus_corregidos} SKUs ({tokens_corregidos} correcciones de palabras)")
    print(f"  Ordenes historicas limpias:{ordenes_afectadas} ordenes beneficiadas")
    print(f"  SKUs duplicados unificados:{skus_deduplicados} ({uniq_antes} -> {uniq_despues} titulos unicos)")
    print(f"  'Otros' por reglas:        {otros_reglas_antes} -> {otros_reglas_despues} ({rescatados_reglas} SKUs rescatados antes de ML | {ordenes_rescatadas_reglas} ordenes)")

    print("\nEjemplos de SKUs rescatados de 'Otros' SOLO por limpieza ortografica:")
    resc_examples = audit_df[audit_df["rescatado_de_otros"]][
        ["titulo_antes", "titulo_despues", "correcciones_aplicadas", "cat_reglas_despues", "ordenes_afectadas"]
    ]
    print(resc_examples.to_string(index=False))

    # 3. Experimento NLP (Antes vs. Despues) en Word-Only y Word+Char TF-IDF
    df_lab = d_prd[d_prd["categoria_inferida"] != "Otros"].copy().reset_index(drop=True)
    y_nlp = df_lab["categoria_inferida"].to_numpy(dtype=object)
    X_antes = df_lab["titulo_antes_clean"].to_numpy(dtype=object)
    X_despues = df_lab["titulo_despues_clean"].to_numpy(dtype=object)

    nlp_w_before = evaluate_nlp_pipeline(X_antes, y_nlp, use_char_ngrams=False)
    nlp_w_after = evaluate_nlp_pipeline(X_despues, y_nlp, use_char_ngrams=False)
    nlp_wc_before = evaluate_nlp_pipeline(X_antes, y_nlp, use_char_ngrams=True)
    nlp_wc_after = evaluate_nlp_pipeline(X_despues, y_nlp, use_char_ngrams=True)

    print("\n=== 2. IMPACTO EN MODELO NLP (LinearSVC Calibrado, Test 20% = 383 SKUs) ===")
    print(f"  Word-only TF-IDF  ANTES:   Test Acc={nlp_w_before['test_acc']*100:.2f}% | Macro-F1={nlp_w_before['test_macro_f1']:.4f} | CV={nlp_w_before['cv_macro_f1']:.4f}")
    print(f"  Word-only TF-IDF  DESPUES: Test Acc={nlp_w_after['test_acc']*100:.2f}% | Macro-F1={nlp_w_after['test_macro_f1']:.4f} | CV={nlp_w_after['cv_macro_f1']:.4f}")
    print(f"  Word+Char TF-IDF  ANTES:   Test Acc={nlp_wc_before['test_acc']*100:.2f}% | Macro-F1={nlp_wc_before['test_macro_f1']:.4f} | CV={nlp_wc_before['cv_macro_f1']:.4f}")
    print(f"  Word+Char TF-IDF  DESPUES: Test Acc={nlp_wc_after['test_acc']*100:.2f}% | Macro-F1={nlp_wc_after['test_macro_f1']:.4f} | CV={nlp_wc_after['cv_macro_f1']:.4f}")

    # Prueba de estres sobre 6 titulos nuevos con typos (Word-Only vs Capa 1+2)
    stress_titles = [
        ("kit depilacion lazer sin dolor recargable usb", "Belleza y Cuidado Personal"),
        ("mopa trapiador giratoria con balde escurridor", "Hogar y Organización"),
        ("audifonos inalambricos bluetooh gamer con microfno", "Tecnología y Electrónica"),
        ("picina inflable patio verano exterior 90 cm", "Jardín y Exterior"),
        ("masajedor cervical electrico recargable", "Belleza y Cuidado Personal"),
        ("bicileta aro 29 aluminio freno disco", "Deporte y Fitness"),
    ]
    p_w_raw = nlp_w_before["pipe"]
    p_w_norm = nlp_w_after["pipe"]
    p_wc_norm = nlp_wc_after["pipe"]

    print("\n=== 3. PRUEBA DE ESTRES EN PRODUCCION (6 TITULOS CON TYPOS) ===")
    stress_hits = {"word_antes": 0, "word_despues": 0, "word_char_despues": 0}
    for raw_t, expected in stress_titles:
        t_raw = strip_accents(raw_t).lower()
        t_fix = normalize_text(raw_t)
        pr1 = p_w_raw.predict_proba([t_raw])[0]
        pr2 = p_w_norm.predict_proba([t_fix])[0]
        pr3 = p_wc_norm.predict_proba([t_fix])[0]
        c1, cf1 = p_w_raw.classes_[pr1.argmax()], pr1.max() * 100
        c2, cf2 = p_w_norm.classes_[pr2.argmax()], pr2.max() * 100
        c3, cf3 = p_wc_norm.classes_[pr3.argmax()], pr3.max() * 100
        stress_hits["word_antes"] += int(c1 == expected)
        stress_hits["word_despues"] += int(c2 == expected)
        stress_hits["word_char_despues"] += int(c3 == expected)
        print(f"  '{raw_t}'")
        print(f"    Word-only SIN limpiar: {c1:26s} ({cf1:4.1f}%) | Word-only LIMPIO: {c2:26s} ({cf2:4.1f}%) | Capa 1+2: {c3:26s} ({cf3:4.1f}%)")
    print(f"  Aciertos prueba de estres: Word SIN limpiar={stress_hits['word_antes']}/6 | Word LIMPIO={stress_hits['word_despues']}/6 | Capa 1+2={stress_hits['word_char_despues']}/6")

    # 4. Experimento Riesgo de Devolucion Evergreen (Antes vs. Despues)
    df_m = (
        fact.merge(d_cal, on="fecha_key")
        .merge(d_can, on="sk_canal")
        .merge(d_prd[["sk_producto", "producto_normalizado", "titulo_despues_title", "categoria_inferida", "cat_reglas_despues"]], on="sk_producto")
    )
    # Actualizar solo los 'Otros' rescatados por reglas tras normalizacion
    df_m["categoria_limpia"] = np.where(
        (df_m["categoria_inferida"] == "Otros") & (df_m["cat_reglas_despues"] != "Otros"),
        df_m["cat_reglas_despues"],
        df_m["categoria_inferida"],
    )

    risk_before = evaluate_return_risk_evergreen(df_m, "producto_normalizado", "categoria_inferida")
    risk_after = evaluate_return_risk_evergreen(df_m, "titulo_despues_title", "categoria_limpia")

    print("\n=== 4. IMPACTO EN MODELO DE RIESGO DE DEVOLUCION (EVERGREEN RF) ===")
    print(f"  ANTES:   Estacionales={risk_before['n_estacional']} | Evergreen={risk_before['n_evergreen']} | Flags={risk_before['flags_activadas']} | CV AUC={risk_before['cv_roc_auc']:.4f} | Test ROC-AUC={risk_before['test_roc_auc']:.4f} | PR-AUC={risk_before['test_pr_auc']:.4f}")
    print(f"  DESPUES: Estacionales={risk_after['n_estacional']} | Evergreen={risk_after['n_evergreen']} | Flags={risk_after['flags_activadas']} | CV AUC={risk_after['cv_roc_auc']:.4f} | Test ROC-AUC={risk_after['test_roc_auc']:.4f} | PR-AUC={risk_after['test_pr_auc']:.4f}")

    # 5. Grafico 13: Impacto Antes vs. Despues
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=150, gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Impacto en Higiene del Catalogo
    hyg_labels = [
        "SKUs duplicados\nunificados",
        "SKUs rescatados de\n'Otros' (solo reglas)",
        "Falsos positivos\nevitados (auditoria)",
        "SKUs con ortografia\ncorregida",
        "Ordenes historicas\nbeneficiadas",
    ]
    hyg_vals = [
        skus_deduplicados,
        rescatados_reglas,
        len(REJECTED_FALSE_POSITIVES),
        skus_corregidos,
        ordenes_afectadas,
    ]
    hyg_cols = ["#6366F1", "#10B981", "#F59E0B", "#2563EB", "#0EA5E9"]
    bars_a = ax1.barh(hyg_labels, hyg_vals, color=hyg_cols, edgecolor="#0F172A", linewidth=0.6)
    for b in bars_a:
        ax1.text(b.get_width() + max(hyg_vals) * 0.02, b.get_y() + b.get_height() / 2,
                 f"{int(b.get_width())}", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax1.set_xlim(0, max(hyg_vals) * 1.18)
    ax1.set_title("A) Higiene de Datos y Auditoria (Capa 1 Preventiva)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Cantidad de Registros / Casos")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Comparativa Metricas ML Antes vs. Despues (%)
    metrics_labels = [
        "NLP Word-Only\n(Test Macro-F1)",
        "NLP Word+Char\n(Test Macro-F1)",
        "NLP Word+Char\n(Test Accuracy)",
        "Prueba Estres Typos\n(Word-Only %)",
        "Riesgo Evergreen RF\n(Test ROC-AUC)",
    ]
    vals_before = [
        nlp_w_before["test_macro_f1"] * 100,
        nlp_wc_before["test_macro_f1"] * 100,
        nlp_wc_before["test_acc"] * 100,
        stress_hits["word_antes"] / len(stress_titles) * 100,
        risk_before["test_roc_auc"] * 100,
    ]
    vals_after = [
        nlp_w_after["test_macro_f1"] * 100,
        nlp_wc_after["test_macro_f1"] * 100,
        nlp_wc_after["test_acc"] * 100,
        stress_hits["word_despues"] / len(stress_titles) * 100,
        risk_after["test_roc_auc"] * 100,
    ]

    x = np.arange(len(metrics_labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, vals_before, w, label="Antes (Texto Crudo)", color="#94A3B8", edgecolor="#0F172A", lw=0.6)
    b2 = ax2.bar(x + w / 2, vals_after, w, label="Despues (Normalizador Auditado)", color="#10B981", edgecolor="#0F172A", lw=0.6)

    for r1, r2 in zip(b1, b2):
        ax2.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 1.2, f"{r1.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, color="#475569", fontweight="bold")
        delta = r2.get_height() - r1.get_height()
        d_txt = f"{r2.get_height():.1f}%\n({delta:+.1f})" if abs(delta) >= 0.05 else f"{r2.get_height():.1f}%\n(=)"
        ax2.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 1.2, d_txt, ha="center", va="bottom", fontsize=7.8, color="#065F46", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_labels, fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Desempeno (%)")
    ax2.set_title("B) Experimento Antes vs. Despues en Modelos ML", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.8)

    fig.suptitle(
        f"Impacto de la Normalizacion Ortografica Preventiva ({len(TYPO_DICTIONARY)} Typos Auditados | {rescatados_reglas} SKUs Rescatados Antes de ML)",
        fontsize=12.6, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(CHARTS_DIR / "13_ml_text_normalization_impact.png")
    plt.close(fig)
    print(f"\nExportado: {OUT_AUDIT_CSV}")
    print(f"Grafico:   {CHARTS_DIR / '13_ml_text_normalization_impact.png'}")


if __name__ == "__main__":
    main()
