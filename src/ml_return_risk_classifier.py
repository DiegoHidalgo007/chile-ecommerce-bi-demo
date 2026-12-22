# -*- coding: utf-8 -*-
"""
Modulo de Machine Learning (Supervisado): Prediccion de Riesgo de Devolucion / Incidencia
con Separacion de Regimenes (Evergreen vs. Estacional Puro).

Por que separar regimenes:
  - Los productos estacionales puros (Navidad, Escolar, Verano/Piscina) tienen una tasa
    de incidencia casi 50% menor (6.7% vs 11.5% en Evergreen) y solo se venden en ventanas
    cortas. Mezclarlos sesga los coeficientes del catalogo permanente (ej. 'led', 'luces').
  - Arquitectura resultante:
      1. Enrutador de Regimen: deriva productos Estacionales a regla de ventana comercial.
      2. Clasificador Evergreen (Logistic Regression vs Random Forest, sin data leakage):
         entrena y evalua exclusivamente sobre catalogo permanente (n=4.591).

Uso: python src/ml_return_risk_classifier.py
"""

import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
CHARTS_DIR = ROOT / "assets" / "charts"
OUT_CSV = DATA_DIR / "catalogo_scoring_riesgo_ml.csv"

RELIABLE_CHANNELS = ["Falabella", "Cencosud", "Walmart"]
SEASONAL_CATS = {"Navidad y Estacional", "Librería y Escolar"}
SEASONAL_REGEX = r"navidad|naviden|pascuero|guirnalda|piscina|playa|hamaca|cuaderno|escolar|ventilador|aire acondicionado"
RANDOM_STATE = 42


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn")


def tag_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Clasifica cada registro en 'Estacional' vs 'Evergreen' antes de modelar."""
    out = df.copy()
    txt = out["producto_normalizado"].fillna("").apply(lambda x: strip_accents(x).lower())
    is_seas = out["categoria_inferida"].isin(SEASONAL_CATS) | txt.str.contains(SEASONAL_REGEX, regex=True)
    out["regimen"] = np.where(is_seas, "Estacional", "Evergreen")
    return out


def add_pre_dispatch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega variables 100% conocidas ANTES de despachar una orden (cero data leakage)."""
    out = df.copy()
    txt = out["producto_normalizado"].fillna("").apply(lambda x: strip_accents(x).lower())

    out["titulo_clean"] = txt
    out["mes_sin"] = np.sin(2 * np.pi * out["mes"] / 12.0)
    out["mes_cos"] = np.cos(2 * np.pi * out["mes"] / 12.0)
    out["es_temp_alta"] = out["mes"].isin([1, 2, 5, 10, 11, 12]).astype(int)
    out["longitud_titulo"] = txt.str.len().astype(float)

    out["flag_voluminoso"] = txt.str.contains(
        r"roller|cortina|bicicleta|estante|zapatero|mueble|mancuerna|colchoneta|silla|240|220|180",
        regex=True,
    ).astype(int)
    out["flag_fragil"] = txt.str.contains(
        r"dispensador|vidrio|olla|sarten|lampara|foco|espejo|porcelana|termo|piedras|jarro|vaso|plato",
        regex=True,
    ).astype(int)
    out["flag_electrico"] = txt.str.contains(
        r"\bled\b|\busb\b|solar|electric|recargable|wifi|bluetooth|bateria|camara|video portero|celular",
        regex=True,
    ).astype(int)
    out["flag_pack_set"] = txt.str.contains(r"\bpack\b|\bset\b|\bkit\b|pcs|pzs|piezas", regex=True).astype(int)
    return out


def fit_catalog_price_map(train_df: pd.DataFrame):
    valid_tr = train_df[(train_df["es_valida"] == 1) & (train_df["venta_bruta_clp"] > 0)]
    sku_med = valid_tr.groupby("producto_normalizado")["venta_bruta_clp"].median().to_dict()
    cat_med = valid_tr.groupby("categoria_inferida")["venta_bruta_clp"].median().to_dict()
    global_med = float(valid_tr["venta_bruta_clp"].median())
    return sku_med, cat_med, global_med


def apply_catalog_price(df: pd.DataFrame, sku_med: dict, cat_med: dict, global_med: float) -> pd.DataFrame:
    out = df.copy()
    out["precio_catalogo_clp"] = [
        sku_med.get(p, cat_med.get(c, global_med))
        for p, c in zip(out["producto_normalizado"], out["categoria_inferida"])
    ]
    out["log_precio_catalogo"] = np.log1p(out["precio_catalogo_clp"])
    return out


def build_preprocessor():
    num_cols = [
        "log_precio_catalogo",
        "unidades_pack",
        "mes_sin",
        "mes_cos",
        "es_temp_alta",
        "longitud_titulo",
        "flag_voluminoso",
        "flag_fragil",
        "flag_electrico",
        "flag_pack_set",
    ]
    cat_cols = ["canal", "categoria_inferida"]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("txt", TfidfVectorizer(max_features=45, ngram_range=(1, 2), min_df=5, stop_words=["de", "con", "para", "en", "la", "el", "y", "los", "las", "del"]), "titulo_clean"),
        ]
    )


def seasonal_window_rule(titulo: str, categoria: str) -> str:
    t = strip_accents(titulo).lower()
    if categoria == "Navidad y Estacional" or any(k in t for k in ["navidad", "naviden", "pascuero", "guirnalda"]):
        return "Regla Estacional Navidad: activar stock en Oct, escalar Nov y cortar pauta 12-Dic (evitar devoluciones post-24 Dic)"
    if categoria == "Librería y Escolar" or any(k in t for k in ["cuaderno", "escolar"]):
        return "Regla Estacional Escolar: activar fines Ene -> pico Feb -> liquidar 1ª quincena Mar"
    return "Regla Estacional Verano: activar Nov -> pico Dic-Ene -> cortar reposicion en Feb"


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    fact = pd.read_csv(DATA_DIR / "fact_ventas_anon.csv")
    d_cal = pd.read_csv(DATA_DIR / "dim_calendario.csv")
    d_can = pd.read_csv(DATA_DIR / "dim_canal.csv")
    d_prd = pd.read_csv(DATA_DIR / "dim_producto_anon.csv")

    df = (
        fact.merge(d_cal, on="fecha_key")
        .merge(d_can, on="sk_canal")
        .merge(d_prd, on="sk_producto")
    )

    sub_all = df[(df["canal"].isin(RELIABLE_CHANNELS)) & (df["estado_orden"] != "SIN_DATOS")].copy()
    sub_all = tag_regime(sub_all)

    print("=== SEPARACION DE REGIMENES (EVERGREEN vs ESTACIONAL) ===")
    reg_sum = sub_all.groupby("regimen")["es_incidencia"].agg(["count", "sum", "mean"])
    print(reg_sum.to_string())

    # Entrenar modelo supervisado SOLO en catalogo EVERGREEN (sin sesgo de Navidad/Escolar/Verano)
    ev = sub_all[sub_all["regimen"] == "Evergreen"].copy()
    ev = add_pre_dispatch_features(ev)
    y = ev["es_incidencia"].astype(int).values

    tr_df, te_df, y_train, y_test = train_test_split(
        ev, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    sku_m, cat_m, gl_m = fit_catalog_price_map(tr_df)
    tr_df = apply_catalog_price(tr_df, sku_m, cat_m, gl_m)
    te_df = apply_catalog_price(te_df, sku_m, cat_m, gl_m)

    pipe_lr = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(class_weight="balanced", C=0.4, max_iter=1000, random_state=RANDOM_STATE)),
    ])
    pipe_rf = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_lr = cross_val_score(pipe_lr, tr_df, y_train, cv=cv, scoring="roc_auc")
    cv_rf = cross_val_score(pipe_rf, tr_df, y_train, cv=cv, scoring="roc_auc")

    pipe_lr.fit(tr_df, y_train)
    pipe_rf.fit(tr_df, y_train)

    prob_lr = pipe_lr.predict_proba(te_df)[:, 1]
    prob_rf = pipe_rf.predict_proba(te_df)[:, 1]

    auc_lr = roc_auc_score(y_test, prob_lr)
    auc_rf = roc_auc_score(y_test, prob_rf)
    pr_lr = average_precision_score(y_test, prob_lr)
    pr_rf = average_precision_score(y_test, prob_rf)
    base_rate = float(y_test.mean())

    print(f"\n=== MODELO EVERGREEN PURO (n={len(ev):,}, Test 20%={len(te_df)}) ===")
    print(f"Tasa base real Evergreen: {base_rate*100:.2f}% (vs Estacional: {reg_sum.loc['Estacional','mean']*100:.2f}%)")
    print(f"Logistic Regression | CV ROC-AUC: {cv_lr.mean():.3f} +/- {cv_lr.std():.3f} | Test ROC-AUC: {auc_lr:.3f} | Test PR-AUC: {pr_lr:.3f}")
    print(f"Random Forest       | CV ROC-AUC: {cv_rf.mean():.3f} +/- {cv_rf.std():.3f} | Test ROC-AUC: {auc_rf:.3f} | Test PR-AUC: {pr_rf:.3f}")

    best_name, best_pipe, best_prob = ("Random Forest", pipe_rf, prob_rf) if auc_rf >= auc_lr else ("Logistic Regression", pipe_lr, prob_lr)
    pred_05 = (best_prob >= 0.50).astype(int)
    print(f"Campeon Evergreen: {best_name} | Umbral 0.50 -> Precision={precision_score(y_test, pred_05):.3f} | Recall={recall_score(y_test, pred_05):.3f} | F1={f1_score(y_test, pred_05):.3f}")

    # Validacion temporal Evergreen (2023-2024 -> 2025)
    tr_t = ev[ev["anio"] < 2025].copy()
    te_t = ev[ev["anio"] == 2025].copy()
    sm_t, cm_t, gm_t = fit_catalog_price_map(tr_t)
    tr_t = apply_catalog_price(tr_t, sm_t, cm_t, gm_t)
    te_t = apply_catalog_price(te_t, sm_t, cm_t, gm_t)
    pipe_rf_t = Pipeline([("prep", build_preprocessor()), ("clf", RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=8, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1))])
    pipe_rf_t.fit(tr_t, tr_t["es_incidencia"].values)
    auc_rf_temp = roc_auc_score(te_t["es_incidencia"].values, pipe_rf_t.predict_proba(te_t)[:, 1])
    print(f"Validacion Temporal Evergreen (Train 2023-24 -> Test 2025) RF ROC-AUC: {auc_rf_temp:.3f}")

    # Semaforo Evergreen en Test
    p40, p80 = np.quantile(best_prob, [0.40, 0.80])
    bands = pd.cut(best_prob, bins=[-0.01, p40, p80, 1.01], labels=["Verde (Bajo)", "Amarillo (Medio)", "Rojo (Alto)"])
    sem_stats = pd.DataFrame({"banda": bands, "real": y_test, "prob": best_prob}).groupby("banda", observed=False, as_index=False).agg(
        ordenes=("real", "count"),
        incidencias=("real", "sum"),
        tasa_real_pct=("real", lambda s: s.mean() * 100),
        prob_prom_pct=("prob", lambda s: s.mean() * 100),
    )
    print("\n=== SEMAFORO EVERGREEN EN TEST ===")
    print(sem_stats.to_string(index=False))

    # --- Grafico 09: ROC + PR + Semaforo (Modelo Evergreen Puro) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=150)

    fpr_lr, tpr_lr, _ = roc_curve(y_test, prob_lr)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, prob_rf)
    ax1.plot(fpr_lr, tpr_lr, lw=2.2, color="#2563EB", label=f"Logistic Reg. (AUC={auc_lr:.3f})")
    ax1.plot(fpr_rf, tpr_rf, lw=2.2, color="#10B981", label=f"Random Forest (AUC={auc_rf:.3f})")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", label="Azar (AUC=0.500)")
    ax1.set_title("A) Curva ROC Evergreen (Test 20%)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Tasa Falsos Positivos (FPR)")
    ax1.set_ylabel("Tasa Verdaderos Positivos (Recall)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    p_lr_c, r_lr_c, _ = precision_recall_curve(y_test, prob_lr)
    p_rf_c, r_rf_c, _ = precision_recall_curve(y_test, prob_rf)
    ax2.plot(r_lr_c, p_lr_c, lw=2.2, color="#2563EB", label=f"Logistic Reg. (PR-AUC={pr_lr:.3f})")
    ax2.plot(r_rf_c, p_rf_c, lw=2.2, color="#10B981", label=f"Random Forest (PR-AUC={pr_rf:.3f})")
    ax2.axhline(base_rate, linestyle="--", color="#94A3B8", label=f"Baseline Evergreen ({base_rate*100:.1f}%)")
    ax2.set_title("B) Precision-Recall (Sin Sesgo Estacional)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Recall (% incidencias detectadas)")
    ax2.set_ylabel("Precision (% alertas correctas)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    bars = ax3.bar(sem_stats["banda"], sem_stats["tasa_real_pct"], color=["#10B981", "#F59E0B", "#DC2626"], edgecolor="#0F172A", width=0.58)
    ax3.axhline(base_rate * 100, linestyle="--", color="#475569", lw=1.2, label=f"Promedio Evergreen ({base_rate*100:.1f}%)")
    for b, n_o in zip(bars, sem_stats["ordenes"]):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}%\n(n={n_o})", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax3.set_title(f"C) Semaforo Evergreen ({best_name})", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Tasa Real de Incidencia Observada (%)")
    ax3.set_ylim(0, sem_stats["tasa_real_pct"].max() * 1.32)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(f"Modelo de Riesgo de Devolucion — Catalogo Evergreen Puro (n={len(ev):,} | Estacionales separados: n={(sub_all['regimen']=='Estacional').sum()})", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(CHARTS_DIR / "09_ml_return_risk_roc_pr_cm.png")
    plt.close(fig)

    # --- Grafico 10: Drivers Evergreen (ya sin contaminacion de 'navidad') ---
    feat_names = pipe_lr.named_steps["prep"].get_feature_names_out()
    clean_fnames = [
        fn.replace("num__", "").replace("cat__categoria_inferida_", "Cat: ").replace("cat__canal_", "Canal: ").replace("txt__", "Texto: ")
        for fn in feat_names
    ]
    coefs = pipe_lr.named_steps["clf"].coef_[0]
    df_coef = pd.DataFrame({"feature": clean_fnames, "coef": coefs})
    df_lr_plot = pd.concat([df_coef.sort_values("coef").head(7), df_coef.sort_values("coef", ascending=False).head(7)]).sort_values("coef")
    df_rf_plot = pd.DataFrame({"feature": clean_fnames, "imp": pipe_rf.named_steps["clf"].feature_importances_}).sort_values("imp").tail(14)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=150)
    ax1.barh(df_lr_plot["feature"], df_lr_plot["coef"], color=["#DC2626" if v > 0 else "#10B981" for v in df_lr_plot["coef"]], edgecolor="#0F172A", lw=0.5)
    ax1.axvline(0, color="#334155", lw=1.0)
    ax1.set_title("A) Logistic Regression Evergreen: Riesgo (+Rojo) vs Proteccion (-Verde)", fontsize=10.3, fontweight="bold")
    ax1.set_xlabel("Coeficiente Log-Odds (sin sesgo de Navidad/Estacionales)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    ax2.barh(df_rf_plot["feature"], df_rf_plot["imp"] * 100, color="#2563EB", edgecolor="#0F172A", lw=0.5)
    ax2.set_title("B) Random Forest Evergreen: Top 14 Variables Mas Importantes (%)", fontsize=10.3, fontweight="bold")
    ax2.set_xlabel("Importancia Relativa (%)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Drivers Puros de Riesgo de Devolucion en Catalogo Permanente (Evergreen)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(CHARTS_DIR / "10_ml_return_risk_drivers.png")
    plt.close(fig)

    # --- Scoring final de catalogo (Evergreen con ML + Estacional con regla de ventana) ---
    sm_all, cm_all, gm_all = fit_catalog_price_map(ev)
    ev_all = apply_catalog_price(ev, sm_all, cm_all, gm_all)
    best_pipe.fit(ev_all, y)

    sku_all = (
        sub_all.groupby(["sk_producto", "producto_normalizado", "categoria_inferida", "regimen"], as_index=False)
        .agg(
            canal=("canal", lambda s: s.mode().iloc[0]),
            mes=("mes", "median"),
            unidades_pack=("unidades_pack", "median"),
            ordenes_hist=("venta_id", "count"),
            tasa_inc_hist=("es_incidencia", "mean"),
        )
    )
    sku_all["mes"] = sku_all["mes"].round().astype(int).clip(1, 12)
    sku_all = apply_catalog_price(sku_all, sm_all, cm_all, gm_all)
    sku_all = add_pre_dispatch_features(sku_all)

    is_ev_sku = sku_all["regimen"] == "Evergreen"
    sku_all["prob_riesgo_ml"] = np.nan
    sku_all.loc[is_ev_sku, "prob_riesgo_ml"] = best_pipe.predict_proba(sku_all.loc[is_ev_sku])[:, 1]
    sku_all["semaforo_riesgo"] = "Estacional (Usar Regla de Ventana)"
    sku_all.loc[is_ev_sku, "semaforo_riesgo"] = pd.cut(
        sku_all.loc[is_ev_sku, "prob_riesgo_ml"],
        bins=[-0.01, p40, p80, 1.01],
        labels=["Verde (Bajo)", "Amarillo (Medio)", "Rojo (Alto)"],
    ).astype(str)
    sku_all[[
        "sk_producto", "producto_normalizado", "categoria_inferida", "regimen", "canal",
        "precio_catalogo_clp", "ordenes_hist", "tasa_inc_hist", "prob_riesgo_ml", "semaforo_riesgo"
    ]].sort_values(["regimen", "prob_riesgo_ml"], ascending=[True, False]).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # --- Simulacion pre-lanzamiento: 4 Evergreen + 1 Estacional interceptado por enrutador ---
    print("\n=== SIMULACION PRE-LANZAMIENTO CON ENRUTADOR DE REGIMEN ===")
    nuevos = pd.DataFrame([
        {"producto_normalizado": "Depiladora Facial Portatil Usb Recargable", "categoria_inferida": "Belleza y Cuidado Personal", "canal": "Walmart", "precio_catalogo_clp": 14990, "mes": 4, "unidades_pack": 1},
        {"producto_normalizado": "Estante Organizador De Bano 3 Niveles", "categoria_inferida": "Hogar y Organización", "canal": "Walmart", "precio_catalogo_clp": 15990, "mes": 4, "unidades_pack": 1},
        {"producto_normalizado": "Cortina Roller Duo Zebra 240x240cm", "categoria_inferida": "Hogar y Organización", "canal": "Falabella", "precio_catalogo_clp": 44990, "mes": 6, "unidades_pack": 1},
        {"producto_normalizado": "Dispensador Filtro Agua Piedras 16L Vidrio", "categoria_inferida": "Cocina y Electrodomésticos", "canal": "Falabella", "precio_catalogo_clp": 29990, "mes": 5, "unidades_pack": 1},
        {"producto_normalizado": "Guirnalda Luces Navidad 600 Led 40 Metros", "categoria_inferida": "Navidad y Estacional", "canal": "Falabella", "precio_catalogo_clp": 22990, "mes": 11, "unidades_pack": 1},
    ])
    nuevos = tag_regime(nuevos)
    nuevos = add_pre_dispatch_features(nuevos)
    nuevos["log_precio_catalogo"] = np.log1p(nuevos["precio_catalogo_clp"])

    for idx_r, r in nuevos.iterrows():
        nm, ch, cat, reg = r["producto_normalizado"], r["canal"], r["categoria_inferida"], r["regimen"]
        if reg == "Estacional":
            print(f"  [ESTACIONAL] {nm[:38]:38s} [{ch:9s}] -> {seasonal_window_rule(nm, cat)}")
        else:
            pr = float(best_pipe.predict_proba(nuevos.loc[[idx_r]])[0, 1])
            sem = "ROJO (Alto - Bloquear COD / Revisar)" if pr >= p80 else ("AMARILLO (Medio - Confirmar WA)" if pr >= p40 else "VERDE (Bajo - Apto para escalar)")
            print(f"  [EVERGREEN ] {nm[:38]:38s} [{ch:9s}] -> Score ML: {pr*100:4.1f}% | {sem}")


if __name__ == "__main__":
    main()
