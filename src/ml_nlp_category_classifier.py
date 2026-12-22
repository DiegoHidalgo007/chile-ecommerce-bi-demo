# -*- coding: utf-8 -*-
"""
Modulo de Machine Learning (NLP): Categorizacion Automatica de Productos por Titulo.
- Entrena a nivel SKU UNICO (dim_producto_anon.csv, excluyendo 'Otros') para evitar
  duplicate-SKU leakage y medir generalizacion real sobre productos nunca vistos.
- Combina TF-IDF de palabras (1-2 gramas) + n-gramas de caracteres (char_wb 3-5)
  via FeatureUnion para tolerar errores de tipeo y plurales en espanol.
- Compara 3 modelos clasicos de NLP: MultinomialNB, LogisticRegression y LinearSVC calibrado.
- Aplica el modelo campeon sobre los ~354 SKUs en 'Otros' con umbral de confianza
  (Human-in-the-Loop) para rescatar catalogo automaticamente.

Uso: python src/ml_nlp_category_classifier.py
"""

import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
CHARTS_DIR = ROOT / "assets" / "charts"
OUT_CSV = DATA_DIR / "otros_reclasificados_nlp.csv"

RANDOM_STATE = 42
CONFIDENCE_THRESHOLD = 0.45

SPANISH_STOPWORDS = [
    "de", "la", "el", "en", "y", "a", "los", "las", "del", "con", "para",
    "por", "un", "una", "al", "lo", "su", "sin", "sobre", "entre", "x",
]


def clean_text(s: str) -> str:
    txt = "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn")
    return txt.lower().strip()


def build_text_features():
    return FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=3000,
                sublinear_tf=True,
                stop_words=SPANISH_STOPWORDS,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=5000,
                sublinear_tf=True,
            ),
        ),
    ])


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    d_prd = pd.read_csv(DATA_DIR / "dim_producto_anon.csv")
    fact = pd.read_csv(DATA_DIR / "fact_ventas_anon.csv")

    # Agregar ventas por SKU solo para reportar impacto comercial de 'Otros'
    sku_sales = fact.groupby("sk_producto", as_index=False).agg(
        ordenes_validas=("es_valida", "sum"),
        venta_bruta_clp=("venta_bruta_clp", "sum"),
        ganancia_neta_clp=("ganancia_neta_clp", "sum"),
    )
    prd = d_prd.merge(sku_sales, on="sk_producto", how="left")
    prd["titulo_clean"] = prd["producto_normalizado"].apply(clean_text)

    df_labeled = prd[prd["categoria_inferida"] != "Otros"].copy().reset_index(drop=True)
    df_otros = prd[prd["categoria_inferida"] == "Otros"].copy().reset_index(drop=True)

    X = df_labeled["titulo_clean"].to_numpy(dtype=object)
    y = df_labeled["categoria_inferida"].to_numpy(dtype=object)
    classes = sorted(df_labeled["categoria_inferida"].unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    models = {
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", build_text_features()),
            ("clf", MultinomialNB(alpha=0.25)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", build_text_features()),
            ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "LinearSVC (Calibrado)": Pipeline([
            ("tfidf", build_text_features()),
            ("clf", CalibratedClassifierCV(
                LinearSVC(C=0.8, class_weight="balanced", random_state=RANDOM_STATE),
                method="sigmoid",
                cv=3,
            )),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    print(f"=== ENTRENAMIENTO NLP A NIVEL SKU UNICO (n_train={len(X_train)}, n_test={len(X_test)}, {len(classes)} clases) ===")
    for name, pipe in models.items():
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1_mac = f1_score(y_test, preds, average="macro")
        f1_w = f1_score(y_test, preds, average="weighted")
        results[name] = {
            "pipe": pipe,
            "preds": preds,
            "cv_macro_f1": float(cv_f1.mean()),
            "cv_std": float(cv_f1.std()),
            "acc": float(acc),
            "macro_f1": float(f1_mac),
            "weighted_f1": float(f1_w),
        }
        print(f"  {name:24s} | CV Macro-F1: {cv_f1.mean():.3f} +/- {cv_f1.std():.3f} | Test Acc: {acc*100:5.1f}% | Macro-F1: {f1_mac:.3f} | Weighted-F1: {f1_w:.3f}")

    best_name = max(results.keys(), key=lambda k: results[k]["macro_f1"])
    best_res = results[best_name]
    print(f"\nModelo campeon NLP (por Test Macro-F1): {best_name}")
    print("\n=== REPORTE POR CATEGORIA (TEST 20%) ===")
    rep_dict = classification_report(y_test, best_res["preds"], labels=classes, output_dict=True, zero_division=0)
    print(classification_report(y_test, best_res["preds"], labels=classes, digits=3, zero_division=0))

    # --- Grafico 11: Matriz de Confusion Normalizada + F1 por Categoria ---
    cm = confusion_matrix(y_test, best_res["preds"], labels=classes)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    short_c = [c.split(" y ")[0][:14] for c in classes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=150, gridspec_kw={"width_ratios": [1.25, 1.0]})
    im = ax1.imshow(cm_norm * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(range(len(classes))); ax1.set_xticklabels(short_c, rotation=45, ha="right", fontsize=8.2, fontweight="bold")
    ax1.set_yticks(range(len(classes))); ax1.set_yticklabels(short_c, fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Categoria Predicha por NLP")
    ax1.set_ylabel("Categoria Real")
    ax1.set_title(f"A) Matriz de Confusion Normalizada (%) — {best_name}", fontsize=11, fontweight="bold", pad=10)
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j] * 100
            if val >= 5 or i == j:
                ax1.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=7.2, fontweight="bold" if i == j else "normal", color="#FFFFFF" if val > 55 else "#0F172A")
    fig.colorbar(im, ax=ax1, fraction=0.035, pad=0.02, label="% Recall por fila")

    # Panel B: F1 por categoria
    f1_per_cat = [rep_dict[c]["f1-score"] * 100 for c in classes]
    sup_per_cat = [int(rep_dict[c]["support"]) for c in classes]
    order_idx = np.argsort(f1_per_cat)
    y_ord = [classes[i] for i in order_idx]
    f_ord = [f1_per_cat[i] for i in order_idx]
    s_ord = [sup_per_cat[i] for i in order_idx]
    cols_bar = ["#10B981" if v >= 80 else ("#2563EB" if v >= 65 else "#F59E0B") for v in f_ord]
    bars = ax2.barh(y_ord, f_ord, color=cols_bar, edgecolor="#0F172A", linewidth=0.5)
    ax2.axvline(best_res["macro_f1"] * 100, color="#DC2626", linestyle="--", lw=1.2, label=f"Macro-F1 Global ({best_res['macro_f1']*100:.1f}%)")
    for b, sp in zip(bars, s_ord):
        ax2.text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}% (n={sp})", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("F1-Score en Test (%)")
    ax2.set_title("B) Desempeno F1 por Categoria (SKUs Nunca Vistos)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(f"Clasificacion Automatica de Productos con NLP (Word + Char TF-IDF | Test Acc={best_res['acc']*100:.1f}%, Macro-F1={best_res['macro_f1']:.3f})", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(CHARTS_DIR / "11_ml_nlp_confusion_and_f1.png")
    plt.close(fig)

    # --- Re-entrenar campeon con 100% de SKUs etiquetados y rescatar 'Otros' ---
    final_pipe = best_res["pipe"]
    final_pipe.fit(X, y)

    probs_otros = final_pipe.predict_proba(df_otros["titulo_clean"].tolist())
    pred_idx = probs_otros.argmax(axis=1)
    pred_cats = final_pipe.classes_[pred_idx]
    max_conf = probs_otros.max(axis=1)

    df_otros["categoria_predicha_nlp"] = pred_cats
    df_otros["confianza_nlp"] = np.round(max_conf, 4)
    df_otros["accion_nlp"] = np.where(
        max_conf >= CONFIDENCE_THRESHOLD,
        "Auto-Reclasificar",
        "Revision Humana (Baja Confianza)",
    )

    out_cols = [
        "sk_producto", "producto_normalizado", "ordenes_validas", "venta_bruta_clp",
        "ganancia_neta_clp", "categoria_predicha_nlp", "confianza_nlp", "accion_nlp"
    ]
    df_otros[out_cols].sort_values(["accion_nlp", "confianza_nlp"], ascending=[True, False]).to_csv(
        OUT_CSV, index=False, encoding="utf-8-sig"
    )

    auto_df = df_otros[df_otros["accion_nlp"] == "Auto-Reclasificar"]
    pct_skus_res = len(auto_df) / len(df_otros) * 100
    pct_vta_res = auto_df["venta_bruta_clp"].sum() / max(df_otros["venta_bruta_clp"].sum(), 1) * 100
    print(f"\n=== RESCATE DE CATALOGO 'OTROS' (n={len(df_otros)} SKUs, umbral confianza >= {CONFIDENCE_THRESHOLD*100:.0f}%) ===")
    print(f"  Auto-Reclasificados: {len(auto_df)} SKUs ({pct_skus_res:.1f}%) | Venta rescatada: {pct_vta_res:.1f}% de 'Otros'")
    print(f"  Revision Humana:     {len(df_otros) - len(auto_df)} SKUs ({100 - pct_skus_res:.1f}%)")
    print("\nEjemplos Top 10 Auto-Reclasificados (mayor confianza):")
    print(auto_df.sort_values("confianza_nlp", ascending=False)[["producto_normalizado", "categoria_predicha_nlp", "confianza_nlp"]].head(10).to_string(index=False))

    # --- Grafico 12: Rescate de 'Otros' (Histograma Confianza + Categorias Rescatadas) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=150)
    ax1.hist(max_conf * 100, bins=20, color="#2563EB", alpha=0.80, edgecolor="#0F172A")
    ax1.axvline(CONFIDENCE_THRESHOLD * 100, color="#DC2626", linestyle="--", lw=1.8, label=f"Umbral Auto ({CONFIDENCE_THRESHOLD*100:.0f}%) -> {len(auto_df)} SKUs")
    ax1.set_title("A) Distribucion de Confianza NLP sobre SKUs en 'Otros'", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Probabilidad Maxima Predicha (%)")
    ax1.set_ylabel("Cantidad de SKUs")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend()

    rec_cnt = auto_df["categoria_predicha_nlp"].value_counts().sort_values(ascending=True)
    bars2 = ax2.barh(rec_cnt.index, rec_cnt.values, color="#10B981", edgecolor="#0F172A", linewidth=0.5)
    for b in bars2:
        ax2.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{int(b.get_width())} SKUs", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, max(rec_cnt.values) * 1.22 if len(rec_cnt) else 10)
    ax2.set_title(f"B) Destino de los {len(auto_df)} SKUs Rescatados Automaticamente", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Cantidad de SKUs Reclasificados")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Aplicacion Real (Human-in-the-Loop): Rescate Automatico del Catalogo Sin Categorizar ('Otros')", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(CHARTS_DIR / "12_ml_nlp_otros_recovery.png")
    plt.close(fig)

    # --- Simulacion sobre 6 productos nuevos con errores de tipeo ---
    print("\n=== PRUEBA DE ROBUSTEZ ANTE ERRORES DE TIPEO (TITULOS NUEVOS) ===")
    typos = [
        "kit depilacion lazer sin dolor recargable usb",
        "mopa trapiador giratoria con balde escurridor",
        "foco refletor solar patio exterior sensor movimineto",
        "cama acolchada perrito gato invierno suave",
        "audifonos inalambricos bluetooh gamer con microfomo",
        "set de 6 cuchillos afilaor cocina acero inoxidable",
    ]
    t_clean = [clean_text(t) for t in typos]
    t_probs = final_pipe.predict_proba(t_clean)
    for raw_t, pr_vec in zip(typos, t_probs):
        bi = int(np.argmax(pr_vec))
        print(f"  '{raw_t}' -> {final_pipe.classes_[bi]} (confianza: {pr_vec[bi]*100:.1f}%)")


if __name__ == "__main__":
    main()
