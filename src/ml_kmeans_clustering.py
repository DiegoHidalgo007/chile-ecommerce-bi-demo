# -*- coding: utf-8 -*-
"""
Modulo de Machine Learning (No Supervisado): Segmentacion de Productos con K-Means.
Lee el Modelo Estrella anonimizado en data/processed/ y ejecuta el flujo completo:
  1. Feature Engineering (5 variables de negocio + transformacion log1p)
  2. Estandarizacion con StandardScaler
  3. Seleccion de K optimo (Metodo del Codo + Silhouette Score)
  4. Entrenamiento K-Means + Reduccion dimensional PCA 2D para visualizacion
  5. Perfilado de arquetipos comerciales + funcion de prediccion para productos futuros

Uso: python src/ml_kmeans_clustering.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
CHARTS_DIR = ROOT / "assets" / "charts"
OUT_CSV = DATA_DIR / "productos_clusters_kmeans.csv"

MIN_ORDERS_CLUSTER = 5
RANDOM_STATE = 42
K_SELECTED = 4  # Equilibrio optimo entre Silhouette Score e interpretabilidad comercial


def build_product_features():
    fact = pd.read_csv(DATA_DIR / "fact_ventas_anon.csv")
    d_cal = pd.read_csv(DATA_DIR / "dim_calendario.csv")
    d_prd = pd.read_csv(DATA_DIR / "dim_producto_anon.csv")

    df = fact.merge(d_cal[["fecha_key", "anio_mes"]], on="fecha_key", how="left").merge(
        d_prd[["sk_producto", "producto_normalizado", "categoria_inferida", "segmento_abc_xyz"]],
        on="sk_producto",
        how="left",
    )

    dv = df[(df["es_valida"] == 1) & (df["venta_neta_clp"] > 0)].copy()

    g_all = df.groupby(["sk_producto", "producto_normalizado", "categoria_inferida", "segmento_abc_xyz"], as_index=False).agg(
        ordenes_totales=("venta_id", "count"),
        ordenes_validas=("es_valida", "sum"),
        ordenes_incidencia=("es_incidencia", "sum"),
        ganancia_neta_clp=("ganancia_neta_clp", "sum"),
        venta_bruta_clp=("venta_bruta_clp", "sum"),
    )
    g_val = dv.groupby("sk_producto", as_index=False).agg(
        meses_activos=("anio_mes", "nunique"),
        ticket_mediano_clp=("venta_bruta_clp", "median"),
        gan_cp=("ganancia_neta_clp", "sum"),
        vn_cp=("venta_neta_clp", "sum"),
    )

    prod = g_all.merge(g_val, on="sk_producto", how="left")
    prod["meses_activos"] = prod["meses_activos"].fillna(0).astype(int)
    prod["ticket_mediano_clp"] = prod["ticket_mediano_clp"].fillna(0.0)
    prod["tasa_incidencia_pct"] = np.where(prod["ordenes_totales"] > 0, prod["ordenes_incidencia"] / prod["ordenes_totales"], 0.0)
    prod["margen_neto_pct"] = np.where(prod["vn_cp"].fillna(0) > 0, prod["gan_cp"] / prod["vn_cp"], np.nan)
    return prod


def assign_business_archetypes(summary: pd.DataFrame):
    """Asigna nombres de arquetipo y accion de negocio segun las metricas reales de cada cluster."""
    remaining = set(summary["cluster_id"].tolist())
    names = {}
    actions = {}

    # 1. Cluster con mayor tasa de incidencia -> Riesgo Logistico / Revisar
    c_risk = summary.loc[summary["cluster_id"].isin(remaining)].sort_values("tasa_inc_prom", ascending=False).iloc[0]["cluster_id"]
    names[c_risk] = "Alto Riesgo / Incidencias"
    actions[c_risk] = "Auditar embalaje, bloquear en COD o podar catalogo"
    remaining.remove(c_risk)

    # 2. Cluster con mayor volumen y meses activos -> Motores Core / Estrellas
    c_core = summary.loc[summary["cluster_id"].isin(remaining)].sort_values(["ord_val_prom", "meses_prom"], ascending=False).iloc[0]["cluster_id"]
    names[c_core] = "Estrellas de Alta Rotacion"
    actions[c_core] = "Stock permanente, defender Buy Box y escalar en Ads/Shopify"
    remaining.remove(c_core)

    # 3. De los que quedan, mayor margen -> Joyas de Alto Margen (Ticket/Nicho)
    c_margin = summary.loc[summary["cluster_id"].isin(remaining)].sort_values("margen_prom", ascending=False).iloc[0]["cluster_id"]
    names[c_margin] = "Nichos de Alto Margen"
    actions[c_margin] = "Subir visibilidad, replicar en Walmart y armar bundles"
    remaining.remove(c_margin)

    # 4. Restante -> Ticket Alto / Margen Comprimido o Rotacion Media
    for c_rem in remaining:
        row_r = summary[summary["cluster_id"] == c_rem].iloc[0]
        if row_r["ticket_med_prom"] >= 20_000:
            names[c_rem] = "Ticket Alto / Margen Ajustado"
            actions[c_rem] = "Negociar costo proveedor o subir precio; evitar pauta cara"
        else:
            names[c_rem] = "Rotacion Media / Estacional"
            actions[c_rem] = "Activar solo en temporada pico; no inmovilizar capital"

    return names, actions


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    prod = build_product_features()

    # Paso 1: Filtrar masa critica (>= 5 ordenes totales y con margen valido)
    mask_ml = (prod["ordenes_totales"] >= MIN_ORDERS_CLUSTER) & (prod["ordenes_validas"] >= 3) & (prod["margen_neto_pct"].notna()) & (prod["ticket_mediano_clp"] > 0)
    df_ml = prod[mask_ml].copy().reset_index(drop=True)
    df_tail = prod[~mask_ml].copy()

    # Paso 2: Feature Engineering
    df_ml["feat_log_ordenes"] = np.log1p(df_ml["ordenes_validas"])
    df_ml["feat_log_ticket"] = np.log1p(df_ml["ticket_mediano_clp"])
    df_ml["feat_margen_clip"] = df_ml["margen_neto_pct"].clip(-0.30, 0.75)
    df_ml["feat_incidencia"] = df_ml["tasa_incidencia_pct"].clip(0.0, 1.0)
    df_ml["feat_meses_activos"] = df_ml["meses_activos"].astype(float)

    feature_cols = [
        "feat_log_ordenes",
        "feat_log_ticket",
        "feat_margen_clip",
        "feat_incidencia",
        "feat_meses_activos",
    ]
    feature_labels = ["Volumen\n(log ord)", "Ticket\n(log CLP)", "Margen\nNeto %", "Tasa\nIncid. %", "Meses\nActivos"]

    # Paso 3: Estandarizacion (media = 0, std = 1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_ml[feature_cols])

    # Paso 4: Evaluar K = 2..8 (Metodo del Codo + Silhouette Score)
    ks = list(range(2, 9))
    inertias = []
    silhouettes = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=25, random_state=RANDOM_STATE)
        lbls = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, lbls)))

    print("=== EVALUACION DE K (CODO + SILHOUETTE) ===")
    for k, iner, sil in zip(ks, inertias, silhouettes):
        mark = " <-- SELECCIONADO" if k == K_SELECTED else ""
        print(f"  K={k} | Inercia={iner:8.1f} | Silhouette={sil:.4f}{mark}")

    # Paso 5: Entrenar modelo final con K_SELECTED
    kmeans = KMeans(n_clusters=K_SELECTED, n_init=30, random_state=RANDOM_STATE)
    df_ml["cluster_id"] = kmeans.fit_predict(X_scaled)

    # Reduccion PCA a 2 componentes solo para visualizar en 2D
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    df_ml["pca_1"] = coords[:, 0]
    df_ml["pca_2"] = coords[:, 1]
    centroids_2d = pca.transform(kmeans.cluster_centers_)

    # Paso 6: Perfilado de clusters
    summary = (
        df_ml.groupby("cluster_id", as_index=False)
        .agg(
            num_skus=("sk_producto", "count"),
            ord_val_prom=("ordenes_validas", "mean"),
            ord_val_med=("ordenes_validas", "median"),
            ticket_med_prom=("ticket_mediano_clp", "median"),
            margen_prom=("margen_neto_pct", "median"),
            tasa_inc_prom=("tasa_incidencia_pct", "mean"),
            meses_prom=("meses_activos", "mean"),
            ganancia_total_clp=("ganancia_neta_clp", "sum"),
        )
    )
    archetype_map, action_map = assign_business_archetypes(summary)
    summary["arquetipo"] = summary["cluster_id"].map(archetype_map)
    summary["decision_negocio"] = summary["cluster_id"].map(action_map)
    summary = summary.sort_values("ganancia_total_clp", ascending=False).reset_index(drop=True)

    df_ml["arquetipo_cluster"] = df_ml["cluster_id"].map(archetype_map)
    df_ml["decision_cluster"] = df_ml["cluster_id"].map(action_map)

    # Unir cola larga para exportar catalogo completo etiquetado
    df_tail["cluster_id"] = -1
    df_tail["arquetipo_cluster"] = "Cola Larga / Baja Muestra (<5 ord)"
    df_tail["decision_cluster"] = "Sin masa critica para ML - evaluar bajo demanda / dropshipping"
    out_cols = [
        "sk_producto", "producto_normalizado", "categoria_inferida", "segmento_abc_xyz",
        "ordenes_totales", "ordenes_validas", "meses_activos", "ticket_mediano_clp",
        "margen_neto_pct", "tasa_incidencia_pct", "ganancia_neta_clp",
        "cluster_id", "arquetipo_cluster", "decision_cluster"
    ]
    pd.concat([df_ml[out_cols], df_tail[out_cols]], ignore_index=True).sort_values("ganancia_neta_clp", ascending=False).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # --- Grafico 07: Metodo del Codo + Silhouette Score ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)
    ax1.plot(ks, inertias, marker="o", linewidth=2.3, color="#2563EB")
    ax1.axvline(K_SELECTED, color="#DC2626", linestyle="--", linewidth=1.2, label=f"K={K_SELECTED} elegido")
    ax1.set_title("A) Metodo del Codo (Inercia / WCSS)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Numero de Clusters (K)")
    ax1.set_ylabel("Inercia (menor = clusters mas compactos)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.plot(ks, silhouettes, marker="s", linewidth=2.3, color="#10B981")
    ax2.axvline(K_SELECTED, color="#DC2626", linestyle="--", linewidth=1.2, label=f"K={K_SELECTED} (Sil={silhouettes[ks.index(K_SELECTED)]:.3f})")
    for k_i, s_i in zip(ks, silhouettes):
        ax2.text(k_i, s_i + 0.008, f"{s_i:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_title("B) Silhouette Score (Calidad de Separacion)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Numero de Clusters (K)")
    ax2.set_ylabel("Silhouette Score (-1 a 1, mayor = mejor)")
    ax2.set_ylim(0, max(silhouettes) + 0.08)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()

    fig.suptitle(f"Seleccion de Numero Optimo de Clusters K-Means (n = {len(df_ml)} SKUs con >= {MIN_ORDERS_CLUSTER} ordenes)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(CHARTS_DIR / "07_ml_kmeans_elbow_silhouette.png")
    plt.close(fig)

    # --- Grafico 08: PCA 2D + Heatmap de Perfiles de Cluster ---
    palette = ["#2563EB", "#10B981", "#F59E0B", "#DC2626", "#8B5CF6"]
    ordered_cids = summary["cluster_id"].tolist()
    cid_color = {cid: palette[i % len(palette)] for i, cid in enumerate(ordered_cids)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.5), dpi=150, gridspec_kw={"width_ratios": [1.15, 1.0]})

    for cid in ordered_cids:
        sub_c = df_ml[df_ml["cluster_id"] == cid]
        lbl = f"C{cid}: {archetype_map[cid]} (n={len(sub_c)})"
        ax1.scatter(sub_c["pca_1"], sub_c["pca_2"], s=55, alpha=0.75, color=cid_color[cid], edgecolors="#0F172A", linewidths=0.4, label=lbl)
        cx, cy = centroids_2d[cid]
        ax1.scatter(cx, cy, s=220, marker="X", color=cid_color[cid], edgecolors="#0F172A", linewidths=1.5, zorder=5)

    var1, var2 = pca.explained_variance_ratio_ * 100
    ax1.set_xlabel(f"Componente Principal 1 ({var1:.1f}% varianza explicada)")
    ax1.set_ylabel(f"Componente Principal 2 ({var2:.1f}% varianza explicada)")
    ax1.set_title("A) Mapa 2D de Clusters (Proyeccion PCA + Centroides X)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8.3, framealpha=0.95)

    # Panel B: Heatmap de centroides en Z-score con valores reales anotados
    z_mat = np.zeros((K_SELECTED, len(feature_cols)))
    txt_mat = [["" for _ in range(len(feature_cols))] for _ in range(K_SELECTED)]
    y_lbls = []
    for row_i, cid in enumerate(ordered_cids):
        z_mat[row_i, :] = kmeans.cluster_centers_[cid]
        r = summary[summary["cluster_id"] == cid].iloc[0]
        y_lbls.append(f"C{cid}: {r['arquetipo']}\n({int(r['num_skus'])} SKUs | {r['ganancia_total_clp']/1e6:.1f}M CLP)")
        txt_mat[row_i][0] = f"{r['ord_val_med']:.0f} ord\n(med)"
        txt_mat[row_i][1] = f"{r['ticket_med_prom']/1e3:.1f}k\nCLP"
        txt_mat[row_i][2] = f"{r['margen_prom']*100:.1f}%"
        txt_mat[row_i][3] = f"{r['tasa_inc_prom']*100:.1f}%"
        txt_mat[row_i][4] = f"{r['meses_prom']:.1f}\nmeses"

    # Invertir color visual en Tasa Incidencia (col 3) para que mayor devolucion = rojo y menor = verde
    z_color = z_mat.copy()
    z_color[:, 3] = -z_color[:, 3]

    im = ax2.imshow(np.clip(z_color, -1.8, 1.8), cmap="RdYlGn", aspect="auto", vmin=-1.6, vmax=1.6)
    ax2.set_xticks(range(len(feature_labels)))
    ax2.set_xticklabels(feature_labels, fontsize=8.8, fontweight="bold")
    ax2.set_yticks(range(K_SELECTED))
    ax2.set_yticklabels(y_lbls, fontsize=8.5, fontweight="bold")
    ax2.set_title("B) Perfil de Cada Arquetipo (Verde=Favorable | Rojo=Desfavorable)", fontsize=11.0, fontweight="bold", pad=10)
    for i in range(K_SELECTED):
        for j in range(len(feature_cols)):
            col_t = "#FFFFFF" if abs(z_color[i, j]) > 1.25 else "#0F172A"
            ax2.text(j, i, txt_mat[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold", color=col_t)
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02, label="Z-score favorable (+verde / -rojo)")

    fig.suptitle(f"Segmentacion Automatica de Catalogo con K-Means (K={K_SELECTED}, Silhouette={silhouettes[ks.index(K_SELECTED)]:.3f})", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(CHARTS_DIR / "08_ml_kmeans_clusters_profile.png")
    plt.close(fig)

    print("\n=== PERFIL DE CLUSTERS DESCUBIERTOS ===")
    print(summary[["cluster_id", "arquetipo", "num_skus", "ord_val_med", "ticket_med_prom", "margen_prom", "tasa_inc_prom", "meses_prom", "ganancia_total_clp", "decision_negocio"]].to_string(index=False))

    print("\n=== EJEMPLOS TOP 3 PRODUCTOS POR CLUSTER ===")
    for cid in ordered_cids:
        top3 = df_ml[df_ml["cluster_id"] == cid].sort_values("ganancia_neta_clp", ascending=False).head(3)
        prods_s = " | ".join([f"{r['producto_normalizado'][:26]} ({r['ordenes_validas']} vtas, M:{r['margen_neto_pct']*100:.0f}%, Inc:{r['tasa_incidencia_pct']*100:.0f}%)" for _, r in top3.iterrows()])
        print(f"  C{cid} [{archetype_map[cid]}]: {prods_s}")

    # Demostracion de prediccion para 3 productos hipoteticos futuros
    print("\n=== SIMULACION DE DECISION PARA 3 PRODUCTOS NUEVOS (PREDICT) ===")
    nuevos = pd.DataFrame([
        {"nombre": "Nuevo Producto A (Belleza portatil)", "ord": 25, "ticket": 14990, "margen": 0.45, "inc": 0.03, "meses": 6},
        {"nombre": "Nuevo Producto B (Mueble pesado)", "ord": 12, "ticket": 34990, "margen": 0.22, "inc": 0.28, "meses": 3},
        {"nombre": "Nuevo Producto C (Accesorio auto caro)", "ord": 18, "ticket": 42990, "margen": 0.16, "inc": 0.06, "meses": 5},
    ])
    X_new = pd.DataFrame({
        "feat_log_ordenes": np.log1p(nuevos["ord"]),
        "feat_log_ticket": np.log1p(nuevos["ticket"]),
        "feat_margen_clip": nuevos["margen"].clip(-0.30, 0.75),
        "feat_incidencia": nuevos["inc"].clip(0.0, 1.0),
        "feat_meses_activos": nuevos["meses"].astype(float),
    })
    preds = kmeans.predict(scaler.transform(X_new))
    for nm, pr in zip(nuevos["nombre"], preds):
        print(f"  {nm} -> Cluster C{pr} [{archetype_map[pr]}] -> Accion: {action_map[pr]}")


if __name__ == "__main__":
    main()
