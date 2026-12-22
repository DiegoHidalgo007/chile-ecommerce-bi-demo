# -*- coding: utf-8 -*-
"""
Modulo de Machine Learning (Series de Tiempo / Forecasting):
Proyeccion Mensual de Demanda por Categoria con Validacion Temporal (Walk-Forward).

Principios de Ciencia de Datos aplicados:
  1. Auditoria de borde temporal: excluye 2025-06 por ser mes incompleto (corte 24-Jun,
     16 dias activos vs 28-31 en meses completos) para evitar alucinar una caida falsa.
  2. Separacion de regimenes: modela las 7 categorias Core permanentes en un panel
     balanceado de 24 meses completos (2023-06 a 2025-05) y documenta 'Navidad y Estacional'
     como pico puro Q4 (coherente con el modulo de riesgo).
  3. Validacion temporal estricta (Walk-Forward Expanding Window, 6 meses: 2024-12 a 2025-05):
     evalua 5 modelos sin data leakage usando WAPE y MAE (por categoria y total tienda):
       - Seasonal Naive (t-12)
       - Media Movil 3M (MA-3)
       - Random Forest Panel (ML arboles)
       - Ridge Panel (ML regularizado con lags + Fourier + prior estacional)
       - EWM Estacional Amortiguado (nivel exponencial reciente x estacionalidad bayesiana)
  4. Pronostico H2 2025 (2025-06 a 2025-11) con bandas empiricas de incertidumbre al 80%
     (P10 Conservador / P50 Base / P90 Stock de Seguridad) calibradas con residuos reales.

Uso: python src/ml_demand_forecasting.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
CHARTS_DIR = ROOT / "assets" / "charts"
OUT_CSV = DATA_DIR / "pronostico_demanda_h2_2025.csv"

RANDOM_STATE = 42

CORE_CATS = [
    "Belleza y Cuidado Personal",
    "Cocina y Electrodomésticos",
    "Hogar y Organización",
    "Jardín y Exterior",
    "Iluminación y Decoración",
    "Tecnología y Electrónica",
    "Automóvil y Moto",
]

FUTURE_YMS = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10", "2025-11"]
MONTH_SHORT = {1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun", 7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic"}


def wape(y_true, y_pred) -> float:
    return float(np.sum(np.abs(y_true - y_pred)) / np.maximum(np.sum(y_true), 1e-9) * 100.0)


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_seasonal_prior(hist_df: pd.DataFrame, df_target: pd.DataFrame, shrink: float = 0.65) -> np.ndarray:
    """
    Calcula el factor estacional suavizado (bayesiano) usando UNICAMENTE el pasado
    disponible en hist_df (cero data leakage).
    """
    cat_mean = hist_df.groupby("categoria")["ordenes"].mean().to_dict()
    cm_mean = hist_df.groupby(["categoria", "mes"])["ordenes"].mean().to_dict()
    ratios = []
    for c, m in zip(df_target["categoria"], df_target["mes"]):
        cm = max(cat_mean.get(c, 1.0), 1.0)
        mm = cm_mean.get((c, int(m)), cm)
        ratio = (shrink * mm + (1.0 - shrink) * cm) / cm
        ratios.append(float(np.clip(ratio, 0.35, 2.50)))
    return np.array(ratios, dtype=float)


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.sort_values(["categoria", "t"]).reset_index(drop=True).copy()
    g = out.groupby("categoria")["ordenes"]
    out["lag_1"] = g.shift(1)
    out["lag_2"] = g.shift(2)
    out["lag_3"] = g.shift(3)
    out["lag_12"] = g.shift(12)
    out["ma_3"] = g.shift(1).rolling(3).mean().reset_index(level=0, drop=True)
    out["ewm_3"] = g.transform(lambda s: s.shift(1).ewm(alpha=0.50, adjust=False).mean())
    out["log_lag_1"] = np.log1p(out["lag_1"])
    out["log_lag_2"] = np.log1p(out["lag_2"])
    out["log_lag_3"] = np.log1p(out["lag_3"])
    out["log_ma_3"] = np.log1p(out["ma_3"])
    out["log_ewm_3"] = np.log1p(out["ewm_3"])
    out["log_momentum"] = out["log_lag_1"] - out["log_ma_3"]
    out["mes_sin"] = np.sin(2 * np.pi * out["mes"] / 12.0)
    out["mes_cos"] = np.cos(2 * np.pi * out["mes"] / 12.0)
    out["mes_sin2"] = np.sin(4 * np.pi * out["mes"] / 12.0)
    out["mes_cos2"] = np.cos(4 * np.pi * out["mes"] / 12.0)
    return out


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    fact = pd.read_csv(DATA_DIR / "fact_ventas_anon.csv")
    d_cal = pd.read_csv(DATA_DIR / "dim_calendario.csv")
    d_prd = pd.read_csv(DATA_DIR / "dim_producto_anon.csv")

    df = fact.merge(d_cal, on="fecha_key").merge(d_prd, on="sk_producto")
    val = df[df["es_valida"] == 1].copy()
    val["ym"] = val["anio"].astype(str) + "-" + val["mes"].astype(str).str.zfill(2)

    # Auditar mes parcial 2025-06 antes de excluirlo del entrenamiento
    jun25_all = val[val["ym"] == "2025-06"]
    jun25_core = jun25_all[jun25_all["categoria_inferida"].isin(CORE_CATS)]
    print("=== AUDITORIA DE BORDE TEMPORAL ===")
    print(f"  Mes parcial detectado y excluido de train/backtest: 2025-06 ({jun25_all['fecha'].nunique()} dias activos, {len(jun25_all)} ord totales / {len(jun25_core)} ord en 7 core)")

    val_full = val[val["ym"] <= "2025-05"].copy()
    all_yms = sorted(val_full["ym"].unique())
    ym_to_idx = {ym: i for i, ym in enumerate(all_yms)}
    print(f"  Serie completa de entrenamiento: {len(all_yms)} meses completos ({all_yms[0]} a {all_yms[-1]})")

    # Panel balanceado (7 categorias Core x 24 meses)
    grid = pd.MultiIndex.from_product([CORE_CATS, all_yms], names=["categoria", "ym"]).to_frame(index=False)
    agg = val_full.groupby(["categoria_inferida", "ym"], as_index=False).agg(
        ordenes=("venta_id", "count"),
        ganancia_clp=("ganancia_neta_clp", "sum"),
    )
    panel = grid.merge(agg, left_on=["categoria", "ym"], right_on=["categoria_inferida", "ym"], how="left").drop(columns=["categoria_inferida"])
    panel["ordenes"] = panel["ordenes"].fillna(0.0).astype(float)
    panel["ganancia_clp"] = panel["ganancia_clp"].fillna(0.0).astype(float)
    panel["mes"] = panel["ym"].str[5:7].astype(int)
    panel["t"] = panel["ym"].map(ym_to_idx)
    panel = add_lag_features(panel)

    feat_num = [
        "log_lag_1", "log_lag_2", "log_lag_3", "log_ma_3", "log_ewm_3",
        "log_momentum", "mes_sin", "mes_cos", "mes_sin2", "mes_cos2", "log_seas_prior",
    ]

    # --- 1. Walk-Forward Expanding-Window Backtest (6 meses: t=18..23 -> 2024-12 a 2025-05) ---
    bt_rows = []
    for t_eval in range(18, 24):
        hist = panel[panel["t"] < t_eval].copy()
        tr = panel[(panel["t"] >= 3) & (panel["t"] < t_eval)].copy()
        te = panel[panel["t"] == t_eval].copy()

        tr_seas = compute_seasonal_prior(hist, tr, shrink=0.65)
        te_seas = compute_seasonal_prior(hist, te, shrink=0.65)
        tr["log_seas_prior"] = np.log(tr_seas)
        te["log_seas_prior"] = np.log(te_seas)

        prep = ColumnTransformer([
            ("num", StandardScaler(), feat_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["categoria"]),
        ])

        m_ridge = Pipeline([("prep", prep), ("reg", Ridge(alpha=15.0))])
        m_ridge.fit(tr, np.log1p(tr["ordenes"].values))
        p_ridge = np.expm1(np.clip(m_ridge.predict(te), 0, 10))

        m_rf = Pipeline([("prep", prep), ("reg", RandomForestRegressor(
            n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=RANDOM_STATE
        ))])
        m_rf.fit(tr, np.log1p(tr["ordenes"].values))
        p_rf = np.expm1(np.clip(m_rf.predict(te), 0, 10))

        p_snaive = te["lag_12"].values
        p_ma3 = te["ma_3"].values
        p_ewm_seas = te["ewm_3"].values * (te_seas ** 0.50)

        for i, row in te.reset_index(drop=True).iterrows():
            bt_rows.append({
                "ym": row["ym"],
                "t": int(row["t"]),
                "categoria": row["categoria"],
                "real": float(row["ordenes"]),
                "Seasonal_Naive": float(p_snaive[i]),
                "MA_3": float(p_ma3[i]),
                "RandomForest_Panel": float(p_rf[i]),
                "Ridge_Panel": float(p_ridge[i]),
                "EWM_Estacional": float(p_ewm_seas[i]),
            })

    bt = pd.DataFrame(bt_rows)
    bt_tot = bt.groupby(["ym", "t"], as_index=False).sum(numeric_only=True).sort_values("t")

    model_keys = [
        ("Seasonal_Naive", "Seasonal Naive (t-12)"),
        ("MA_3", "Media Movil 3M (MA-3)"),
        ("RandomForest_Panel", "Random Forest Panel"),
        ("Ridge_Panel", "Ridge Panel (ML)"),
        ("EWM_Estacional", "EWM Estacional (Campeon)"),
    ]

    print("\n=== BACKTEST WALK-FORWARD (6 MESES: 2024-12 a 2025-05 | 7 CATEGORIAS CORE, n=42) ===")
    summary_m = []
    for k, lbl in model_keys:
        cw = wape(bt["real"], bt[k])
        cm = mae(bt["real"], bt[k])
        tw = wape(bt_tot["real"], bt_tot[k])
        tm = mae(bt_tot["real"], bt_tot[k])
        summary_m.append({"key": k, "label": lbl, "cat_wape": cw, "cat_mae": cm, "tot_wape": tw, "tot_mae": tm})
        print(f"  {lbl:26s} | Cat WAPE: {cw:5.1f}% (MAE {cm:4.1f}) | Total Tienda WAPE: {tw:5.1f}% (MAE {tm:5.1f})")

    snaive_cw = summary_m[0]["cat_wape"]
    champ_cw = summary_m[-1]["cat_wape"]
    snaive_tw = summary_m[0]["tot_wape"]
    champ_tw = summary_m[-1]["tot_wape"]
    print(f"\nSkill Campeon vs Seasonal Naive -> Categoria: {(1 - champ_cw/snaive_cw)*100:+.1f}% reduccion error | Tienda Total: {(1 - champ_tw/snaive_tw)*100:+.1f}% reduccion error")

    # Calibrar incertidumbre empirica (80% -> z=1.28) a partir de residuos logaritmicos del backtest
    bt["log_err"] = np.log1p(bt["real"]) - np.log1p(bt["EWM_Estacional"])
    global_log_std = float(bt["log_err"].std(ddof=1))
    cat_log_std = bt.groupby("categoria")["log_err"].std(ddof=1).to_dict()

    # Ganancia unitaria reciente (ultimos 6 meses 2024-12..2025-05) para valorizar pronostico
    rec_val = val_full[val_full["ym"] >= "2024-12"]
    cat_profit_per_ord = (
        rec_val.groupby("categoria_inferida")
        .apply(lambda g: g["ganancia_neta_clp"].sum() / max(len(g), 1), include_groups=False)
        .to_dict()
    )

    # --- 2. Pronostico H2 2025 (2025-06 a 2025-11) con Campeon EWM Estacional Amortiguado ---
    # Nivel reciente EWM (alpha=0.50) calculado sobre los 24 meses completos hasta 2025-05
    hist_all = panel.copy()
    fc_rows = []
    for cat in CORE_CATS:
        sub_c = hist_all[hist_all["categoria"] == cat].sort_values("t")
        ewm_level = float(sub_c["ordenes"].ewm(alpha=0.50, adjust=False).mean().iloc[-1])
        # Shrinkage suave de desviacion estandar por categoria hacia std global
        c_std = 0.50 * float(cat_log_std.get(cat, global_log_std)) + 0.50 * global_log_std
        prof_u = float(cat_profit_per_ord.get(cat, 0.0))

        for h, ym in enumerate(FUTURE_YMS, start=1):
            mes = int(ym[5:7])
            seas_f = compute_seasonal_prior(hist_all, pd.DataFrame({"categoria": [cat], "mes": [mes]}), shrink=0.65)[0]
            # Proyeccion puntual: nivel EWM actual x estacionalidad amortiguada
            p50 = max(ewm_level * (seas_f ** 0.50), 0.0)
            # La incertidumbre crece suavemente con el horizonte h (sqrt(1 + 0.12*(h-1)))
            h_scale = np.sqrt(1.0 + 0.12 * (h - 1))
            log_p50 = np.log1p(p50)
            p10 = max(float(np.expm1(log_p50 - 1.28 * c_std * h_scale)), 0.0)
            p90 = max(float(np.expm1(log_p50 + 1.28 * c_std * h_scale)), p50)

            if mes in (10, 11) and cat in ("Belleza y Cuidado Personal", "Hogar y Organización", "Cocina y Electrodomésticos"):
                accion = "Escalar stock Q4 (Cyber/Black Friday)"
            elif mes in (7, 8, 9):
                accion = "Mes valle: negociar stock y optimizar pauta"
            elif cat == "Tecnología y Electrónica":
                accion = "Mantener stock minimo (ciclo agotado)"
            else:
                accion = "Reposicion controlada segun banda P50-P90"

            fc_rows.append({
                "anio_mes": ym,
                "mes": mes,
                "categoria": cat,
                "ordenes_p10_conservador": round(p10, 1),
                "ordenes_p50_base": round(p50, 1),
                "ordenes_p90_seguridad": round(p90, 1),
                "factor_estacional": round(float(seas_f), 3),
                "ganancia_proyectada_p50_clp": int(round(p50 * prof_u)),
                "accion_inventario": accion,
            })

    fc_df = pd.DataFrame(fc_rows)
    fc_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    fc_tot = fc_df.groupby("anio_mes", as_index=False).agg(
        p10=("ordenes_p10_conservador", "sum"),
        p50=("ordenes_p50_base", "sum"),
        p90=("ordenes_p90_seguridad", "sum"),
        gan_p50=("ganancia_proyectada_p50_clp", "sum"),
    )
    print("\n=== PRONOSTICO H2 2025 (2025-06 a 2025-11 | SUMA 7 CATEGORIAS CORE) ===")
    print(fc_tot.to_string(index=False))

    fc_cat_sum = fc_df.groupby("categoria", as_index=False).agg(
        ord_p10_6m=("ordenes_p10_conservador", "sum"),
        ord_p50_6m=("ordenes_p50_base", "sum"),
        ord_p90_6m=("ordenes_p90_seguridad", "sum"),
        gan_p50_6m=("ganancia_proyectada_p50_clp", "sum"),
    ).sort_values("ord_p50_6m", ascending=False)
    print("\n=== RESUMEN PROYECCION 6 MESES POR CATEGORIA (H2 2025) ===")
    print(fc_cat_sum.to_string(index=False))

    # --- Grafico 14: Benchmark Walk-Forward + Serie Total Tienda con Banda 80% ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=150, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Comparativa WAPE (Categoria vs Total Tienda)
    df_sm = pd.DataFrame(summary_m)
    y_pos = np.arange(len(df_sm))
    h_b = 0.36
    b1 = ax1.barh(y_pos + h_b / 2, df_sm["cat_wape"], h_b, label="WAPE por Categoria (n=42)", color="#2563EB", edgecolor="#0F172A", lw=0.6)
    b2 = ax1.barh(y_pos - h_b / 2, df_sm["tot_wape"], h_b, label="WAPE Total Tienda (Bottom-Up)", color="#10B981", edgecolor="#0F172A", lw=0.6)
    for r1, r2 in zip(b1, b2):
        ax1.text(r1.get_width() + 1.0, r1.get_y() + r1.get_height() / 2, f"{r1.get_width():.1f}%", va="center", fontsize=8.2, fontweight="bold", color="#1E3A8A")
        ax1.text(r2.get_width() + 1.0, r2.get_y() + r2.get_height() / 2, f"{r2.get_width():.1f}%", va="center", fontsize=8.2, fontweight="bold", color="#065F46")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_sm["label"], fontsize=8.8, fontweight="bold")
    ax1.set_xlim(0, 78)
    ax1.set_xlabel("Error Porcentual Ponderado — WAPE (%) [Menor es mejor]")
    ax1.set_title("A) Benchmark Walk-Forward (2024-12 a 2025-05)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    # Panel B: Serie Historica Total 7 Core + Backtest + Pronostico H2 2025
    hist_tot = panel.groupby(["t", "ym"], as_index=False)["ordenes"].sum().sort_values("t")
    all_x_labels = list(hist_tot["ym"]) + FUTURE_YMS
    x_hist = np.arange(len(hist_tot))
    x_fc = np.arange(len(hist_tot), len(hist_tot) + len(FUTURE_YMS))

    ax2.plot(x_hist, hist_tot["ordenes"], color="#0F172A", lw=2.2, marker="o", markersize=4.5, label="Real Historico (24 meses completos)")
    ax2.plot(bt_tot["t"], bt_tot["EWM_Estacional"], color="#2563EB", lw=2.0, linestyle="--", marker="s", markersize=4.5, label=f"Backtest Walk-Forward (WAPE {champ_tw:.1f}%)")
    # Conectar ultimo punto real con primer punto pronosticado visualmente
    ax2.plot(
        [x_hist[-1]] + list(x_fc),
        [hist_tot["ordenes"].iloc[-1]] + list(fc_tot["p50"]),
        color="#10B981", lw=2.4, marker="D", markersize=5.0, label="Pronostico Base H2 2025 (P50)"
    )
    ax2.fill_between(x_fc, fc_tot["p10"], fc_tot["p90"], color="#10B981", alpha=0.20, label="Banda Incertidumbre 80% (P10-P90)")
    # Marcar avance parcial 2025-06 (hasta 24-Jun)
    ax2.scatter([x_fc[0]], [len(jun25_core)], color="#DC2626", s=65, zorder=6, marker="x", linewidths=2.2, label=f"2025-06 Parcial (hasta 24-Jun: {len(jun25_core)} ord)")
    ax2.axvline(x_hist[-1] + 0.5, color="#64748B", linestyle=":", lw=1.4)

    for idx_f, (xi, yp) in enumerate(zip(x_fc, fc_tot["p50"])):
        dy = 26 if idx_f % 2 == 0 else -38
        ax2.text(xi, yp + dy, f"{int(round(yp))}", ha="center", va="bottom" if dy > 0 else "top", fontsize=7.8, fontweight="bold", color="#065F46")

    tick_idx = list(range(0, len(all_x_labels), 3)) + [len(all_x_labels) - 1]
    tick_idx = sorted(set(tick_idx))
    ax2.set_xticks(tick_idx)
    ax2.set_xticklabels([all_x_labels[i] for i in tick_idx], rotation=35, ha="right", fontsize=8.2)
    ax2.set_ylabel("Ordenes Validas Mensuales (7 Categorias Core)")
    ax2.set_ylim(0, max(hist_tot["ordenes"].max(), fc_tot["p90"].max()) * 1.15)
    ax2.set_title("B) Demanda Real, Backtest y Pronostico H2 2025 (Bottom-Up)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    fig.suptitle("Series de Tiempo y Forecasting de Demanda — Validacion Temporal Walk-Forward (Sin Data Leakage)", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(CHARTS_DIR / "14_ml_forecast_backtest_validation.png")
    plt.close(fig)

    # --- Grafico 15: Small Multiples Top 6 Categorias Core (Historia + Backtest + H2 2025) ---
    plot_cats = [
        "Belleza y Cuidado Personal",
        "Hogar y Organización",
        "Cocina y Electrodomésticos",
        "Jardín y Exterior",
        "Iluminación y Decoración",
        "Automóvil y Moto",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.2), dpi=150, sharex=True)
    axes_flat = axes.flatten()
    cat_colors = ["#EC4899", "#2563EB", "#F59E0B", "#10B981", "#8B5CF6", "#0EA5E9"]

    for ax, cat, col_c in zip(axes_flat, plot_cats, cat_colors):
        hc = panel[panel["categoria"] == cat].sort_values("t")
        bc = bt[bt["categoria"] == cat].sort_values("t")
        fc_c = fc_df[fc_df["categoria"] == cat].sort_values("anio_mes")
        w_cat = wape(bc["real"], bc["EWM_Estacional"])
        sum_6m = int(round(fc_c["ordenes_p50_base"].sum()))

        ax.plot(hc["t"], hc["ordenes"], color="#0F172A", lw=1.8, marker="o", markersize=3.2, label="Real")
        ax.plot(bc["t"], bc["EWM_Estacional"], color="#2563EB", lw=1.6, linestyle="--", label="Backtest")
        ax.plot([hc["t"].iloc[-1]] + list(x_fc), [hc["ordenes"].iloc[-1]] + list(fc_c["ordenes_p50_base"]), color=col_c, lw=2.2, marker="D", markersize=3.6, label="Pronostico P50")
        ax.fill_between(x_fc, fc_c["ordenes_p10_conservador"], fc_c["ordenes_p90_seguridad"], color=col_c, alpha=0.22, label="Banda 80% (P10-P90)")
        ax.axvline(23.5, color="#64748B", linestyle=":", lw=1.1)

        short_title = cat.replace(" y Cuidado Personal", "").replace(" y Electrodomésticos", "").replace(" y Organización", " y Org.")
        ax.set_title(f"{short_title}  |  H2 P50: ~{sum_6m} ord  (WAPE {w_cat:.0f}%)", fontsize=9.8, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.30)
        ax.set_ylim(0, max(hc["ordenes"].max(), fc_c["ordenes_p90_seguridad"].max()) * 1.18)

    axes_flat[0].legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    for ax in axes[1]:
        ax.set_xticks([0, 6, 12, 18, 23, 29])
        ax.set_xticklabels([all_x_labels[i] for i in [0, 6, 12, 18, 23, 29]], rotation=30, ha="right", fontsize=8.2)
    axes[0][0].set_ylabel("Ordenes Validas / Mes")
    axes[1][0].set_ylabel("Ordenes Validas / Mes")

    fig.suptitle("Pronostico de Demanda H2 2025 por Categoria Core (2025-06 a 2025-11 | Bandas de Stock Seguridad P10-P90)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(CHARTS_DIR / "15_ml_forecast_categories_h2_2025.png")
    plt.close(fig)

    print(f"\nExportado: {OUT_CSV}")
    print(f"Grafico 14: {CHARTS_DIR / '14_ml_forecast_backtest_validation.png'}")
    print(f"Grafico 15: {CHARTS_DIR / '15_ml_forecast_categories_h2_2025.png'}")


if __name__ == "__main__":
    main()
