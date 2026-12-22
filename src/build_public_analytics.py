# -*- coding: utf-8 -*-
"""
Pipeline publico 100% reproducible para el repositorio de portafolio.
Lee exclusivamente el Modelo Estrella anonimizado en data/processed/ y genera:
  1. 6 graficos ejecutivos en assets/charts/
  2. Datos estructurados para el dashboard interactivo (dashboard/dashboard_data.json)

Uso: python src/build_public_analytics.py
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
CHARTS_DIR = ROOT / "assets" / "charts"
DASH_DIR = ROOT / "dashboard"

MAIN_CHANNELS = ["Falabella", "Mercado Libre", "Cencosud", "Walmart"]
CH_COLORS = {
    "Falabella": "#2563EB",
    "Mercado Libre": "#F59E0B",
    "Cencosud": "#DC2626",
    "Walmart": "#10B981",
}
MONTH_SHORT = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic",
}
SHORT_CAT = {
    "Belleza y Cuidado Personal": "Belleza",
    "Hogar y Organización": "Hogar",
    "Tecnología y Electrónica": "Tecnología",
    "Iluminación y Decoración": "Iluminación",
    "Automóvil y Moto": "Auto/Moto",
    "Cocina y Electrodomésticos": "Cocina",
    "Navidad y Estacional": "Navidad",
    "Jardín y Exterior": "Jardín",
    "Herramientas y Ferretería": "Ferretería",
    "Librería y Escolar": "Librería",
    "Infantil y Juguetes": "Infantil",
    "Deporte y Fitness": "Deporte",
    "Mascotas": "Mascotas",
    "Otros": "Otros",
}
SHORT_CH = {"Falabella": "FAL", "Mercado Libre": "ML", "Cencosud": "CEN", "Walmart": "WMT"}


def load_star_joined():
    fact = pd.read_csv(DATA_DIR / "fact_ventas_anon.csv")
    d_cal = pd.read_csv(DATA_DIR / "dim_calendario.csv")
    d_can = pd.read_csv(DATA_DIR / "dim_canal.csv")
    d_prd = pd.read_csv(DATA_DIR / "dim_producto_anon.csv")

    df = (
        fact.merge(d_cal, on="fecha_key", how="left")
        .merge(d_can, on="sk_canal", how="left")
        .merge(d_prd, on="sk_producto", how="left")
    )
    return df, d_prd


def safe_margin(sub: pd.DataFrame) -> float:
    if sub.empty:
        return np.nan
    vn = float(sub["venta_neta_clp"].sum())
    return float(sub["ganancia_neta_clp"].sum()) / vn if vn > 0 else np.nan


def compute_chi2_cramer(ct: pd.DataFrame):
    obs = ct.values.astype(float)
    tot = obs.sum()
    exp = (obs.sum(axis=1, keepdims=True) @ obs.sum(axis=0, keepdims=True)) / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = float(np.nansum((obs - exp) ** 2 / exp))
    r, c = obs.shape
    cramer_v = float(np.sqrt(chi2 / (tot * max(min(r - 1, c - 1), 1))))
    return chi2, (r - 1) * (c - 1), cramer_v


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    DASH_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    df, d_prd = load_star_joined()
    d = df[df["canal"].isin(MAIN_CHANNELS)].copy()
    dv = d[(d["es_valida"] == 1) & (d["venta_neta_clp"] > 0)].copy()

    # --- 1. Chi-square & Affinity Heatmap ---
    ct_val = pd.crosstab(d.loc[d["es_valida"] == 1, "categoria_inferida"], d.loc[d["es_valida"] == 1, "canal"])[MAIN_CHANNELS]
    chi2, dof, cramer_v = compute_chi2_cramer(ct_val)
    tot_v = ct_val.values.sum()
    cat_sh = ct_val.sum(axis=1) / tot_v
    can_tot = ct_val.sum(axis=0)

    cats_ord_gan = d.groupby("categoria_inferida")["ganancia_neta_clp"].sum().sort_values(ascending=False).index.tolist()
    mat_rows = []
    for cat in cats_ord_gan:
        for ch in MAIN_CHANNELS:
            sub = d[(d["categoria_inferida"] == cat) & (d["canal"] == ch)]
            sub_v = dv[(dv["categoria_inferida"] == cat) & (dv["canal"] == ch)]
            n_val = int(sub["es_valida"].sum())
            lift = float((n_val / can_tot[ch]) / cat_sh[cat]) if (n_val > 0 and can_tot[ch] > 0 and cat_sh[cat] > 0) else 0.0
            mat_rows.append({
                "categoria": cat,
                "canal": ch,
                "ord_val": n_val,
                "lift": round(lift, 2),
                "margen_pct": round(safe_margin(sub_v) * 100, 1) if len(sub_v) >= 5 else None,
                "ganancia_clp": int(sub["ganancia_neta_clp"].sum()),
                "tasa_inc_pct": round(float(sub["es_incidencia"].mean()) * 100, 1) if len(sub) else 0.0,
            })
    df_mat = pd.DataFrame(mat_rows)

    piv_n = df_mat.pivot(index="categoria", columns="canal", values="ord_val").reindex(index=cats_ord_gan, columns=MAIN_CHANNELS)
    piv_l = df_mat.pivot(index="categoria", columns="canal", values="lift").reindex(index=cats_ord_gan, columns=MAIN_CHANNELS)
    piv_m = df_mat.pivot(index="categoria", columns="canal", values="margen_pct").reindex(index=cats_ord_gan, columns=MAIN_CHANNELS)
    piv_g = df_mat.pivot(index="categoria", columns="canal", values="ganancia_clp").reindex(index=cats_ord_gan, columns=MAIN_CHANNELS)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 7.8), dpi=150, sharey=True)
    im1 = ax1.imshow(np.where(piv_n.values >= 5, np.clip(piv_l.values, 0, 2.5), np.nan), cmap="YlGnBu", aspect="auto", vmin=0.2, vmax=2.3)
    ax1.set_xticks(range(4)); ax1.set_xticklabels(MAIN_CHANNELS, fontsize=9.5, fontweight="bold")
    ax1.set_yticks(range(len(cats_ord_gan))); ax1.set_yticklabels(cats_ord_gan, fontsize=9)
    ax1.set_title("A) Indice de Afinidad (Lift) y Ordenes Validas", fontsize=11, fontweight="bold", pad=10)
    for i in range(len(cats_ord_gan)):
        for j in range(4):
            nv = int(piv_n.iloc[i, j])
            if nv < 5:
                ax1.text(j, i, f"s/d\n(n={nv})", ha="center", va="center", fontsize=7.5, color="#64748B")
            else:
                lv = piv_l.iloc[i, j]
                ax1.text(j, i, f"{lv:.2f}x\n(n={nv})", ha="center", va="center", fontsize=7.8, fontweight="bold" if lv >= 1.2 else "normal", color="#FFFFFF" if lv > 1.45 else "#0F172A")

    im2 = ax2.imshow(np.where(piv_n.values >= 5, np.clip(piv_m.fillna(0).values, 10, 48), np.nan), cmap="RdYlGn", aspect="auto", vmin=12, vmax=45)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(MAIN_CHANNELS, fontsize=9.5, fontweight="bold")
    ax2.set_title("B) Margen Neto Ponderado (%) y Ganancia (MM CLP)", fontsize=11, fontweight="bold", pad=10)
    for i in range(len(cats_ord_gan)):
        for j in range(4):
            nv = int(piv_n.iloc[i, j])
            mv = piv_m.iloc[i, j]
            if nv < 5 or pd.isna(mv):
                ax2.text(j, i, f"s/d\n(n={nv})", ha="center", va="center", fontsize=7.5, color="#64748B")
            else:
                gv = piv_g.iloc[i, j] / 1e6
                ax2.text(j, i, f"{mv:.1f}%\n({gv:.2f}M)", ha="center", va="center", fontsize=7.8, fontweight="bold" if mv >= 30 else "normal", color="#0F172A")

    fig.colorbar(im1, ax=ax1, fraction=0.035, pad=0.02)
    fig.colorbar(im2, ax=ax2, fraction=0.035, pad=0.02)
    fig.suptitle(f"Afinidad y Rentabilidad Categoria x Canal (Chi2={chi2:,.1f}, V de Cramer={cramer_v:.3f})", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(CHARTS_DIR / "01_affinity_margin_heatmap.png")
    plt.close(fig)

    # --- 2. Trajectory 2024 -> H1 2025 ---
    traj_rows = []
    for cat in cats_ord_gan:
        for ch in MAIN_CHANNELS:
            s24 = d[(d["categoria_inferida"] == cat) & (d["canal"] == ch) & (d["anio"] == 2024)]
            s25 = d[(d["categoria_inferida"] == cat) & (d["canal"] == ch) & (d["anio"] == 2025)]
            sv24 = dv[(dv["categoria_inferida"] == cat) & (dv["canal"] == ch) & (dv["anio"] == 2024)]
            sv25 = dv[(dv["categoria_inferida"] == cat) & (dv["canal"] == ch) & (dv["anio"] == 2025)]
            gm24 = float(s24["ganancia_neta_clp"].sum()) / (12.0 if ch != "Walmart" else 6.0)
            gm25 = float(s25["ganancia_neta_clp"].sum()) / 6.0
            if gm25 >= 22_000 or gm24 >= 45_000:
                traj_rows.append({
                    "cat": cat, "ch": ch,
                    "n24": int(s24["es_valida"].sum()), "n25": int(s25["es_valida"].sum()),
                    "gm24": gm24, "gm25": gm25,
                    "m24": safe_margin(sv24) * 100, "m25": safe_margin(sv25) * 100,
                })
    df_traj = pd.DataFrame(traj_rows).sort_values("gm25", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(12.5, 7.0), dpi=150)
    offsets = {
        ("Librería y Escolar", "Mercado Libre"): (-18, 1.3),
        ("Hogar y Organización", "Falabella"): (4, -1.4),
        ("Tecnología y Electrónica", "Cencosud"): (-4, -1.6),
        ("Iluminación y Decoración", "Cencosud"): (4, -1.4),
        ("Jardín y Exterior", "Mercado Libre"): (4, -1.4),
    }
    for _, r in df_traj.iterrows():
        col = CH_COLORS[r["ch"]]
        x24, y24 = r["gm24"] / 1e3, r["m24"]
        x25, y25 = r["gm25"] / 1e3, r["m25"]
        lbl = f"{SHORT_CAT[r['cat']]} ({SHORT_CH[r['ch']]})"
        dx, dy = offsets.get((r["cat"], r["ch"]), (3.5, 0.7))
        if pd.notna(y24) and pd.notna(y25) and r["n24"] >= 10:
            ax.scatter(x24, y24, s=55, facecolors="none", edgecolors=col, linewidths=1.6, zorder=3)
            ax.annotate("", xy=(x25, y25), xytext=(x24, y24), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.7, alpha=0.85, mutation_scale=13), zorder=2)
            ax.scatter(x25, y25, s=75, color=col, edgecolors="#0F172A", linewidths=0.7, zorder=4)
            ax.annotate(lbl, (x25, y25), xytext=(x25 + dx, y25 + dy), fontsize=8.0, fontweight="bold", color="#1E293B")
        elif pd.notna(y25):
            ax.scatter(x25, y25, s=160, marker="*", color=col, edgecolors="#0F172A", linewidths=0.8, zorder=5)
            ax.annotate(f"{lbl} [Nuevo 2025]", (x25, y25), xytext=(x25 + dx, y25 + dy), fontsize=8.0, fontweight="bold", color="#047857")
    ax.axhline(28, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Ganancia Mensual Promedio (Miles CLP / mes, escala anonimizada)")
    ax.set_ylabel("Margen Neto Ponderado (%)")
    ax.set_ylim(10, 54)
    ax.set_xlim(-8, max(df_traj["gm25"].max(), df_traj["gm24"].max()) / 1e3 + 48)
    ax.set_title("Trayectoria 2024 -> H1 2025: Evolucion de Ritmo Mensual y Margen por Nicho", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    handles = [Patch(facecolor=CH_COLORS[c], label=c) for c in MAIN_CHANNELS] + [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#334155", markersize=8, label="Posicion 2024"),
        Line2D([0], [0], marker=">", color="#334155", markersize=8, lw=0, label="Posicion H1 2025"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#10B981", markeredgecolor="#0F172A", markersize=11, label="Nuevo / Emergente 2025"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8.5, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_trajectory_2024_vs_2025.png")
    plt.close(fig)

    # --- 3. Seasonality Calendar Ordered by Margin % ---
    mes_occ = d.groupby("mes")["anio"].nunique().to_dict()
    cats_by_m = (
        dv.groupby("categoria_inferida")
        .apply(lambda g: g["ganancia_neta_clp"].sum() / g["venta_neta_clp"].sum(), include_groups=False)
        .sort_values(ascending=False)
    )
    cats_m_list = cats_by_m.index.tolist()
    mat_m = np.full((len(cats_m_list), 12), np.nan)
    mat_g = np.zeros((len(cats_m_list), 12))
    y_lbls = []
    for i, cat in enumerate(cats_m_list):
        m_gl = cats_by_m[cat] * 100
        m_25 = safe_margin(dv[(dv["categoria_inferida"] == cat) & (dv["anio"] == 2025)]) * 100
        y_lbls.append(f"{cat} ({m_gl:.1f}% | 25: {m_25:.1f}%)")
        for m in range(1, 13):
            sv = dv[(dv["categoria_inferida"] == cat) & (dv["mes"] == m)]
            sd = d[(d["categoria_inferida"] == cat) & (d["mes"] == m)]
            if len(sv) >= 3:
                mat_m[i, m - 1] = safe_margin(sv) * 100
            mat_g[i, m - 1] = float(sd["ganancia_neta_clp"].sum()) / max(mes_occ.get(m, 1), 1) / 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 8.2), dpi=150, sharey=True)
    im1 = ax1.imshow(np.clip(mat_m, 10, 52), cmap="RdYlGn", aspect="auto", vmin=12, vmax=50)
    ax1.set_xticks(range(12)); ax1.set_xticklabels([MONTH_SHORT[m] for m in range(1, 13)], fontsize=9, fontweight="bold")
    ax1.set_yticks(range(len(cats_m_list))); ax1.set_yticklabels(y_lbls, fontsize=8.5, fontweight="bold")
    ax1.set_title("A) Margen Neto Real (%) por Mes (s/d si n < 3)", fontsize=11, fontweight="bold", pad=10)
    for i in range(len(cats_m_list)):
        for j in range(12):
            v = mat_m[i, j]
            ax1.text(j, i, "s/d" if np.isnan(v) else f"{v:.0f}%", ha="center", va="center", fontsize=7.5, fontweight="bold" if (not np.isnan(v) and v >= 35) else "normal", color="#64748B" if np.isnan(v) else "#0F172A")

    norm_g = mat_g / np.maximum(mat_g.max(axis=1, keepdims=True), 1.0)
    im2 = ax2.imshow(norm_g, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(12)); ax2.set_xticklabels([MONTH_SHORT[m] for m in range(1, 13)], fontsize=9, fontweight="bold")
    ax2.set_title("B) Ganancia Mensual Promedio (Miles CLP, normalizada)", fontsize=11, fontweight="bold", pad=10)
    for i in range(len(cats_m_list)):
        for j in range(12):
            v, nv = mat_g[i, j], norm_g[i, j]
            ax2.text(j, i, f"{v:,.0f}k" if abs(v) >= 1 else "0", ha="center", va="center", fontsize=7.5, fontweight="bold" if nv >= 0.75 else "normal", color="#FFFFFF" if nv > 0.65 else "#0F172A")
    fig.colorbar(im1, ax=ax1, fraction=0.025, pad=0.02)
    fig.colorbar(im2, ax=ax2, fraction=0.025, pad=0.02)
    fig.suptitle("Calendario Estacional 12 Meses Ordenado por Margen Neto % (Mayor a Menor)", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(CHARTS_DIR / "03_seasonality_margin_calendar.png")
    plt.close(fig)

    # --- 4. Profit Waterfall Bridge (H1 2024 -> H1 2025) ---
    h1_24 = d[(d["anio"] == 2024) & (d["mes"] <= 6)]
    h1_25 = d[(d["anio"] == 2025) & (d["mes"] <= 6)]
    v24 = h1_24[(h1_24["es_valida"] == 1) & (h1_24["venta_neta_clp"] > 0)]
    v25 = h1_25[(h1_25["es_valida"] == 1) & (h1_25["venta_neta_clp"] > 0)]

    n24, n25 = float(len(v24)), float(len(v25))
    vn24, vn25 = float(v24["venta_neta_clp"].sum()), float(v25["venta_neta_clp"].sum())
    g24_vp, g25_vp = float(v24["ganancia_neta_clp"].sum()), float(v25["ganancia_neta_clp"].sum())
    t24, t25 = vn24 / n24, vn25 / n25
    m24, m25 = g24_vp / vn24, g25_vp / vn25

    ef_vol = (n25 - n24) * t24 * m24
    ef_tkt = n25 * (t25 - t24) * m24
    m24_ch = {ch: (float(v24.loc[v24["canal"] == ch, "ganancia_neta_clp"].sum() / v24.loc[v24["canal"] == ch, "venta_neta_clp"].sum()) if v24.loc[v24["canal"] == ch, "venta_neta_clp"].sum() > 0 else m24) for ch in MAIN_CHANNELS}
    exp_mix = sum(float(v25.loc[v25["canal"] == ch, "venta_neta_clp"].sum()) * m24_ch[ch] for ch in MAIN_CHANNELS)
    ef_mix = exp_mix - (vn25 * m24)
    ef_mp = g25_vp - exp_mix
    ef_inc = float(h1_25.loc[h1_25["es_incidencia"] == 1, "ganancia_neta_clp"].sum()) - float(h1_24.loc[h1_24["es_incidencia"] == 1, "ganancia_neta_clp"].sum())
    ef_sp = float(h1_25.loc[(h1_25["es_valida"] == 1) & (h1_25["venta_neta_clp"] == 0), "ganancia_neta_clp"].sum()) - float(h1_24.loc[(h1_24["es_valida"] == 1) & (h1_24["venta_neta_clp"] == 0), "ganancia_neta_clp"].sum())
    g24_tot = float(h1_24["ganancia_neta_clp"].sum())
    g25_tot = float(h1_25["ganancia_neta_clp"].sum())
    assert abs(g24_tot + ef_vol + ef_tkt + ef_mix + ef_mp + ef_inc + ef_sp - g25_tot) < 1.0

    wf_steps = [
        ("H1 2024\n(Base)", "Base", g24_tot),
        ("Efecto\nVolumen", "Delta", ef_vol),
        ("Efecto\nTicket", "Delta", ef_tkt),
        ("Mix de\nCanales", "Delta", ef_mix),
        ("Margen Puro\n(Compresion)", "Delta", ef_mp),
        ("Incidencias\n/ Devol.", "Delta", ef_inc),
        ("Reg. sin\nPrecio", "Delta", ef_sp),
        ("H1 2025\n(Final)", "Final", g25_tot),
    ]
    fig, ax = plt.subplots(figsize=(13, 6.4), dpi=150)
    bottoms, heights, cols = [], [], []
    run_v = 0.0
    for lbl, tp, val in wf_steps:
        vm = val / 1e6
        if tp in ("Base", "Final"):
            bottoms.append(0.0); heights.append(vm); cols.append("#1E40AF")
            if tp == "Base": run_v = vm
        else:
            if vm >= 0:
                bottoms.append(run_v); heights.append(vm); cols.append("#10B981")
            else:
                bottoms.append(run_v + vm); heights.append(abs(vm)); cols.append("#DC2626")
            run_v += vm
    x = np.arange(len(wf_steps))
    ax.bar(x, heights, bottom=bottoms, width=0.58, color=cols, edgecolor="#0F172A", linewidth=0.7, zorder=3)
    cum = wf_steps[0][2] / 1e6
    for i in range(len(wf_steps) - 1):
        ax.plot([i + 0.29, i + 0.71], [cum, cum], color="#64748B", linestyle="--", lw=1.0, zorder=2)
        if i + 1 < len(wf_steps) - 1:
            cum += wf_steps[i + 1][2] / 1e6
    for i, ((_, tp, val), b, h) in enumerate(zip(wf_steps, bottoms, heights)):
        vm = val / 1e6
        txt = f"{vm:.2f}M" if tp in ("Base", "Final") else f"{vm:+.2f}M"
        ax.text(i, b + h + 0.22 if vm >= 0 else b - 0.45, txt, ha="center", va="bottom" if vm >= 0 else "top", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in wf_steps], fontsize=9, fontweight="bold")
    ax.set_ylabel("Ganancia Neta (Millones CLP, escala anonimizada)")
    ax.set_ylim(0, max(bottoms[i] + heights[i] for i in range(len(wf_steps))) + 2.0)
    ax.set_title("Profit Waterfall Bridge: Descomposicion Exacta de Ganancia (H1 2024 -> H1 2025)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_profit_waterfall_bridge.png")
    plt.close(fig)

    # --- 5. ABC-XYZ Matrix ---
    tot_g_all = float(df["ganancia_neta_clp"].sum())
    abc_mat = np.zeros((3, 3))
    abc_txt = [["" for _ in range(3)] for _ in range(3)]
    abc_json = []
    for i, a in enumerate(["A", "B", "C"]):
        for j, z in enumerate(["X", "Y", "Z"]):
            seg = a + z
            p_sub = d_prd[d_prd["segmento_abc_xyz"] == seg]
            f_sub = df[df["segmento_abc_xyz"] == seg]
            g_val = float(f_sub["ganancia_neta_clp"].sum())
            ord_v = int(f_sub["es_valida"].sum())
            inc_r = float(f_sub["es_incidencia"].mean()) * 100 if len(f_sub) else 0.0
            abc_mat[i, j] = g_val / 1e6
            abc_txt[i][j] = f"{seg} | {len(p_sub)} SKUs\nCLP {g_val/1e6:.2f}M ({g_val/tot_g_all*100:.1f}%)\n{ord_v:,} vtas | Inc:{inc_r:.1f}%"
            abc_json.append({"segmento": seg, "abc": a, "xyz": z, "skus": int(len(p_sub)), "ord_val": ord_v, "ganancia_clp": int(g_val), "pct_gan": round(g_val / tot_g_all * 100, 1), "inc_pct": round(inc_r, 1)})

    fig, ax = plt.subplots(figsize=(11.5, 6.6), dpi=150)
    im = ax.imshow(np.clip(abc_mat, 0, abc_mat.max()), cmap="YlGn", aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(["X: Estable (Evergreen)", "Y: Estacional / Variable", "Z: Erratico / Cola"], fontsize=10, fontweight="bold")
    ax.set_yticks(range(3)); ax.set_yticklabels(["A: Top 80% Ganancia", "B: 80%-95% Ganancia", "C: Cola 5% / Negativo"], fontsize=10, fontweight="bold")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, abc_txt[i][j], ha="center", va="center", fontsize=9.5, fontweight="bold", color="#FFFFFF" if abc_mat[i, j] > abc_mat.max() * 0.55 else "#0F172A")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cbar.set_label("Ganancia Neta Acumulada (Millones CLP)")
    ax.set_title("Matriz ABC-XYZ: Rentabilidad vs. Estabilidad de Demanda (2.266 SKUs)", fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "05_abc_xyz_inventory_matrix.png")
    plt.close(fig)

    # --- 6. What-If Prescriptive Scenarios ---
    vn_anual = float(v25["venta_neta_clp"].sum()) * 2.0
    gan_base = float(h1_25["ganancia_neta_clp"].sum()) * 2.0
    perd_pr = abs(float(v25.loc[v25["ganancia_neta_clp"] < 0, "ganancia_neta_clp"].sum())) * 2.0
    perd_in = abs(float(h1_25.loc[h1_25["es_incidencia"] == 1, "ganancia_neta_clp"].sum())) * 2.0

    # Pares con margen H1 2025 < 26% (compresion de margen)
    pair_m25 = v25.groupby(["categoria_inferida", "canal"]).apply(lambda g: g["ganancia_neta_clp"].sum() / g["venta_neta_clp"].sum(), include_groups=False)
    low_pairs = set(pair_m25[pair_m25 < 0.26].index.tolist())
    vn_low = float(v25[v25.apply(lambda r: (r["categoria_inferida"], r["canal"]) in low_pairs, axis=1)]["venta_neta_clp"].sum()) * 2.0

    sc_defs = [
        ("Base Actual\n(Run-Rate)", 0.0, 0.0, 0.0, 0.0),
        ("Conservador", 0.70, 0.30, 0.15, 0.08),
        ("Base\nRecomendado", 0.85, 0.50, 0.25, 0.10),
        ("Ambicioso", 0.95, 0.65, 0.35, 0.12),
    ]
    sc_rows = []
    for name, fp, fi, fm, dm in sc_defs:
        p1, p2, p3 = perd_pr * fp, perd_in * fi, vn_low * fm * dm
        tot = gan_base + p1 + p2 + p3
        sc_rows.append({"name": name, "base": gan_base, "p1": p1, "p2": p2, "p3": p3, "tot": tot, "crec": (tot - gan_base) / gan_base * 100, "margen": tot / vn_anual * 100})

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=150)
    xs = np.arange(len(sc_rows))
    b0 = np.array([r["base"] for r in sc_rows]) / 1e6
    b1 = np.array([r["p1"] for r in sc_rows]) / 1e6
    b2 = np.array([r["p2"] for r in sc_rows]) / 1e6
    b3 = np.array([r["p3"] for r in sc_rows]) / 1e6
    ax.bar(xs, b0, width=0.52, color="#334155", label="Base Actual (Run-Rate H1 2025 x2)")
    ax.bar(xs, b1, bottom=b0, width=0.52, color="#F59E0B", label="+ Gobierno Precios")
    ax.bar(xs, b2, bottom=b0 + b1, width=0.52, color="#10B981", label="+ Filtro Anti-Devoluciones")
    ax.bar(xs, b3, bottom=b0 + b1 + b2, width=0.52, color="#2563EB", label="+ Mix Nichos Ganadores (Walmart/Shopify)")
    for i, r in enumerate(sc_rows):
        tot_m = r["tot"] / 1e6
        c_s = f" (+{r['crec']:.1f}%)" if r["crec"] > 0 else ""
        ax.text(i, tot_m + 0.4, f"CLP {tot_m:.2f}M{c_s}\nMargen: {r['margen']:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_xticks(xs); ax.set_xticklabels([r["name"] for r in sc_rows], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Ganancia Neta Anual Proyectada (Millones CLP)")
    ax.set_ylim(0, max(r["tot"] for r in sc_rows) / 1e6 * 1.25)
    ax.set_title("Simulador Prescriptivo (What-If): Impacto Anual Estimado por Palanca", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "06_what_if_scenarios.png")
    plt.close(fig)

    # --- 7. Export JSON payload for Interactive Standalone HTML Dashboard ---
    # Granularidad mensual x canal x categoria (compacta ~1.200 filas para filtros instantaneos en navegador!)
    grp = (
        d.groupby(["anio", "mes", "anio_mes", "canal", "categoria_inferida"], as_index=False)
        .agg(
            ord_tot=("venta_id", "count"),
            ord_val=("es_valida", "sum"),
            ord_inc=("es_incidencia", "sum"),
            venta_bruta=("venta_bruta_clp", "sum"),
            venta_neta=("venta_neta_clp", "sum"),
            ganancia_tot=("ganancia_neta_clp", "sum"),
            ganancia_cp=("ganancia_neta_clp", lambda s: s[(d.loc[s.index, "es_valida"] == 1) & (d.loc[s.index, "venta_neta_clp"] > 0)].sum()),
            vn_cp=("venta_neta_clp", lambda s: s[(d.loc[s.index, "es_valida"] == 1) & (d.loc[s.index, "venta_neta_clp"] > 0)].sum()),
        )
    )

    top_skus = (
        d.groupby(["producto_normalizado", "categoria_inferida", "segmento_abc_xyz", "candidato_dropi_shopify"], as_index=False)
        .agg(
            ord_val=("es_valida", "sum"),
            ord_tot=("venta_id", "count"),
            ord_inc=("es_incidencia", "sum"),
            venta_bruta=("venta_bruta_clp", "sum"),
            ganancia=("ganancia_neta_clp", "sum"),
            gan_cp=("ganancia_neta_clp", lambda s: s[(d.loc[s.index, "es_valida"] == 1) & (d.loc[s.index, "venta_neta_clp"] > 0)].sum()),
            vn_cp=("venta_neta_clp", lambda s: s[(d.loc[s.index, "es_valida"] == 1) & (d.loc[s.index, "venta_neta_clp"] > 0)].sum()),
        )
        .sort_values("ganancia", ascending=False)
        .head(40)
    )
    top_skus["margen_pct"] = np.where(top_skus["vn_cp"] > 0, np.round(top_skus["gan_cp"] / top_skus["vn_cp"] * 100, 1), 0.0)
    top_skus["inc_pct"] = np.where(top_skus["ord_tot"] > 0, np.round(top_skus["ord_inc"] / top_skus["ord_tot"] * 100, 1), 0.0)

    payload = {
        "meta": {
            "chi2": round(chi2, 2),
            "dof": dof,
            "cramer_v": round(cramer_v, 3),
            "total_skus": int(len(d_prd)),
            "total_rows": int(len(df)),
        },
        "records": grp.to_dict(orient="records"),
        "waterfall": [{"label": lbl.replace("\n", " "), "tipo": tp, "valor": round(val)} for lbl, tp, val in wf_steps],
        "abc_xyz": abc_json,
        "what_if_base": {
            "vn_anual": round(vn_anual),
            "gan_base": round(gan_base),
            "perd_pricing": round(perd_pr),
            "perd_inc": round(perd_in),
            "vn_low_margin": round(vn_low),
        },
        "top_skus": top_skus[["producto_normalizado", "categoria_inferida", "segmento_abc_xyz", "candidato_dropi_shopify", "ord_val", "venta_bruta", "ganancia", "margen_pct", "inc_pct"]].to_dict(orient="records"),
    }
    (DASH_DIR / "dashboard_data.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    print("PUBLIC ANALYTICS BUILD COMPLETE")
    print(f"Chi2={chi2:.2f}, V={cramer_v:.3f}")
    print(f"Waterfall H1 24 -> H1 25: {g24_tot:,.0f} -> {g25_tot:,.0f} (Vol={ef_vol:+,.0f}, Tkt={ef_tkt:+,.0f}, Mix={ef_mix:+,.0f}, Margen={ef_mp:+,.0f}, Inc={ef_inc:+,.0f}, SinP={ef_sp:+,.0f})")
    print(f"What-If Base Recomendado: {sc_rows[2]['tot']:,.0f} (+{sc_rows[2]['crec']:.1f}%, Margen {sc_rows[2]['margen']:.1f}%)")


if __name__ == "__main__":
    main()
