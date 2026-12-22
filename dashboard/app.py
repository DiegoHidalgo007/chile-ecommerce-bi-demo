# -*- coding: utf-8 -*-
"""
Dashboard Interactivo BI — E-commerce Multicanal Chile (2023-2025)
Ejecucion local: streamlit run dashboard/app.py
Despliegue gratuito: Streamlit Community Cloud apuntando a dashboard/app.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MAIN_CHANNELS = ["Falabella", "Mercado Libre", "Cencosud", "Walmart"]

st.set_page_config(
    page_title="Chile E-commerce BI Analytics",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data():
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


def fmt_clp(v: float) -> str:
    return f"CLP {v:,.0f}".replace(",", ".")


df_all, d_prd = load_data()
df_main = df_all[df_all["canal"].isin(MAIN_CHANNELS)].copy()

st.title("📊 Chile E-commerce Multichannel BI Analytics (2023–2025)")
st.caption(
    "Dataset 100% anonimizado y escalado por confidencialidad (márgenes %, índices Lift, χ², "
    "estacionalidad y segmentos ABC–XYZ intactos). Modelo Estrella: 9.577 órdenes · 2.266 SKUs."
)

# Sidebar filters
st.sidebar.header("Filtros Globales")
years = sorted(df_main["anio"].dropna().astype(int).unique().tolist())
sel_years = st.sidebar.multiselect("Año", years, default=years)
sel_channels = st.sidebar.multiselect("Canal", MAIN_CHANNELS, default=MAIN_CHANNELS)
cats = sorted(df_main["categoria_inferida"].dropna().unique().tolist())
sel_cats = st.sidebar.multiselect("Categoría", cats, default=cats)

dff = df_main[
    df_main["anio"].isin(sel_years)
    & df_main["canal"].isin(sel_channels)
    & df_main["categoria_inferida"].isin(sel_cats)
].copy()
dff_vp = dff[(dff["es_valida"] == 1) & (dff["venta_neta_clp"] > 0)]

# KPI Row
vb = float(dff["venta_bruta_clp"].sum())
gan = float(dff["ganancia_neta_clp"].sum())
vn_cp = float(dff_vp["venta_neta_clp"].sum())
gan_cp = float(dff_vp["ganancia_neta_clp"].sum())
margen = (gan_cp / vn_cp * 100) if vn_cp > 0 else 0.0
ord_v = int(dff["es_valida"].sum())
inc_pct = (dff["es_incidencia"].mean() * 100) if len(dff) else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Venta Bruta (c/ IVA)", fmt_clp(vb))
c2.metric("Ganancia Neta Total", fmt_clp(gan))
c3.metric("Margen Neto Ponderado", f"{margen:.1f}%")
c4.metric("Órdenes Válidas", f"{ord_v:,}".replace(",", "."))
c5.metric("Tasa de Incidencia", f"{inc_pct:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Ejecutivo & Canales",
    "🗺️ Afinidad & Estacionalidad",
    "🧱 Profit Bridge & ABC–XYZ",
    "🎛️ Simulador What-If",
])

with tab1:
    col_a, col_b = st.columns([2, 1])
    with col_a:
        m_df = (
            dff.groupby("anio_mes", as_index=False)
            .agg(venta_bruta=("venta_bruta_clp", "sum"), ganancia=("ganancia_neta_clp", "sum"))
            .sort_values("anio_mes")
        )
        fig_m = go.Figure()
        fig_m.add_bar(x=m_df["anio_mes"], y=m_df["venta_bruta"] / 1e6, name="Venta Bruta (MM CLP)", marker_color="#2563EB")
        fig_m.add_bar(x=m_df["anio_mes"], y=m_df["ganancia"] / 1e6, name="Ganancia Neta (MM CLP)", marker_color="#10B981")
        fig_m.update_layout(title="Evolución Mensual: Venta Bruta vs. Ganancia Neta (MM CLP)", barmode="group", height=400)
        st.plotly_chart(fig_m, use_container_width=True)

    with col_b:
        ch_df = (
            dff.groupby("canal", as_index=False)
            .agg(ganancia=("ganancia_neta_clp", "sum"), ord_val=("es_valida", "sum"))
            .sort_values("ganancia", ascending=False)
        )
        fig_c = px.bar(ch_df, x="canal", y="ganancia", color="canal", title="Ganancia Neta por Canal (CLP)", height=400)
        fig_c.update_layout(showlegend=False)
        st.plotly_chart(fig_c, use_container_width=True)

with tab2:
    piv_m = (
        dff_vp.groupby(["categoria_inferida", "canal"])
        .apply(lambda g: (g["ganancia_neta_clp"].sum() / g["venta_neta_clp"].sum() * 100) if len(g) >= 5 else np.nan, include_groups=False)
        .unstack()
    )
    fig_hm = px.imshow(
        piv_m.round(1),
        text_auto=True,
        color_continuous_scale="RdYlGn",
        zmin=12,
        zmax=46,
        title="Margen Neto Ponderado (%) por Categoría × Canal (n ≥ 5)",
        height=520,
    )
    st.plotly_chart(fig_hm, use_container_width=True)

with tab3:
    h1_24 = df_main[(df_main["anio"] == 2024) & (df_main["mes"] <= 6)]
    h1_25 = df_main[(df_main["anio"] == 2025) & (df_main["mes"] <= 6)]
    v24 = h1_24[(h1_24["es_valida"] == 1) & (h1_24["venta_neta_clp"] > 0)]
    v25 = h1_25[(h1_25["es_valida"] == 1) & (h1_25["venta_neta_clp"] > 0)]
    n24, n25 = float(len(v24)), float(len(v25))
    vn24, vn25 = float(v24["venta_neta_clp"].sum()), float(v25["venta_neta_clp"].sum())
    g24_vp, g25_vp = float(v24["ganancia_neta_clp"].sum()), float(v25["ganancia_neta_clp"].sum())
    t24, t25, m24 = vn24 / n24, vn25 / n25, g24_vp / vn24
    ef_vol = (n25 - n24) * t24 * m24
    ef_tkt = n25 * (t25 - t24) * m24
    m24_ch = {ch: (float(v24.loc[v24["canal"] == ch, "ganancia_neta_clp"].sum() / v24.loc[v24["canal"] == ch, "venta_neta_clp"].sum()) if v24.loc[v24["canal"] == ch, "venta_neta_clp"].sum() > 0 else m24) for ch in MAIN_CHANNELS}
    exp_mix = sum(float(v25.loc[v25["canal"] == ch, "venta_neta_clp"].sum()) * m24_ch[ch] for ch in MAIN_CHANNELS)
    ef_mix = exp_mix - (vn25 * m24)
    ef_mp = g25_vp - exp_mix
    ef_inc = float(h1_25.loc[h1_25["es_incidencia"] == 1, "ganancia_neta_clp"].sum()) - float(h1_24.loc[h1_24["es_incidencia"] == 1, "ganancia_neta_clp"].sum())
    ef_sp = float(h1_25.loc[(h1_25["es_valida"] == 1) & (h1_25["venta_neta_clp"] == 0), "ganancia_neta_clp"].sum()) - float(h1_24.loc[(h1_24["es_valida"] == 1) & (h1_24["venta_neta_clp"] == 0), "ganancia_neta_clp"].sum())
    g24_tot, g25_tot = float(h1_24["ganancia_neta_clp"].sum()), float(h1_25["ganancia_neta_clp"].sum())

    fig_wf = go.Figure(go.Waterfall(
        x=["H1 2024", "Volumen", "Ticket", "Mix", "Margen Puro", "Incidencias", "Reg. s/Precio", "H1 2025"],
        measure=["absolute", "relative", "relative", "relative", "relative", "relative", "relative", "total"],
        y=[g24_tot / 1e6, ef_vol / 1e6, ef_tkt / 1e6, ef_mix / 1e6, ef_mp / 1e6, ef_inc / 1e6, ef_sp / 1e6, g25_tot / 1e6],
        texttemplate="%{y:.2f}M",
    ))
    fig_wf.update_layout(title="Profit Waterfall Bridge (H1 2024 → H1 2025, MM CLP)", height=420)
    st.plotly_chart(fig_wf, use_container_width=True)

    st.subheader("Top 25 SKUs por Ganancia Neta (Filtro Activo)")
    top_s = (
        dff.groupby(["producto_normalizado", "categoria_inferida", "segmento_abc_xyz", "candidato_dropi_shopify"], as_index=False)
        .agg(ord_val=("es_valida", "sum"), venta_bruta=("venta_bruta_clp", "sum"), ganancia=("ganancia_neta_clp", "sum"))
        .sort_values("ganancia", ascending=False)
        .head(25)
    )
    st.dataframe(top_s, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Simulador Prescriptivo What-If (Run-Rate Anual H1 2025 × 2)")
    vn_anual = float(v25["venta_neta_clp"].sum()) * 2.0
    gan_base = float(h1_25["ganancia_neta_clp"].sum()) * 2.0
    perd_pr = abs(float(v25.loc[v25["ganancia_neta_clp"] < 0, "ganancia_neta_clp"].sum())) * 2.0
    perd_in = abs(float(h1_25.loc[h1_25["es_incidencia"] == 1, "ganancia_neta_clp"].sum())) * 2.0
    pair_m25 = v25.groupby(["categoria_inferida", "canal"]).apply(lambda g: g["ganancia_neta_clp"].sum() / g["venta_neta_clp"].sum(), include_groups=False)
    low_pairs = set(pair_m25[pair_m25 < 0.26].index.tolist())
    vn_low = float(v25[v25.apply(lambda r: (r["categoria_inferida"], r["canal"]) in low_pairs, axis=1)]["venta_neta_clp"].sum()) * 2.0

    sc1, sc2, sc3, sc4 = st.columns(4)
    f_pr = sc1.slider("Recuperación fugas de pricing (%)", 0, 100, 85) / 100.0
    f_in = sc2.slider("Reducción pérdidas por incidencias (%)", 0, 80, 50) / 100.0
    f_mx = sc3.slider("Volumen bajo margen reasignado (%)", 0, 50, 25) / 100.0
    d_mg = sc4.slider("Mejora margen del volumen reasignado (pp)", 2, 18, 10) / 100.0

    p1, p2, p3 = perd_pr * f_pr, perd_in * f_in, vn_low * f_mx * d_mg
    gan_proy = gan_base + p1 + p2 + p3
    k1, k2, k3 = st.columns(3)
    k1.metric("Ganancia Base Anual", fmt_clp(gan_base), f"Margen {gan_base/vn_anual*100:.1f}%")
    k2.metric("Ganancia Proyectada", fmt_clp(gan_proy), f"+{(gan_proy-gan_base)/gan_base*100:.1f}%")
    k3.metric("Incremento Neto Anual", fmt_clp(p1 + p2 + p3), f"Margen {gan_proy/vn_anual*100:.1f}%")

    fig_wi = go.Figure()
    fig_wi.add_bar(x=["Base Actual", "Escenario Simulado"], y=[gan_base / 1e6, gan_base / 1e6], name="Base Actual", marker_color="#334155")
    fig_wi.add_bar(x=["Base Actual", "Escenario Simulado"], y=[0, p1 / 1e6], name="+ Gobierno Precios", marker_color="#F59E0B")
    fig_wi.add_bar(x=["Base Actual", "Escenario Simulado"], y=[0, p2 / 1e6], name="+ Filtro Incidencias", marker_color="#10B981")
    fig_wi.add_bar(x=["Base Actual", "Escenario Simulado"], y=[0, p3 / 1e6], name="+ Mix Nichos Ganadores", marker_color="#2563EB")
    fig_wi.update_layout(barmode="stack", title="Impacto Anual Simulado (MM CLP)", height=400)
    st.plotly_chart(fig_wi, use_container_width=True)
