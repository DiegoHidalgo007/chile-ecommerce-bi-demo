# -*- coding: utf-8 -*-
"""
Genera dashboard/index.html (dashboard interactivo standalone con Plotly.js + Tailwind CDN
y datos JSON embebidos) para abrir con doble clic sin servidor y publicar en GitHub Pages.

Uso: python src/build_html_dashboard.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "dashboard" / "dashboard_data.json"
OUT_HTML = ROOT / "dashboard" / "index.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Chile E-commerce BI Analytics (2023–2025)</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body { background: #0f172a; color: #e2e8f0; font-family: Inter, system-ui, -apple-system, sans-serif; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 14px; }
    .tab-btn { transition: all 0.15s; }
    .tab-btn.active { background: #2563eb; color: #ffffff; border-color: #3b82f6; }
  </style>
</head>
<body class="min-h-screen p-4 md:p-6">
  <div class="max-w-7xl mx-auto space-y-5">
    <!-- Header -->
    <header class="card p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
      <div>
        <div class="flex items-center gap-2 text-xs uppercase tracking-wider text-sky-400 font-semibold">
          <span>Business Intelligence Portfolio</span> · <span>Chile E-commerce 2023–2025</span>
        </div>
        <h1 class="text-2xl md:text-3xl font-bold text-white mt-1">Análisis Multicanal, Afinidad y Simulador Prescriptivo</h1>
        <p class="text-sm text-slate-400 mt-1">
          Modelo Estrella anonimizado (<span id="meta-rows"></span> órdenes · <span id="meta-skus"></span> SKUs · 4 marketplaces chilenos · χ² = <span id="meta-chi2"></span> · V de Cramér = <span id="meta-v"></span>).
          <span class="text-slate-500">Montos CLP escalados por confidencialidad; porcentajes, afinidades y tendencias 100% preservados.</span>
        </p>
      </div>
      <!-- Filters -->
      <div class="flex flex-wrap gap-2">
        <select id="f-year" class="bg-slate-800 border border-slate-600 text-sm rounded-lg px-3 py-2 text-slate-100">
          <option value="ALL">Año: Todos (2023–2025)</option>
          <option value="2023">2023 (Jun–Dic)</option>
          <option value="2024">2024 (12 meses)</option>
          <option value="2025">2025 (H1 Ene–Jun)</option>
        </select>
        <select id="f-channel" class="bg-slate-800 border border-slate-600 text-sm rounded-lg px-3 py-2 text-slate-100">
          <option value="ALL">Canal: Todos (4)</option>
          <option value="Falabella">Falabella</option>
          <option value="Mercado Libre">Mercado Libre</option>
          <option value="Walmart">Walmart</option>
          <option value="Cencosud">Cencosud</option>
        </select>
        <select id="f-cat" class="bg-slate-800 border border-slate-600 text-sm rounded-lg px-3 py-2 text-slate-100">
          <option value="ALL">Categoría: Todas</option>
        </select>
      </div>
    </header>

    <!-- KPI Cards -->
    <section class="grid grid-cols-2 md:grid-cols-5 gap-3">
      <div class="card p-4">
        <div class="text-xs text-slate-400 uppercase">Venta Bruta (c/ IVA)</div>
        <div id="kpi-vb" class="text-xl md:text-2xl font-bold text-white mt-1">-</div>
      </div>
      <div class="card p-4">
        <div class="text-xs text-slate-400 uppercase">Ganancia Neta Total</div>
        <div id="kpi-gan" class="text-xl md:text-2xl font-bold text-emerald-400 mt-1">-</div>
      </div>
      <div class="card p-4">
        <div class="text-xs text-slate-400 uppercase">Margen Neto Pond.</div>
        <div id="kpi-mg" class="text-xl md:text-2xl font-bold text-sky-400 mt-1">-</div>
      </div>
      <div class="card p-4">
        <div class="text-xs text-slate-400 uppercase">Órdenes Válidas</div>
        <div id="kpi-ord" class="text-xl md:text-2xl font-bold text-white mt-1">-</div>
      </div>
      <div class="card p-4">
        <div class="text-xs text-slate-400 uppercase">Tasa de Incidencia</div>
        <div id="kpi-inc" class="text-xl md:text-2xl font-bold text-amber-400 mt-1">-</div>
      </div>
    </section>

    <!-- Tabs -->
    <nav class="flex flex-wrap gap-2">
      <button onclick="switchTab('exec')" id="btn-exec" class="tab-btn active px-4 py-2 rounded-lg text-sm font-semibold border border-slate-700 bg-slate-800">1. Ejecutivo &amp; Canales</button>
      <button onclick="switchTab('aff')" id="btn-aff" class="tab-btn px-4 py-2 rounded-lg text-sm font-semibold border border-slate-700 bg-slate-800">2. Afinidad &amp; Estacionalidad</button>
      <button onclick="switchTab('bi')" id="btn-bi" class="tab-btn px-4 py-2 rounded-lg text-sm font-semibold border border-slate-700 bg-slate-800">3. Profit Bridge &amp; ABC–XYZ</button>
      <button onclick="switchTab('whatif')" id="btn-whatif" class="tab-btn px-4 py-2 rounded-lg text-sm font-semibold border border-slate-700 bg-slate-800">4. Simulador What-If</button>
    </nav>

    <!-- Tab 1: Executive -->
    <section id="tab-exec" class="grid grid-cols-1 lg:grid-cols-3 gap-4">
      <div class="card p-4 lg:col-span-2">
        <div id="chart-monthly" style="height:390px;"></div>
      </div>
      <div class="card p-4">
        <div id="chart-channels" style="height:390px;"></div>
      </div>
      <div class="card p-4 lg:col-span-3">
        <div id="chart-cats" style="height:370px;"></div>
      </div>
    </section>

    <!-- Tab 2: Affinity & Seasonality -->
    <section id="tab-aff" class="hidden grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="card p-4">
        <div id="chart-hm-margin" style="height:500px;"></div>
      </div>
      <div class="card p-4">
        <div id="chart-season" style="height:500px;"></div>
      </div>
    </section>

    <!-- Tab 3: BI Advanced -->
    <section id="tab-bi" class="hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="card p-4"><div id="chart-waterfall" style="height:410px;"></div></div>
        <div class="card p-4"><div id="chart-abcxyz" style="height:410px;"></div></div>
      </div>
      <div class="card p-4">
        <div class="flex flex-col gap-3 mb-3">
          <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <h2 class="text-base font-bold text-white">Top 40 SKUs por Ganancia Neta (con clasificación ABC–XYZ)</h2>
              <p id="sku-count" class="text-xs text-slate-400 mt-0.5"></p>
            </div>
            <input id="sku-search" type="text" placeholder="Buscar producto..." class="bg-slate-800 border border-slate-600 text-sm rounded-lg px-3 py-1.5 text-slate-100 w-full sm:w-64" />
          </div>
          <div class="flex flex-wrap gap-2">
            <select id="sku-cat" class="bg-slate-800 border border-slate-600 text-xs rounded-lg px-3 py-1.5 text-slate-100">
              <option value="ALL">Categoría: Todas</option>
            </select>
            <select id="sku-margin" class="bg-slate-800 border border-slate-600 text-xs rounded-lg px-3 py-1.5 text-slate-100">
              <option value="0">Margen mín.: Todos</option>
              <option value="20">Margen ≥ 20%</option>
              <option value="25">Margen ≥ 25%</option>
              <option value="30">Margen ≥ 30%</option>
              <option value="35">Margen ≥ 35%</option>
              <option value="40">Margen ≥ 40%</option>
              <option value="50">Margen ≥ 50%</option>
            </select>
            <select id="sku-inc" class="bg-slate-800 border border-slate-600 text-xs rounded-lg px-3 py-1.5 text-slate-100">
              <option value="100">Incidencia máx.: Todas</option>
              <option value="5">Incidencia ≤ 5% (Muy bajo)</option>
              <option value="10">Incidencia ≤ 10% (Seguro)</option>
              <option value="15">Incidencia ≤ 15% (Moderado)</option>
            </select>
            <select id="sku-sort" class="bg-slate-800 border border-slate-600 text-xs rounded-lg px-3 py-1.5 text-slate-100">
              <option value="ganancia_desc">Orden: Ganancia CLP (Mayor ↓)</option>
              <option value="margen_desc">Orden: Margen % (Mayor ↓)</option>
              <option value="ord_desc">Orden: Órdenes Válidas (Mayor ↓)</option>
              <option value="inc_asc">Orden: Incidencia % (Menor ↑)</option>
            </select>
          </div>
        </div>
        <div class="overflow-x-auto max-h-96">
          <table class="w-full text-sm text-left">
            <thead class="text-xs uppercase bg-slate-800 text-slate-300 sticky top-0">
              <tr>
                <th class="px-3 py-2">Producto</th>
                <th class="px-3 py-2">Categoría</th>
                <th class="px-3 py-2">ABC-XYZ</th>
                <th class="px-3 py-2 text-right">Órd. Vál.</th>
                <th class="px-3 py-2 text-right">Ganancia CLP</th>
                <th class="px-3 py-2 text-right">Margen %</th>
                <th class="px-3 py-2 text-right">Incid. %</th>
                <th class="px-3 py-2">Dropi/Shopify</th>
              </tr>
            </thead>
            <tbody id="sku-tbody" class="divide-y divide-slate-700/60"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- Tab 4: What-If Simulator -->
    <section id="tab-whatif" class="hidden space-y-4">
      <div class="card p-5 grid grid-cols-1 md:grid-cols-4 gap-4">
        <div>
          <label class="text-xs text-slate-300 font-semibold">Palanca 1: Recuperar pérdidas pricing</label>
          <input id="s-pr" type="range" min="0" max="100" value="85" class="w-full mt-2 accent-amber-400" />
          <div class="text-sm font-bold text-amber-400 mt-1"><span id="v-pr">85</span>%</div>
        </div>
        <div>
          <label class="text-xs text-slate-300 font-semibold">Palanca 2: Reducir pérdidas devoluciones</label>
          <input id="s-in" type="range" min="0" max="80" value="50" class="w-full mt-2 accent-emerald-400" />
          <div class="text-sm font-bold text-emerald-400 mt-1"><span id="v-in">50</span>%</div>
        </div>
        <div>
          <label class="text-xs text-slate-300 font-semibold">Palanca 3: Volumen bajo margen reasignado</label>
          <input id="s-mx" type="range" min="0" max="50" value="25" class="w-full mt-2 accent-blue-400" />
          <div class="text-sm font-bold text-blue-400 mt-1"><span id="v-mx">25</span>%</div>
        </div>
        <div>
          <label class="text-xs text-slate-300 font-semibold">Mejora de margen al reasignar (pp)</label>
          <input id="s-dm" type="range" min="2" max="18" value="10" class="w-full mt-2 accent-sky-400" />
          <div class="text-sm font-bold text-sky-400 mt-1">+<span id="v-dm">10</span> pp</div>
        </div>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-3 gap-3">
        <div class="card p-4"><div class="text-xs text-slate-400 uppercase">Ganancia Base Anual (Run-Rate H1 25 ×2)</div><div id="wi-base" class="text-2xl font-bold text-white mt-1">-</div></div>
        <div class="card p-4"><div class="text-xs text-slate-400 uppercase">Ganancia Anual Simulada</div><div id="wi-proy" class="text-2xl font-bold text-emerald-400 mt-1">-</div></div>
        <div class="card p-4"><div class="text-xs text-slate-400 uppercase">Incremento Estimado / Margen</div><div id="wi-delta" class="text-2xl font-bold text-sky-400 mt-1">-</div></div>
      </div>
      <div class="card p-4">
        <div id="chart-whatif" style="height:400px;"></div>
      </div>
    </section>
  </div>

<script>
const DATA = __PAYLOAD_JSON__;
const fmtCLP = (v) => "CLP " + Math.round(v).toLocaleString("es-CL");
function darkLayout(extra = {}) {
  const base = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#e2e8f0", size: 12 },
    margin: { t: 62, r: 24, b: 48, l: 60 },
    xaxis: { gridcolor: "#334155", automargin: true },
    yaxis: { gridcolor: "#334155", automargin: true },
  };
  return {
    ...base,
    ...extra,
    margin: { ...base.margin, ...(extra.margin || {}) },
    xaxis: { ...base.xaxis, ...(extra.xaxis || {}) },
    yaxis: { ...base.yaxis, ...(extra.yaxis || {}) },
  };
}
const CHANNELS = ["Falabella", "Mercado Libre", "Cencosud", "Walmart"];
const MONTHS_ES = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"];

document.getElementById("meta-rows").textContent = DATA.meta.total_rows.toLocaleString("es-CL");
document.getElementById("meta-skus").textContent = DATA.meta.total_skus.toLocaleString("es-CL");
document.getElementById("meta-chi2").textContent = DATA.meta.chi2.toLocaleString("es-CL");
document.getElementById("meta-v").textContent = DATA.meta.cramer_v;

// Populate category filter
const allCats = [...new Set(DATA.records.map(r => r.categoria_inferida))].sort();
const catSel = document.getElementById("f-cat");
allCats.forEach(c => { const o = document.createElement("option"); o.value = c; o.textContent = c; catSel.appendChild(o); });

function getFiltered() {
  const y = document.getElementById("f-year").value;
  const ch = document.getElementById("f-channel").value;
  const cat = document.getElementById("f-cat").value;
  return DATA.records.filter(r =>
    (y === "ALL" || String(r.anio) === y) &&
    (ch === "ALL" || r.canal === ch) &&
    (cat === "ALL" || r.categoria_inferida === cat)
  );
}

function renderAll() {
  const rows = getFiltered();
  let vb = 0, gan = 0, gcp = 0, vncp = 0, ordv = 0, ordt = 0, ordi = 0;
  rows.forEach(r => {
    vb += r.venta_bruta; gan += r.ganancia_tot; gcp += r.ganancia_cp;
    vncp += r.vn_cp; ordv += r.ord_val; ordt += r.ord_tot; ordi += r.ord_inc;
  });
  document.getElementById("kpi-vb").textContent = fmtCLP(vb);
  document.getElementById("kpi-gan").textContent = fmtCLP(gan);
  document.getElementById("kpi-mg").textContent = vncp > 0 ? (gcp / vncp * 100).toFixed(1) + "%" : "0.0%";
  document.getElementById("kpi-ord").textContent = ordv.toLocaleString("es-CL");
  document.getElementById("kpi-inc").textContent = ordt > 0 ? (ordi / ordt * 100).toFixed(1) + "%" : "0.0%";

  // Monthly chart
  const byM = {};
  rows.forEach(r => {
    if (!byM[r.anio_mes]) byM[r.anio_mes] = { vb: 0, gan: 0 };
    byM[r.anio_mes].vb += r.venta_bruta;
    byM[r.anio_mes].gan += r.ganancia_tot;
  });
  const mKeys = Object.keys(byM).sort();
  Plotly.newPlot("chart-monthly", [
    { x: mKeys, y: mKeys.map(k => byM[k].vb / 1e6), type: "bar", name: "Venta Bruta (MM CLP)", marker: { color: "#2563eb" } },
    { x: mKeys, y: mKeys.map(k => byM[k].gan / 1e6), type: "bar", name: "Ganancia Neta (MM CLP)", marker: { color: "#10b981" } }
  ], darkLayout({
    title: { text: "Evolución Mensual (MM CLP)", y: 0.97 },
    barmode: "group",
    margin: { t: 78, b: 56, l: 55, r: 20 },
    xaxis: { type: "category", tickangle: -35 },
    legend: { orientation: "h", y: 1.07, x: 0 }
  }), { responsive: true });

  // Channels chart
  const byCh = {};
  rows.forEach(r => {
    if (!byCh[r.canal]) byCh[r.canal] = { gan: 0, gcp: 0, vncp: 0 };
    byCh[r.canal].gan += r.ganancia_tot; byCh[r.canal].gcp += r.ganancia_cp; byCh[r.canal].vncp += r.vn_cp;
  });
  const chKeys = Object.keys(byCh).sort((a,b) => byCh[b].gan - byCh[a].gan);
  const chCols = { "Falabella": "#2563eb", "Mercado Libre": "#f59e0b", "Walmart": "#10b981", "Cencosud": "#dc2626" };
  const chVals = chKeys.map(k => +(byCh[k].gan / 1e6).toFixed(2));
  const chMax = Math.max(...chVals, 1);
  Plotly.newPlot("chart-channels", [{
    x: chKeys,
    y: chVals,
    text: chKeys.map(k => `${(byCh[k].gan/1e6).toFixed(1)}M (${byCh[k].vncp > 0 ? (byCh[k].gcp / byCh[k].vncp * 100).toFixed(1) + "%" : "s/d"})`),
    textposition: "outside",
    type: "bar",
    marker: { color: chKeys.map(k => chCols[k] || "#64748b") }
  }], darkLayout({
    title: { text: "Ganancia por Canal (MM CLP y Margen %)", y: 0.97 },
    margin: { t: 68, b: 48, l: 48, r: 20 },
    xaxis: { type: "category" },
    yaxis: { range: [0, chMax * 1.18] }
  }), { responsive: true });

  // Categories chart
  const byCat = {};
  rows.forEach(r => {
    if (!byCat[r.categoria_inferida]) byCat[r.categoria_inferida] = { gan: 0, gcp: 0, vncp: 0 };
    byCat[r.categoria_inferida].gan += r.ganancia_tot; byCat[r.categoria_inferida].gcp += r.ganancia_cp; byCat[r.categoria_inferida].vncp += r.vn_cp;
  });
  const cKeys = Object.keys(byCat).sort((a,b) => byCat[a].gan - byCat[b].gan);
  const cVals = cKeys.map(k => +(byCat[k].gan / 1e6).toFixed(2));
  const cMax = Math.max(...cVals, 1);
  Plotly.newPlot("chart-cats", [{
    y: cKeys,
    x: cVals,
    text: cKeys.map(k => `${(byCat[k].gan/1e6).toFixed(2)}M (${byCat[k].vncp>0?(byCat[k].gcp/byCat[k].vncp*100).toFixed(0):0}%)`),
    textposition: "outside",
    orientation: "h",
    type: "bar",
    marker: { color: "#0ea5e9" }
  }], darkLayout({
    title: { text: "Ganancia Neta por Categoría (MM CLP y Margen %)", y: 0.97 },
    margin: { t: 54, r: 105, b: 40, l: 195 },
    xaxis: { range: [0, cMax * 1.22] },
    yaxis: { type: "category" }
  }), { responsive: true });

  // Heatmap Margen Categoria x Canal
  const zMat = allCats.map(cat => CHANNELS.map(ch => {
    let g = 0, v = 0, n = 0;
    rows.forEach(r => { if (r.categoria_inferida === cat && r.canal === ch) { g += r.ganancia_cp; v += r.vn_cp; n += r.ord_val; } });
    return (n >= 5 && v > 0) ? +(g / v * 100).toFixed(1) : null;
  }));
  Plotly.newPlot("chart-hm-margin", [{
    z: zMat, x: CHANNELS, y: allCats, type: "heatmap",
    colorscale: [[0, "#dc2626"], [0.45, "#f59e0b"], [1, "#10b981"]],
    zmin: 12, zmax: 45,
    text: zMat.map(row => row.map(v => v === null ? "s/d" : v + "%")),
    texttemplate: "%{text}", hoverongaps: false
  }], darkLayout({
    title: { text: "Margen Neto (%) por Categoría × Canal (n ≥ 5)", y: 0.97 },
    margin: { t: 56, r: 20, b: 44, l: 190 },
    xaxis: { type: "category" },
    yaxis: { type: "category" }
  }), { responsive: true });

  // Seasonality 12M
  const byMes = Array.from({length: 12}, () => ({ gan: 0, gcp: 0, vncp: 0, yrs: new Set() }));
  rows.forEach(r => {
    const idx = r.mes - 1;
    byMes[idx].gan += r.ganancia_tot; byMes[idx].gcp += r.ganancia_cp; byMes[idx].vncp += r.vn_cp; byMes[idx].yrs.add(r.anio);
  });
  Plotly.newPlot("chart-season", [
    { x: MONTHS_ES, y: byMes.map(b => b.yrs.size ? b.gan / b.yrs.size / 1e3 : 0), type: "bar", name: "Ganancia Prom. (k CLP)", marker: { color: "#2563eb" } },
    { x: MONTHS_ES, y: byMes.map(b => b.vncp > 0 ? b.gcp / b.vncp * 100 : null), type: "scatter", mode: "lines+markers", yaxis: "y2", name: "Margen Neto %", line: { color: "#f43f5e", width: 2.5 } }
  ], darkLayout({
    title: { text: "Estacionalidad 12 Meses (Normalizada por Años Observados)", y: 0.97 },
    margin: { t: 78, r: 58, b: 44, l: 64 },
    xaxis: { type: "category" },
    yaxis: { title: "Miles CLP / mes", gridcolor: "#334155" },
    yaxis2: { title: "Margen %", overlaying: "y", side: "right", range: [12, 42] },
    legend: { orientation: "h", y: 1.06, x: 0 }
  }), { responsive: true });
}

function renderStaticBI() {
  // Waterfall
  const wf = DATA.waterfall;
  Plotly.newPlot("chart-waterfall", [{
    type: "waterfall",
    x: wf.map(w => w.label),
    measure: wf.map(w => w.tipo === "Base" ? "absolute" : (w.tipo === "Final" ? "total" : "relative")),
    y: wf.map(w => w.valor / 1e6),
    text: wf.map(w => (w.tipo === "Delta" && w.valor >= 0 ? "+" : "") + (w.valor / 1e6).toFixed(2) + "M"),
    textposition: "outside",
    increasing: { marker: { color: "#10b981" } },
    decreasing: { marker: { color: "#ef4444" } },
    totals: { marker: { color: "#2563eb" } },
  }], darkLayout({
    title: { text: "Profit Waterfall Bridge H1 2024 → H1 2025 (MM CLP)", y: 0.97 },
    margin: { t: 60, r: 20, b: 85, l: 55 },
    xaxis: { type: "category" },
    yaxis: { range: [0, 17.5] }
  }), { responsive: true });

  // ABC-XYZ Heatmap
  const abcs = ["A", "B", "C"], xyzs = ["X", "Y", "Z"];
  const zA = abcs.map(a => xyzs.map(z => {
    const it = DATA.abc_xyz.find(d => d.abc === a && d.xyz === z);
    return it ? +(it.ganancia_clp / 1e6).toFixed(2) : 0;
  }));
  const tA = abcs.map(a => xyzs.map(z => {
    const it = DATA.abc_xyz.find(d => d.abc === a && d.xyz === z);
    return it ? `${it.segmento}: ${it.skus} SKUs<br>${(it.ganancia_clp/1e6).toFixed(2)}M (${it.pct_gan}%)` : "";
  }));
  Plotly.newPlot("chart-abcxyz", [{
    z: zA, x: ["X (Estable)", "Y (Estacional)", "Z (Errático)"], y: ["A (Top 80%)", "B (80-95%)", "C (Cola/Neg)"],
    type: "heatmap",
    colorscale: [[0, "#1e293b"], [0.3, "#0369a1"], [0.7, "#059669"], [1, "#10b981"]],
    text: tA, texttemplate: "%{text}"
  }], darkLayout({
    title: { text: "Matriz ABC–XYZ (Ganancia MM CLP y # SKUs)", y: 0.97 },
    margin: { t: 60, r: 20, b: 50, l: 105 },
    xaxis: { type: "category" },
    yaxis: { type: "category" }
  }), { responsive: true });

  // Populate SKU table category filter
  const skuCatSel = document.getElementById("sku-cat");
  const skuCats = [...new Set(DATA.top_skus.map(s => s.categoria_inferida))].sort();
  skuCats.forEach(c => { const o = document.createElement("option"); o.value = c; o.textContent = c; skuCatSel.appendChild(o); });

  renderSkuTable();
}

function renderSkuTable() {
  const ql = document.getElementById("sku-search").value.trim().toLowerCase();
  const catF = document.getElementById("sku-cat").value;
  const minMg = parseFloat(document.getElementById("sku-margin").value) || 0;
  const maxInc = parseFloat(document.getElementById("sku-inc").value);
  const sortBy = document.getElementById("sku-sort").value;

  const tbody = document.getElementById("sku-tbody");
  let list = DATA.top_skus.filter(s =>
    (!ql || s.producto_normalizado.toLowerCase().includes(ql) || s.categoria_inferida.toLowerCase().includes(ql)) &&
    (catF === "ALL" || s.categoria_inferida === catF) &&
    (s.margen_pct >= minMg) &&
    (s.inc_pct <= maxInc)
  );

  if (sortBy === "margen_desc") list.sort((a, b) => b.margen_pct - a.margen_pct);
  else if (sortBy === "ord_desc") list.sort((a, b) => b.ord_val - a.ord_val);
  else if (sortBy === "inc_asc") list.sort((a, b) => a.inc_pct - b.inc_pct);
  else list.sort((a, b) => b.ganancia - a.ganancia);

  const totGan = list.reduce((acc, s) => acc + s.ganancia, 0);
  document.getElementById("sku-count").textContent = `Mostrando ${list.length} de ${DATA.top_skus.length} SKUs · Ganancia filtrada: ${fmtCLP(totGan)}`;

  tbody.innerHTML = list.map(s => `
    <tr class="hover:bg-slate-800/60">
      <td class="px-3 py-2 font-medium text-white">${s.producto_normalizado}</td>
      <td class="px-3 py-2 text-slate-300">${s.categoria_inferida}</td>
      <td class="px-3 py-2"><span class="px-2 py-0.5 rounded bg-slate-700 text-xs font-bold text-sky-300">${s.segmento_abc_xyz}</span></td>
      <td class="px-3 py-2 text-right">${s.ord_val}</td>
      <td class="px-3 py-2 text-right font-semibold text-emerald-400">${fmtCLP(s.ganancia)}</td>
      <td class="px-3 py-2 text-right ${s.margen_pct>=35?'text-sky-300 font-semibold':''}">${s.margen_pct.toFixed(1)}%</td>
      <td class="px-3 py-2 text-right ${s.inc_pct>=15?'text-rose-400 font-bold':''}">${s.inc_pct.toFixed(1)}%</td>
      <td class="px-3 py-2 text-xs">${s.candidato_dropi_shopify}</td>
    </tr>
  `).join("");
}

function renderWhatIf() {
  const fp = +document.getElementById("s-pr").value / 100;
  const fi = +document.getElementById("s-in").value / 100;
  const fm = +document.getElementById("s-mx").value / 100;
  const dm = +document.getElementById("s-dm").value / 100;
  document.getElementById("v-pr").textContent = Math.round(fp * 100);
  document.getElementById("v-in").textContent = Math.round(fi * 100);
  document.getElementById("v-mx").textContent = Math.round(fm * 100);
  document.getElementById("v-dm").textContent = Math.round(dm * 100);

  const b = DATA.what_if_base;
  const p1 = b.perd_pricing * fp;
  const p2 = b.perd_inc * fi;
  const p3 = b.vn_low_margin * fm * dm;
  const proy = b.gan_base + p1 + p2 + p3;
  const crec = (proy - b.gan_base) / b.gan_base * 100;
  const mgP = proy / b.vn_anual * 100;

  document.getElementById("wi-base").textContent = fmtCLP(b.gan_base);
  document.getElementById("wi-proy").textContent = fmtCLP(proy);
  document.getElementById("wi-delta").textContent = `+${fmtCLP(p1+p2+p3)} (+${crec.toFixed(1)}% | M: ${mgP.toFixed(1)}%)`;

  Plotly.newPlot("chart-whatif", [
    { x: ["Base Actual", "Escenario Simulado"], y: [b.gan_base/1e6, b.gan_base/1e6], type: "bar", name: "Base Actual", marker: { color: "#475569" } },
    { x: ["Base Actual", "Escenario Simulado"], y: [0, p1/1e6], type: "bar", name: "+ Gobierno Precios", marker: { color: "#f59e0b" } },
    { x: ["Base Actual", "Escenario Simulado"], y: [0, p2/1e6], type: "bar", name: "+ Filtro Devoluciones", marker: { color: "#10b981" } },
    { x: ["Base Actual", "Escenario Simulado"], y: [0, p3/1e6], type: "bar", name: "+ Mix Nichos Ganadores", marker: { color: "#2563eb" } }
  ], darkLayout({
    barmode: "stack",
    title: { text: "Impacto Anual Simulado por Palanca (MM CLP)", y: 0.97 },
    margin: { t: 78, r: 24, b: 48, l: 55 },
    xaxis: { type: "category" },
    legend: { orientation: "h", y: 1.07, x: 0 }
  }), { responsive: true });
}

function switchTab(id) {
  ["exec", "aff", "bi", "whatif"].forEach(t => {
    document.getElementById("tab-" + t).classList.toggle("hidden", t !== id);
    document.getElementById("btn-" + t).classList.toggle("active", t === id);
  });
  setTimeout(() => {
    document.querySelectorAll("#tab-" + id + " .js-plotly-plot").forEach(el => Plotly.Plots.resize(el));
  }, 30);
}

["f-year", "f-channel", "f-cat"].forEach(id => document.getElementById(id).addEventListener("change", renderAll));
document.getElementById("sku-search").addEventListener("input", renderSkuTable);
["sku-cat", "sku-margin", "sku-inc", "sku-sort"].forEach(id => document.getElementById(id).addEventListener("change", renderSkuTable));
["s-pr", "s-in", "s-mx", "s-dm"].forEach(id => document.getElementById(id).addEventListener("input", renderWhatIf));

renderAll();
renderStaticBI();
renderWhatIf();
</script>
</body>
</html>
"""


def main():
    payload = DATA_JSON.read_text(encoding="utf-8")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"HTML Dashboard generated: {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
