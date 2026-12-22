# 📊 Chile E-commerce Multichannel BI & Machine Learning (2023–2025)

**End-to-End Data Cleaning, Star Schema (SQL/DAX), Interactive Dashboard, Prescriptive What-If Simulator & 4 Machine Learning Modules (K-Means, Return Risk, Spanish NLP, Walk-Forward Forecasting)**

[![Live Interactive Dashboard](https://img.shields.io/badge/📊_Dashboard_en_Vivo-GitHub_Pages-10B981?style=for-the-badge)](https://diegohidalgo007.github.io/chile-ecommerce-bi-demo/dashboard/)
[![CI Tests](https://github.com/DiegoHidalgo007/chile-ecommerce-bi-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/DiegoHidalgo007/chile-ecommerce-bi-demo/actions/workflows/ci.yml)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Diego_Hidalgo_Andreu-0A66C2?style=for-the-badge)](https://www.linkedin.com/in/diego-hidalgo-data/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge)](https://www.python.org/)
[![SQL DuckDB](https://img.shields.io/badge/SQL-DuckDB_%2F_DAX-F59E0B?style=for-the-badge)](sql/analytics_queries.sql)

> **Privacidad y confidencialidad comercial:** Esta es la versión pública de demostración del proyecto. El dataset en `data/processed/` está **100% anonimizado** (sin información personal, clientes, proveedores, IDs reales de orden ni nombres comerciales de productos — cada SKU fue reemplazado por `SKU-0001` a `SKU-2231`) y los montos en CLP fueron escalados mediante un factor confidencial constante. **Todas las tasas, márgenes porcentuales, pruebas estadísticas ($\chi^2$, V de Cramér), índices de afinidad (Lift), segmentación ABC–XYZ y tendencias estacionales se mantienen intactos.**

---

## 🎯 Problema de Negocio

Una operación chilena de e-commerce multicanal (**Falabella, Mercado Libre, Walmart y Cencosud**) gestionaba su historial comercial (2023–2025) en un libro Excel operativo con **21 hojas mezcladas** que impedía responder preguntas críticas de rentabilidad:

- **8.142 montos guardados como texto** con separador de miles chileno (`$59.980`), rompiendo las tablas dinámicas (mostrando ventas en `$0` y utilidades negativas irreales).
- **1.335 filas de subtotales diarios y errores** (`#REF!`, `#VALUE!`, `#DIV/0!`) intercalados dentro de la tabla transaccional.
- **Devoluciones y cancelaciones ocultas** dispersas en 5 columnas distintas y **9 valores atípicos** (IDs de orden pegados en la columna de venta).
- **90% del catálogo sin categorizar** y múltiples variantes de nombres de producto y canal.

**Objetivo:** Transformar esa base rota en un **Modelo Estrella reproducible**, diagnosticar por qué crecían las ventas pero caían los márgenes en 2025, cruzar el comportamiento interno con el mercado chileno (**CCS / Kantar / Mercado Libre Chile**) y construir un **plan prescriptivo anual**.

---

## 🏗️ Arquitectura del Proyecto

```text
chile-ecommerce-bi-analytics/
├── data/processed/            # Star Schema anonimizado (0 claves huérfanas)
│   ├── fact_ventas_anon.csv       (9.577 órdenes · 17 columnas)
│   ├── dim_producto_anon.csv      (2.231 SKUs normalizados + ABC-XYZ)
│   ├── dim_canal.csv              (6 canales + rol estratégico)
│   └── dim_calendario.csv         (761 días + hitos comerciales Chile)
├── sql/
│   ├── analytics_queries.sql      # 5 consultas SQL ejecutables con DuckDB/PostgreSQL
│   └── powerbi_dax_measures.dax   # 10 medidas DAX listas para Power BI
├── src/
│   ├── build_public_analytics.py  # Regenera los 6 gráficos + JSON del dashboard
│   ├── build_html_dashboard.py    # Compila dashboard interactivo standalone (GitHub Pages)
│   ├── run_sql_validation.py      # Valida las 5 queries SQL en DuckDB
│   ├── ml_kmeans_clustering.py       # Segmentación no supervisada de SKUs con K-Means + PCA
│   ├── ml_return_risk_classifier.py  # Clasificación supervisada de riesgo de devolución (LR vs RF)
│   ├── ml_nlp_category_classifier.py # NLP multiclase (Word+Char TF-IDF + LinearSVC) y rescate de 'Otros'
│   ├── ml_demand_forecasting.py      # Series de tiempo: backtest Walk-Forward + pronóstico H2 2025 (P10-P90)
│   └── text_normalizer.py            # Normalización ortográfica preventiva auditada + experimento Antes vs. Después
├── notebooks/
│   ├── 01_kmeans_product_clustering.ipynb    # Notebook didáctico: K-Means + PCA
│   ├── 02_return_risk_classification.ipynb   # Notebook didáctico: Logistic Reg. vs Random Forest
│   ├── 03_nlp_product_categorization.ipynb   # Notebook didáctico: NLP TF-IDF + LinearSVC Calibrado
│   └── 04_demand_forecasting_timeseries.ipynb # Notebook didáctico: Series de Tiempo + Walk-Forward Backtest
├── tests/
│   └── test_portfolio_integrity.py           # Suite automatizada pytest (Star Schema, Privacidad, SQL, ML)
├── .github/workflows/
│   └── ci.yml                                # GitHub Actions CI automático en cada push
├── dashboard/
│   ├── index.html                 # Dashboard interactivo standalone (Plotly.js + Tailwind)
│   └── app.py                     # Dashboard interactivo en Streamlit + Plotly
└── assets/charts/                 # Visualizaciones ejecutivas (150 DPI)
```

---

## 🔍 Hallazgos Clave

### 1. Afinidad Estadística Categoría × Canal ($\chi^2 = 2.086{,}72$, V de Cramér $= 0{,}291$)
Las categorías **no se comportan igual entre plataformas**; replicar un catálogo plano en todos los marketplaces destruye margen:
- **Falabella** lidera en volumen y rentabilidad core de **Belleza y Cuidado Personal** (`42,5%` margen ponderado histórico, `39,4%` en H1 2025) y **Navidad** (`Lift 1,74x`, `33,1%`), pero registra **15,4% de órdenes a pérdida bajo `$8.000`** y `9,6%` de incidencias.
- **Walmart** (canal emergente en 2025) mostró la mayor afinidad en **Belleza (`Lift 2,05x`, `44,0%` margen)** y **Hogar (`Lift 2,36x`, `29,5%` margen en H1 2025)**, superando en margen actual a Falabella en ambas categorías.
- **Mercado Libre** destaca en nichos estables de baja dispersión (**Jardín `Lift 1,78x`**, **Ferretería `1,97x`**, **Hogar `30,6%`** en 2025).

![Afinidad y Rentabilidad Categoría x Canal](assets/charts/01_affinity_margin_heatmap.png)

### 2. El Giro Temporal (`2024 → H1 2025`): Nichos en Expansión vs. Ciclos Agotados
Comparar años acumulados ocultaba que **2023 tuvo 7 meses, 2024 tuvo 12 y 2025 tuvo 6 (H1)**, y que algunos nichos "estrella" históricos ya estaban agotados:
- **Tecnología × Mercado Libre** pasó de `331` órdenes en 2024 a solo **`6` órdenes en H1 2025** (`96,4%` de concentración en 3 SKUs cuyo ciclo se agotó).
- En cambio, **Jardín × ML (`+275%` YoY en ganancia H1)**, **Belleza × Falabella (`+24,5%` YoY)** y los lanzamientos en **Walmart (Belleza `44,0%`, Cocina `34,2%`, Hogar `29,5%`)** impulsaron el crecimiento rentable.

![Trayectoria 2024 a H1 2025](assets/charts/02_trajectory_2024_vs_2025.png)

### 3. Profit Waterfall Bridge (`H1 2024 → H1 2025`): ¿Por qué el volumen no se convirtió en ganancia?
Aunque las órdenes válidas con precio crecieron **+80,4%** (`1.696 → 3.060`), la ganancia neta semestral solo creció **+14,2%**:
- El **Efecto Volumen** aportó **+6,34M CLP** (escala anonimizada), pero fue absorbido por:
  - **Compresión de Margen Puro intra-canal (`-2,11M`)**
  - **Efecto Ticket Neto a la baja (`-1,33M`, `-9,3%`)** — directamente alineado al fenómeno macro reportado por la **Cámara de Comercio de Santiago (CCS 2024–2025)** de mayor número de transacciones con menor ticket unitario.
  - **Aumento de pérdidas por incidencias/devoluciones (`-0,53M`, `+122%`)** y **Mix de canales (`-0,35M`)**.

![Profit Waterfall Bridge H1 2024 a H1 2025](assets/charts/04_profit_waterfall_bridge.png)

### 4. Calendario Estacional Ordenado por Margen % + Benchmark Chile
Normalizando cada mes por sus años observados (evitando el sesgo de Junio = 3 años), los meses de **mayor margen del año** coinciden con **CyberMonday (Octubre: `33,3%`)** y **Black Friday (Noviembre: `33,2%`, mes pico de ganancia)**, mientras **Julio–Septiembre** operan como meses valle ideales para negociación de inventario Q4.

![Calendario Estacional Ordenado por Margen](assets/charts/03_seasonality_margin_calendar.png)

### 5. Matriz ABC–XYZ y Simulador Prescriptivo (*What-If*)
- **Concentración Pareto + Estabilidad:** Solo **156 SKUs (`AX` + `AY`, 7,0% del catálogo)** generan el **50,9% de toda la ganancia**, mientras **1.033 SKUs (`CY` + `CZ`, 46,3%)** aportan apenas `0,9%` con tasas de incidencia del `16%–21%`.
- **Impacto Prescriptivo (*What-If* sobre Run-Rate Anual):** Aplicando 3 palancas auditables *(1. Gobierno de precios sin ventas bajo costo, 2. Filtro anti-devoluciones en bultos frágiles/voluminosos, 3. Reasignación del 25% de volumen bajo margen hacia nichos ganadores Walmart/Shopify)*, la utilidad anual proyectada crece **+15,2%** en el escenario **Base Recomendado** (subiendo el margen neto global de `21,7%` a **`25,0%`**).

| Matriz ABC–XYZ | Simulador Prescriptivo *What-If* |
|---|---|
| ![Matriz ABC-XYZ](assets/charts/05_abc_xyz_inventory_matrix.png) | ![Simulador What-If](assets/charts/06_what_if_scenarios.png) |

### 6. Machine Learning No Supervisado: Segmentación de Catálogo con `K-Means`
Entrenado sobre los **351 SKUs con masa crítica (`>= 5` órdenes totales)** usando 5 variables estandarizadas (`log1p(órdenes)`, `log1p(ticket)`, `margen %`, `tasa de incidencia %` y `meses activos`), el algoritmo descubrió **4 arquetipos accionables** sin reglas manuales:
- **C3 — Estrellas de Alta Rotación (`58` SKUs):** mediana `33` ventas, `10,6` meses activos, baja incidencia (`4,8%`) → *Stock permanente y escalar en Ads/Shopify*.
- **C1 — Nichos de Alto Margen (`142` SKUs):** **mayor margen (`34,5%`)** y **mínima incidencia (`1,2%`)**, ticket accesible (`$9.735`) → *Replicar en Walmart y armar bundles 2x/3x*.
- **C2 — Ticket Alto / Margen Ajustado (`93` SKUs):** ticket mediano `$26.074` pero margen `17,2%` → *Renegociar costo o subir precio; evitar pauta cara*.
- **C0 — Alto Riesgo / Incidencias (`58` SKUs):** **24,8% de tasa de devolución/cancelación** → *Auditar embalaje, bloquear en COD o podar*.

![Segmentación K-Means de Catálogo](assets/charts/08_ml_kmeans_clusters_profile.png)

> Ver tutorial paso a paso en [notebooks/01_kmeans_product_clustering.ipynb](notebooks/01_kmeans_product_clustering.ipynb) y script reproducible en [src/ml_kmeans_clustering.py](src/ml_kmeans_clustering.py).

### 7. Machine Learning Supervisado: Predicción de Riesgo de Devolución (`Evergreen` vs. `Estacional`)
Para evitar **mezcla de regímenes (*Regime Mixing*)**, primero un enrutador separa los productos **Estacionales puros** (`n = 640`, tasa de devolución `6,9%`: Navidad, Escolar, Piscina/Verano — gestionados con regla de ventana comercial) del catálogo permanente **Evergreen** (`n = 4.589`, tasa `11,5%`), entrenando sobre este último con **cero *data leakage*** (precio de catálogo calculado solo en `train`, estacionalidad cíclica, banderas físicas y `TF-IDF` dentro de `ColumnTransformer` + `Pipeline`, con `class_weight="balanced"`):
- **Random Forest (Evergreen Puro)** superó a **Logistic Regression**: `Test ROC-AUC = 0,612` (`F1 = 0,235`) vs `0,562`; `PR-AUC = 0,171` (`+48%` sobre el baseline Evergreen `0,115`).
- **Semáforo operativo en Test:** **Rojo (Alto Riesgo)** registró **`16,9%`** de devoluciones reales frente a **`7,9%`** en **Verde (Bajo Riesgo)** (**2,1× mayor riesgo**).
- **Auditoría temporal honesta (`2023–24 → 2025`):** el AUC temporal cae a `0,531` por *concept drift* (cambio de catálogo) y ausencia de variables logísticas (peso kg, dimensiones cm, comuna y courier) — documentado explícitamente como hoja de ruta de datos para llevar el modelo a `0,80+ AUC`.

| Evaluación ROC / PR / Semáforo | Drivers de Riesgo (LR & RF) |
|---|---|
| ![Evaluación Riesgo Devolución](assets/charts/09_ml_return_risk_roc_pr_cm.png) | ![Drivers de Riesgo](assets/charts/10_ml_return_risk_drivers.png) |

> Ver tutorial paso a paso en [notebooks/02_return_risk_classification.ipynb](notebooks/02_return_risk_classification.ipynb) y script reproducible en [src/ml_return_risk_classifier.py](src/ml_return_risk_classifier.py).

### 8. Machine Learning (NLP): Categorización Automática de Productos (`Word + Char TF-IDF`)
Entrenado sobre el catálogo limpio y deduplicado a nivel **SKU único** (`1.899` productos en `13` categorías; evitando *duplicate-SKU leakage* al no repetir títulos entre `train` y `test`), combinando `TF-IDF` de palabras (`1–2 gramas`) + n-gramas de caracteres (`char_wb 3–5`) mediante `FeatureUnion` para tolerar errores de tipeo en español:
- **`LinearSVC` Calibrado** superó a `Logistic Regression` y `Multinomial Naive Bayes`: **`Test Accuracy = 91,8%`** · **`Macro-F1 = 0,900`** (`CV = 0,899 ± 0,017`) · **`Weighted-F1 = 0,918`** sobre `380` SKUs nunca vistos.
- **Rescate *Human-in-the-Loop* de `'Otros'` (`n = 332` SKUs restantes tras limpieza ortográfica):** con umbral de confianza `>= 45%`, el modelo rescató automáticamente **124 SKUs adicionales (`37,3%`, equivalentes al `34,0%` de la venta en `'Otros'`)** con confianza de hasta `85,6%`, y derivó los `208` ambiguos a revisión humana. *(Nota: en este repositorio público los títulos se encuentran enmascarados como `SKU-0001..SKU-2231` para proteger el catálogo comercial; el código NLP completo en `src/ml_nlp_category_classifier.py` incluye el pipeline reproducible y pruebas de inferencia).*

| Matriz de Confusión y F1 por Categoría | Rescate Automático de `'Otros'` |
|---|---|
| ![Matriz de Confusión NLP](assets/charts/11_ml_nlp_confusion_and_f1.png) | ![Rescate de Otros](assets/charts/12_ml_nlp_otros_recovery.png) |

> Ver tutorial paso a paso en [notebooks/03_nlp_product_categorization.ipynb](notebooks/03_nlp_product_categorization.ipynb) y script reproducible en [src/ml_nlp_category_classifier.py](src/ml_nlp_category_classifier.py).

#### Experimento *Antes vs. Después*: Normalización Ortográfica Preventiva (Capa 1 + Capa 2)
Para demostrar empíricamente el valor de limpiar errores reales de tipeo **antes** del modelado sin inyectar falsos positivos por *fuzzy matching* ciego (se rechazaron explícitamente `18` falsos positivos peligrosos como `toallas → ollas`, `vinagre → vintage`, `bocina → cocina` y `electronico → electrico`), se implementó [src/text_normalizer.py](src/text_normalizer.py) con `80` errores y truncamientos auditados manualmente:
- **Higiene inmediata del catálogo (Capa 1):** corrigió **`93` SKUs** (`97` palabras, **`226` órdenes**), unificó **`31` SKUs duplicados** por errores de escritura (`2.258 → 2.227` títulos únicos) y rescató **`18` SKUs de `'Otros'` (`42` órdenes)** solo con reglas antes de correr ML (corrigiendo errores reales como `pisicna→piscina`, `depildora→depiladora`, `masajedor→masajeador`, `microfno→microfono` y `bicileta→bicicleta`). Auditoría anonimizada en [data/processed/auditoria_correcciones_ortograficas.csv](data/processed/auditoria_correcciones_ortograficas.csv).
- **Impacto en NLP (Capa 1 + Capa 2):** `Word+Char TF-IDF + LinearSVC` subió a **`91,1%` Test Accuracy** (`+0,5 pp`) y **`0,900` Macro-F1** (`+0,6 pp`), logrando **`6/6` (100%)** en la prueba de estrés con typos nuevos (vs. `4/6` en `Word-only` sin limpiar).
- **Control honesto en Riesgo Evergreen (`RF`):** el normalizador corrigió `2` órdenes estacionales mal enrutadas (`Picina/Pisicna`) y activó `+5` banderas físicas, manteniendo un `CV ROC-AUC` prácticamente empatado (`0,601 → 0,599`), confirmando que el límite predictivo de devoluciones depende de variables logísticas faltantes (peso, dimensiones y courier) y no de ortografía.

![Impacto de Normalización Ortográfica Antes vs Después](assets/charts/13_ml_text_normalization_impact.png)

### 9. Machine Learning (Series de Tiempo): Pronóstico de Demanda Mensual con *Walk-Forward Backtest*
Para proyectar el inventario del segundo semestre (`H2 2025: Jun–Nov`) sin *data leakage* del futuro, primero una **auditoría de borde temporal** detectó y excluyó `2025-06` por ser un mes incompleto (`16` días activos hasta el 24 de junio), entrenando sobre exactamente **24 meses completos (`2023-06` → `2025-05`)** en un panel balanceado de las **7 categorías Core** (dejando `Navidad y Estacional` aparte como pico puro Q4):
- **Backtesting *Walk-Forward* estricto (`2024-12` → `2025-05`, `n = 42` pronósticos fuera de muestra):** **`EWM Estacional Amortiguado`** (nivel exponencial reciente × factor estacional bayesiano) superó a `Ridge Panel` (`28,0%`), `MA-3` (`33,2%`), `Random Forest Panel` (`35,1%`, limitado para extrapolar crecimiento `+80%` en series cortas) y `Seasonal Naive` (`49,2%`), logrando **`20,7%` WAPE agregado de tienda** (`-57,9%` reducción de error vs. baseline estacional) y **`40,7%` WAPE por categoría** (`-36,1%` error).
- **Plan de Demanda H2 2025 (`P10` Conservador / `P50` Base / `P90` Stock Seguridad):** proyecta **`~1.699` órdenes base** en las 7 categorías Core (`$5,89M` CLP ganancia proyectada en escala anonimizada), anticipando la caída controlada de meses valle (`Sep: 256` órd) y el rebote de **CyberMonday (`Oct: 284`)** y **Black Friday (`Nov: 317`)**, con **Belleza (`$1,11M`)**, **Hogar (`$1,03M`)** y **Automóvil (`$1,03M`)** liderando la utilidad esperada. Detalle mes a mes en [data/processed/pronostico_demanda_h2_2025.csv](data/processed/pronostico_demanda_h2_2025.csv).

| Benchmark Walk-Forward y Serie Total H2 2025 | Pronóstico H2 2025 por Categoría Core (P10–P90) |
|---|---|
| ![Backtest y Pronostico H2 2025](assets/charts/14_ml_forecast_backtest_validation.png) | ![Pronostico por Categoria H2 2025](assets/charts/15_ml_forecast_categories_h2_2025.png) |

> Ver tutorial paso a paso en [notebooks/04_demand_forecasting_timeseries.ipynb](notebooks/04_demand_forecasting_timeseries.ipynb) y script reproducible en [src/ml_demand_forecasting.py](src/ml_demand_forecasting.py).

---

## 💻 Dashboards Interactivos

El repositorio incluye **dos versiones** del dashboard interactivo (ambas con filtros por Año/Canal/Categoría, Heatmap de Afinidad, Profit Bridge, Tabla buscable de Top SKUs y **Simulador What-If con sliders en vivo**):

1. **Standalone HTML (GitHub Pages / Offline):** abre directamente `dashboard/index.html` en cualquier navegador — sin instalar Python ni servidor.
2. **Streamlit + Plotly (Cloud Deploy):**
   ```bash
   pip install -r requirements.txt
   streamlit run dashboard/app.py
   ```

---

## 🚀 Cómo Reproducir el Proyecto

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Validar las 5 consultas SQL sobre el Modelo Estrella con DuckDB
python src/run_sql_validation.py

# 3. Regenerar los 6 graficos y el JSON del dashboard desde data/processed/
python src/build_public_analytics.py

# 4. Recompilar el dashboard HTML standalone
python src/build_html_dashboard.py

# 5. Entrenar modelo de Clustering K-Means y generar perfiles de arquetipos
python src/ml_kmeans_clustering.py

# 6. Entrenar modelo supervisado de Riesgo de Devolución (LR vs Random Forest)
python src/ml_return_risk_classifier.py

# 7. Entrenar clasificador NLP de categorías y rescatar SKUs en 'Otros'
python src/ml_nlp_category_classifier.py

# 8. Ejecutar normalización ortográfica preventiva y experimento Antes vs. Después
python src/text_normalizer.py

# 9. Ejecutar modelo de Series de Tiempo (Walk-Forward Backtest + Pronóstico H2 2025)
python src/ml_demand_forecasting.py
```

---

## 🛠️ Stack Técnico
`Python (Pandas, NumPy, Scikit-Learn, Matplotlib, Plotly)` · `SQL (DuckDB / PostgreSQL)` · `Power BI (Star Schema & DAX)` · `Streamlit` · `HTML5 / Tailwind CSS / Plotly.js` · `Machine Learning, NLP & Time Series (K-Means, PCA, Logistic Regression, Random Forest, LinearSVC, Ridge, EWM Estacional, Walk-Forward Backtesting, Word+Char TF-IDF) & Estadística Aplicada (χ², V de Cramér, IQR, Profit Bridge, ABC–XYZ)`

---

## 👤 Autor
**Diego Hidalgo Andreu** — Contador Auditor Senior · Control de Gestión, Business Intelligence & Analítica Financiera  
- LinkedIn: [linkedin.com/in/diego-hidalgo-data](https://www.linkedin.com/in/diego-hidalgo-data/)  
- Dashboard interactivo en vivo: [diegohidalgo007.github.io/chile-ecommerce-bi-demo/dashboard/](https://diegohidalgo007.github.io/chile-ecommerce-bi-demo/dashboard/)
