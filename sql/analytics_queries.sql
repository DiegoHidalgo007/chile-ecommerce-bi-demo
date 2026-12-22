-- =============================================================================
-- Consultas SQL Analiticas (DuckDB / PostgreSQL) sobre Modelo Estrella Anonimizado
-- Tablas vistas: fact_ventas, dim_calendario, dim_canal, dim_producto
-- =============================================================================

-- Q1: KPIs Anuales, Margen Neto Ponderado y Tasa de Incidencia
SELECT
    c.anio,
    COUNT(*) AS ordenes_totales,
    SUM(f.es_valida) AS ordenes_validas,
    ROUND(100.0 * SUM(f.es_incidencia) / COUNT(*), 2) AS tasa_incidencia_pct,
    SUM(f.venta_bruta_clp) AS venta_bruta_clp,
    SUM(f.ganancia_neta_clp) AS ganancia_neta_total_clp,
    ROUND(
        100.0 * SUM(CASE WHEN f.es_valida = 1 AND f.venta_neta_clp > 0 THEN f.ganancia_neta_clp ELSE 0 END)
        / NULLIF(SUM(CASE WHEN f.es_valida = 1 AND f.venta_neta_clp > 0 THEN f.venta_neta_clp ELSE 0 END), 0),
        2
    ) AS margen_neto_ponderado_pct
FROM fact_ventas f
JOIN dim_calendario c ON f.fecha_key = c.fecha_key
GROUP BY c.anio
ORDER BY c.anio;

-- Q2: Matriz de Afinidad (Lift) y Rentabilidad Categoria x Canal (4 canales principales)
WITH base AS (
    SELECT
        p.categoria_inferida,
        ch.canal,
        SUM(f.es_valida) AS ord_val,
        SUM(f.ganancia_neta_clp) AS gan_total_clp,
        SUM(CASE WHEN f.es_valida = 1 AND f.venta_neta_clp > 0 THEN f.ganancia_neta_clp ELSE 0 END) AS gan_cp,
        SUM(CASE WHEN f.es_valida = 1 AND f.venta_neta_clp > 0 THEN f.venta_neta_clp ELSE 0 END) AS vn_cp
    FROM fact_ventas f
    JOIN dim_producto p ON f.sk_producto = p.sk_producto
    JOIN dim_canal ch ON f.sk_canal = ch.sk_canal
    WHERE ch.canal IN ('Falabella', 'Mercado Libre', 'Cencosud', 'Walmart')
    GROUP BY p.categoria_inferida, ch.canal
),
totales AS (
    SELECT
        *,
        SUM(ord_val) OVER (PARTITION BY canal) AS tot_canal,
        SUM(ord_val) OVER (PARTITION BY categoria_inferida) AS tot_cat,
        SUM(ord_val) OVER () AS tot_global
    FROM base
)
SELECT
    categoria_inferida,
    canal,
    ord_val,
    ROUND((CAST(ord_val AS DOUBLE) / NULLIF(tot_canal, 0)) / NULLIF(CAST(tot_cat AS DOUBLE) / tot_global, 0), 2) AS lift_afinidad,
    ROUND(100.0 * gan_cp / NULLIF(vn_cp, 0), 1) AS margen_neto_pct,
    gan_total_clp
FROM totales
WHERE ord_val >= 15
ORDER BY gan_total_clp DESC
LIMIT 15;

-- Q3: Comparativa Semestral H1 2024 vs H1 2025 por Canal
SELECT
    ch.canal,
    SUM(CASE WHEN c.anio = 2024 AND c.mes <= 6 THEN f.es_valida ELSE 0 END) AS ord_h1_2024,
    SUM(CASE WHEN c.anio = 2025 AND c.mes <= 6 THEN f.es_valida ELSE 0 END) AS ord_h1_2025,
    SUM(CASE WHEN c.anio = 2024 AND c.mes <= 6 THEN f.ganancia_neta_clp ELSE 0 END) AS gan_h1_2024_clp,
    SUM(CASE WHEN c.anio = 2025 AND c.mes <= 6 THEN f.ganancia_neta_clp ELSE 0 END) AS gan_h1_2025_clp,
    SUM(CASE WHEN c.anio = 2025 AND c.mes <= 6 THEN f.ganancia_neta_clp ELSE 0 END)
      - SUM(CASE WHEN c.anio = 2024 AND c.mes <= 6 THEN f.ganancia_neta_clp ELSE 0 END) AS delta_ganancia_clp
FROM fact_ventas f
JOIN dim_calendario c ON f.fecha_key = c.fecha_key
JOIN dim_canal ch ON f.sk_canal = ch.sk_canal
WHERE ch.canal IN ('Falabella', 'Mercado Libre', 'Cencosud', 'Walmart')
GROUP BY ch.canal
ORDER BY delta_ganancia_clp DESC;

-- Q4: Resumen de Matriz ABC-XYZ y Politica de Inventario
SELECT
    p.segmento_abc_xyz,
    COUNT(DISTINCT p.sk_producto) AS num_skus,
    SUM(f.es_valida) AS ordenes_validas,
    SUM(f.ganancia_neta_clp) AS ganancia_neta_clp,
    ROUND(100.0 * SUM(f.es_incidencia) / NULLIF(COUNT(*), 0), 1) AS tasa_incidencia_pct
FROM fact_ventas f
JOIN dim_producto p ON f.sk_producto = p.sk_producto
GROUP BY p.segmento_abc_xyz
ORDER BY p.segmento_abc_xyz;

-- Q5: Calendario Estacional Normalizado (Promedio Mensual por Anos Observados)
WITH base_mes AS (
    SELECT
        c.mes,
        c.nombre_mes,
        c.hito_comercial_chile,
        COUNT(DISTINCT c.anio) AS anios_obs,
        SUM(f.ganancia_neta_clp) AS gan_acum,
        SUM(CASE WHEN f.es_valida = 1 AND f.venta_neta_clp > 0 THEN f.ganancia_neta_clp ELSE 0 END) AS gan_cp,
        SUM(CASE WHEN f.es_valida = 1 AND f.venta_neta_clp > 0 THEN f.venta_neta_clp ELSE 0 END) AS vn_cp
    FROM fact_ventas f
    JOIN dim_calendario c ON f.fecha_key = c.fecha_key
    JOIN dim_canal ch ON f.sk_canal = ch.sk_canal
    WHERE ch.canal IN ('Falabella', 'Mercado Libre', 'Cencosud', 'Walmart')
    GROUP BY c.mes, c.nombre_mes, c.hito_comercial_chile
)
SELECT
    mes,
    nombre_mes,
    hito_comercial_chile,
    ROUND(CAST(gan_acum AS DOUBLE) / anios_obs, 0) AS gan_prom_mensual_clp,
    ROUND(100.0 * gan_cp / NULLIF(vn_cp, 0), 1) AS margen_neto_pct
FROM base_mes
ORDER BY mes;
