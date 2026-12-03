-- Consultas de ejemplo sobre el Data Warehouse (data/warehouse/cpd_dwh.duckdb)
-- Q1: pico de demanda eléctrica horaria por año (hechos + dimensión tiempo)
SELECT t.anio, MAX(f.demanda_electrica_mw) AS pico_demanda_mw, ROUND(AVG(f.demanda_electrica_mw)) AS media_mw
FROM fact_energia_horaria f JOIN dim_tiempo t USING (tiempo_key)
GROUP BY t.anio ORDER BY t.anio;

-- Q2: provincias más frías (menos coste de refrigeración) con su precio de suelo y fibra
SELECT p.provincia, ROUND(AVG(c.temp_media),1) AS temp_media_c, s.precio_eur_m2, tel.lineas_ftth
FROM fact_clima_provincia_mes c
JOIN dim_provincia p USING (provincia_key)
JOIN fact_suelo_provincia_anio s ON s.provincia_key = c.provincia_key AND s.tiempo_key = 20250101
JOIN fact_telecom_provincia_anio tel ON tel.provincia_key = c.provincia_key AND tel.tiempo_key = 20250101
WHERE c.tiempo_key >= 20240101
GROUP BY p.provincia, s.precio_eur_m2, tel.lineas_ftth
ORDER BY temp_media_c LIMIT 8;

-- Q3: municipios de más de 20.000 habitantes en provincias con poca anomalía de sequía
SELECT municipio, provincia, poblacion_total, embalses_pct_llenado, embalses_anomalia_pct
FROM analytic_municipio_features
WHERE poblacion_total > 20000 AND embalses_anomalia_pct IS NOT NULL
ORDER BY embalses_anomalia_pct DESC LIMIT 8;
