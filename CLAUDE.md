# Proyecto 3 — Predicción de viabilidad para instalar un CPD (Data Center)

Proyecto del Máster de FP en IA y Big Data (Stucom). Responde siempre en **español**.
Este archivo resume el enunciado: no hace falta leer el PDF.

## Objetivo
Una plataforma Big Data que, para **cualquier municipio español**, calcule una **puntuación global
de viabilidad** para instalar un CPD de gran capacidad y prevea a corto y medio plazo la
sostenibilidad operativa (energía, agua, costes, ROI). Debe incluir un **simulador**: el usuario
introduce las características del CPD y evalúa distintos escenarios.

## Objetivos específicos (todos obligatorios)
1. Identificar y recopilar fuentes de datos.
2. Procesos ETL para integrar datos heterogéneos.
3. Limpiar, transformar y validar los datos.
4. Diseñar un **Data Lake** y un **Data Warehouse**.
5. Análisis exploratorio (EDA).
6. Correlaciones entre variables territoriales y la viabilidad.
7. Modelos predictivos de Machine Learning.
8. Simulador de escenarios.
9. Dashboards interactivos para tomar decisiones.
10. Predicciones con **series temporales** (por ejemplo, la demanda eléctrica a 10 años).

## Preguntas que debe responder el simulador
- ¿Qué municipios son los más adecuados? (ranking)
- ¿Qué impacto tendrá el CPD sobre los recursos locales?
- ¿Hay suficiente disponibilidad energética?
- ¿Hay riesgo hídrico?
- ¿Cómo evolucionará la demanda eléctrica en los próximos 10 años?
- ¿Cuál será el coste operativo esperado?
- ¿Cuál será el retorno de la inversión (ROI)?
- ¿Qué zonas tienen menos riesgo regulatorio o ambiental?

## Entradas del simulador (características del CPD)
- **Infraestructura:** m² construidos, salas técnicas, racks, servidores, potencia TI (MW),
  almacenamiento (PB), cómputo (TFLOPS), Tier I–IV.
- **Energía:** consumo anual (MWh), potencia máxima, PUE, % de renovable requerida, FV propia, eólica propia.
- **Agua:** litros/día de refrigeración, tipo de refrigeración (aire / evaporativa / adiabática /
  inmersión líquida), WUE.
- **Conectividad:** tráfico medio y pico (Gbps), número de operadores, latencia máxima.
- **Económico:** inversión inicial, costes operativos, vida útil, personal.

## Variables territoriales (por municipio) y fuentes sugeridas
| Bloque | Variables | Fuentes |
|---|---|---|
| Demografía | población, densidad, evolución, envejecimiento, paro, nivel educativo | INE, datos abiertos de las CCAA |
| Energía | producción disponible, consumo municipal, capacidad de red, subestaciones, capacidad de transporte, % renovables | Red Eléctrica (REE/ESIOS), MITECO |
| Agua | disponibilidad, consumo municipal, embalses, estrés hídrico, sequías, calidad | Confederaciones Hidrográficas, MITECO, AEMET |
| Clima | temperatura media y máxima, humedad, días de calor extremo, viento (un clima frío abarata la refrigeración) | AEMET |
| Telecomunicaciones | fibra, troncales, puntos neutros (IXP), distancia a nodos, 5G | CNMC, SETID |
| Transporte | distancia a autopistas, puertos y aeropuertos, accesibilidad | — |
| Suelo | precio del suelo industrial, parcelas, calificación, riesgo de inundación y sísmico | — |
| Socioeconómico | empleo generado, inversión inducida, PIB municipal, atracción empresarial | — |
| Ambiental | aumento del consumo energético e hídrico, huella de carbono, emisiones indirectas, ocupación de suelo | — |

Si una fuente no se puede descargar de forma automática, se pueden usar **datos sintéticos
justificados** (documenta siempre el supuesto y el origen en el informe de origen de datos).

## Entregables
1. **Documento de especificación**: informe de origen de datos (RA1), de cuadro de mandos (RA2),
   de análisis de datos (RA2), de visualización (RA4) y del sistema de gestión y almacenamiento (RA3).
2. **Prototipo funcional**: código fuente con comentarios en las funciones principales, en **git**.
3. **Vídeo** del sistema funcionando con varios casos de prueba.
4. **Manual de instalación y despliegue** y **manual de usuario final**.

La rúbrica (de 1 a 6) premia la documentación completa y profesional, un repositorio bien
organizado con buenas prácticas y un vídeo con variedad de casos de uso.

## Estado actual de la carpeta
- `etl/limpieza_red_electrica.py`: ETL de Red Eléctrica (ESIOS, 2024–2025) → `data/clean/*.parquet`.
  Pasa a UTC, rellena huecos, marca outliers (no los borra), añade variables temporales y
  comparaciones interanuales, y reparte la demanda por provincias con coeficientes.
  Se ejecuta desde la raíz: `python etl/limpieza_red_electrica.py`.
- `data/raw/<tema>/`: datasets brutos descargados de Drive (energia/{demanda_electrica,generacion_eolica,
  generacion_solar,precio_energia}, clima, agua, demografia, suelo, telecomunicaciones).
- `etl/limpieza_datasets.py`: ETL de todos los temas -> `data/clean/{csv,parquet}/<tema>/` + `data/clean/informe_calidad.csv`.
  Ejecutar: `.venv\Scripts\python.exe etl/limpieza_datasets.py [tema ...]`.
- `etl/territorio.py`: tabla maestra de municipios (código INE 5 dígitos, 8.132) desde `data/raw/territorio/` ->
  `data/clean/*/territorio/`. `etl/construir_dwh.py`: Data Warehouse en estrella (DuckDB `data/warehouse/cpd_dwh.duckdb`
  + CSV/Parquet en `data/warehouse/`) y tabla analítica `analytic_municipio_features` (1 fila/municipio).
  Orden: limpieza_datasets.py -> territorio.py -> construir_dwh.py.
- Fase 3 hecha. Limitaciones: 17 nombres homónimos sin asignar, estudios solo en ~4.100 municipios, clima/suelo/
  telecom/agua a nivel provincia, sin coordenadas de municipio, `Tasa_Desempleo_ine` no es desempleo.
- App Streamlit: `streamlit run app/streamlit_app.py` (o lanzar_app.bat). Repo y issues en GitHub (EricRodriguezRojo/Proyecto_CPD_3, issues 1-14).
- Fase 4 hecha: `etl/analisis_eda.py` -> `data/analysis/` (+ sección Análisis en Streamlit). Hallazgo: los coeficientes provinciales de consumo ≈ cuota de población (r=0,9999).
- Idea del equipo: la IA final es un **chatbot** que pregunta los mínimos necesarios (potencia, refrigeración, PUE, inversión...) antes de recomendar ubicación (Fases 5-6).
- Prototipo de chat: `app/modelo_estudios.py` (regla sí/no por mediana de estudios superiores) + `app/chat_estudios.py` (Streamlit, reutiliza `ChatbotService` de chatbot_template sin tocarlo); `lanzar_chat.bat`.
- 2ª descarga de Drive (dic-2026): 4 datasets INE provinciales en `data/raw/demografia/provincial/` (población trimestral 2020-26, paro real, estudios 2021-24, envejecimiento) -> `etl_demografia_provincial` en limpieza_datasets.py, 4 hechos nuevos en el DWH y 5 columnas nuevas en `analytic_provincia_features`. Se marcan (no se borran) las provincias no peninsulares (columna `peninsular`).
- Fase 5 en curso (issue 10), carpeta `modelos/`: paso 1 `config_supuestos.toml` + `formulas_cpd.py` (energía, agua, OPEX, VAN/TIR/ROI, Monte Carlo; `evaluar_cpd()`), paso 2 `tendencias.py` (Theil-Sen + Mann-Kendall -> `data/analysis/*/tendencias_provincia`). Paso 3 `prevision_demanda.py` (Prophet plana elegida por parsimonia, escenarios 2026-2035, backtest de 8 modelos; dependencias en `modelos/requirements.txt`). Paso 4 `ranking_multicriterio.py` (TOPSIS, 45 provincias, pesos ajustables al CPD, sensibilidad y AUC vs CPDs -> `data/analysis/*/ranking_*`). Paso 5 `auditoria_cpd.py` (logística/RF/XGBoost sobre 52 provincias, leave-one-out, PR-AUC; importancias vs pesos -> `data/analysis/*/auditoria_cpd_*`, modelo en `data/models/`; hallazgo: lo que distingue a las provincias con CPD es el suelo caro y la población). Paso 6 hecho: `modelos/simulador.py` (motor: `simular()`, completa datos con supuestos de `[simulador]`, ranking + 8 respuestas), `modelos/asistente_cpd.py` (chatbot de reglas que pregunta potencia/refrigeración/PUE/inversión, sin LLM ni claves de API), `app/simulador_cpd.py` (simulador de 4 pestañas y dashboard de modelos) y `app/chat_cpd.py`; todo está en `app/streamlit_app.py` (secciones Assistant, Data center simulator, Model dashboard) (la app abre directamente en el chat con la barra lateral plegada; el explorador de datos está en «Data and analysis (team)») y el chat suelto con `lanzar_asistente.bat` (pantalla SOLO chat, sin menús; la recomendación da un bloque por cada provincia del top 3 con sus propios datos; el chat contesta «which is the worst/best province?» para un CPD pequeño/mediano/grande (tamaños en `[simulador]`); el chat habla en lenguaje llano, sin VAN/TIR/Monte Carlo/umbrales; una prueba vigila que no vuelva la jerga). Pruebas: `.venv\Scripts\python.exe -m pytest tests -q` (95: 55 del simulador y el asistente —incluidas entradas en español—, 34 casos verificados, 5 de humo de la web y 1 de cobertura). Verificación (paso 6e): `tests/verificacion_independiente.py` recalcula las cifras del chat con SQL sobre el DWH, fórmulas a mano, TOPSIS propio y Monte Carlo con otra semilla; `tests/casos_chat.py` (34 casos T01-T34 con veredicto y «por qué»; `python tests/casos_chat.py`); `tests/test_chat_verificado.py` y `tests/test_web_humo.py` (web con Streamlit AppTest). Resultado: 18 correctos, 13 defectos encontrados y corregidos (tabla de agua incoherente con el detalle en 10 de 45 provincias, riesgo regulatorio contestado con el ambiental, «-5 MW» leído como 5, ciudades no encontradas...), 3 limitaciones asumidas (errata en la refrigeración, Girona sin datos, TOPSIS compensatorio). No valida el realismo de los supuestos. No usa Tier, m², racks, FV propia ni latencia; riesgo regulatorio sin dato. Fallos reales que destapó: el Monte Carlo ignora `escenario_precio`, el OPEX no sigue a la ocupación, y la caja SQL puede leer archivos locales con `read_csv` (sin corregir). Dependencias en `requirements.txt` (todo el proyecto, Python 3.11+) y `requirements-app.txt` (solo ejecutar la app; comprobado sin Prophet/XGBoost/scikit-learn). El README va en inglés; **desde el 2026-12-14 la interfaz de la app y las respuestas del chat también están en inglés** (la entrada del chat acepta inglés y español; los nombres de lugares son los oficiales en español; los códigos internos —`aire`, `base`, `Viable`, claves de criterios— no cambian; el motor `modelos/simulador.py` tiene los diccionarios de etiquetas); solo los comentarios del código y este archivo siguen en español. **Desde el 2026-12-17 el chat tiene selector de idioma English / Español** (por defecto inglés; también `?lang=es` en la dirección o la variable de entorno `CPD_IDIOMA=es`): `Asistente(idioma="en"|"es")` en `modelos/asistente_cpd.py`; cada texto lleva sus dos versiones con `T(inglés, español)` y el idioma activo se fija con `simulador.en_idioma(...)` (variable de contexto, así que varias sesiones pueden usar idiomas distintos); `es()`, `limpio()`, `eur_llano()`, `pct()` dan el formato de cada idioma (1.234,5 / 1,234.5); al cambiar de idioma la web rehace la conversación con los mismos mensajes del usuario (`app/chat_cpd.py`). **Desde el mismo día el conmutador English / Español cubre TODA la web** (chat, simulador, panel de modelos y explorador de datos): `app/idioma_app.py` guarda el idioma de la sesión (`t(inglés, español)`, `selector()`, `grafico()`); hay dos conmutadores sincronizados (cabecera del chat y barra lateral); `etl/analisis_eda.py` escribe también `hallazgo_es` en `hallazgos_clave.csv`. Pruebas en `tests/test_idioma.py`: sin frases en inglés en una conversación en español, mismas cifras y provincias en los dos idiomas, cambio de idioma en la web. **Aviso de seguridad pendiente**: `data/scripts/ScrapingAPI_AEMET_Clima.py` y `etl/downloads/ScrapingAPI_AEMET_Clima.py` tienen una clave de API de AEMET escrita en el código y subida a GitHub: hay que revocarla en AEMET y leerla de una variable de entorno.
- Presentación de la defensa (ahora en español; la versión en inglés está en el historial de versiones del artefacto, 21 diapositivas, ~15 min con notas del orador): https://claude.ai/artifact/3guZ4gZfPUvkFoSUS24FTP (tipo Slides; se exporta a PowerPoint/PDF desde Share > Export). Falta poner los nombres del equipo en la portada (`[Nombres del equipo]`).
- Capas `data/clean/` y `data/clean/{csv,parquet}`: capas del Data Lake.
- `chatbot_template/`: plantilla heredada de otro proyecto (chatbot con Telegram y WhatsApp, `uv`).
  Contiene el dashboard Streamlit de Red Eléctrica:
  `chatbot_template/chatbot_template/dashboard/red_electrica_dashboard.py`. Se lanza con
  `dashboard_red_electrica.bat`. Lo del chatbot no forma parte del P3.
- `.venv/` en la raíz y otro dentro de `chatbot_template/`.

## Convenciones
- Python, pandas y pyarrow; los datos limpios en **Parquet**. Dashboard en **Streamlit**.
- Data Lake por capas: `data/raw` → `data/clean` → (gold / DWH en esquema estrella).
- Rutas siempre relativas a la raíz del proyecto (`Path(__file__).resolve().parents[...]`).
- Docstring al principio de cada script (qué hace, entrada, salida, cómo ejecutarlo) y comentarios
  en las funciones principales: la rúbrica lo exige.
- Usa la clave de municipio del INE (código de 5 dígitos) para unir todas las fuentes.

## Cómo trabajar (para ahorrar tokens)
- Haz tareas concretas, una fase por sesión. No releas todo el repositorio si no hace falta.
- Cuando termines una fase importante, actualiza la sección «Estado actual» de este archivo.

- La carpeta `docs/` (Word, guías, manuales, vídeo y capturas) se eliminó el 2026-12-17 porque la entrega ya está hecha; sigue en el historial de git. La imagen del esquema en estrella que usa la app está ahora en `app/assets/star_schema.png`.
