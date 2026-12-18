# Impacto Socioeconómico de la Presión Turística y Crisis Habitacional en Tenerife

Estudio empírico geoespacial y de *Machine Learning* a escala inframunicipal (**602 secciones censales** en 31 municipios) para cuantificar la relación entre la concentración de Viviendas de Uso Turístico (VUT) y la renta neta media por hogar en Tenerife.

---

## 1. Problema y Enfoque
Los promedios municipales ocultan fuertes asimetrías internas (enclaves litorales saturados frente a áreas residenciales). Este proyecto integra microdatos oficiales de tres organismos públicos españoles para responder a tres preguntas concretas:
1. ¿Se asocia la presión de la vivienda vacacional con una menor renta neta media por hogar?
2. ¿Qué pesa más: el volumen bruto de oferta o la **densidad territorial** por km²?
3. ¿Existe un **umbral objetivo de saturación** a partir del cual el impacto pasa a ser sistemáticamente negativo?

---

## 2. Pipeline de Datos y Control de Calidad (ETL & DQA)
* **Fuentes oficiales integradas:**
  * **INE — ADRH (2024):** Renta neta media por hogar y por persona (clave oficial CUSEC de 10 dígitos).
  * **ISTAC (2024):** Stock de VUT, plazas disponibles, tasa de ocupación, estancia media e ingresos mensuales estimados (31 municipios).
  * **IGN (2025):** Cartografía oficial de secciones censales (`SECC_CE_20250101`), reproyectada de WGS84 a **REGCAN95 / UTM 28N (`EPSG:4083`)** para el cálculo métrico exacto de superficies (km²).
* **Depuración y rigor metodológico:**
  * Pivotaje de formato largo a ancho, normalización numérica y cruce en dos etapas: 1:1 (IGN + INE) y m:1 (ISTAC).
  * Auditoría provincial sobre 684 secciones censales y filtrado estricto a **N = 602 secciones completas de Tenerife** (exclusión de 82 secciones de La Palma, La Gomera y El Hierro sin registros turísticos homólogos; **0 valores nulos**).
  * **Auditoría de valores atípicos (IQR de Tukey):** Los casos extremos se conservaron deliberadamente tras validar su origen real (alta concentración turística en el sur y rentas elevadas en el área metropolitana, no errores de registro).
  * **Control de *Data Leakage*:** El indicador `ratio_presion_vut_renta` se empleó únicamente en el análisis exploratorio y el *clustering*, excluyéndose de los modelos supervisados por incorporar la variable objetivo en el denominador. El escalado (`RobustScaler`) se ajustó exclusivamente sobre el conjunto de entrenamiento.

---

## 3. Comparativa de Modelos (Conjunto de Prueba: N = 121 | Partición 80/20 | 5-Fold CV)

| Modelo | Familia | R² (Test) | MAE (€) | RMSE (€) |
| :--- | :--- | :---: | :---: | :---: |
| **Random Forest (Ganador)** | Ensamble (Bagging) | **0,1697** | **6.827,63 €** | **9.896,78 €** |
| XGBoost | Ensamble (Boosting) | 0,1489 | 7.045,96 € | 10.020,21 € |
| Red Neuronal (MLP) | Deep Learning | 0,0851 | 7.165,91 € | 10.388,89 € |
| Lasso (L1) | Lineal Regularizado | 0,0633 | 7.249,93 € | 10.512,03 € |
| Ridge (L2) | Lineal Regularizado | 0,0633 | 7.250,96 € | 10.512,16 € |
| SVR (Kernel RBF) | Margen / Kernel | 0,0491 | 6.948,37 € | 10.591,31 € |
| **PCA + K-Means** | No Supervisado | **Silueta: 0,7211** | N/A | N/A |

*Explicar casi el 17 % de la varianza de la renta por hogar fuera de muestra utilizando únicamente indicadores turísticos y superficie —sin educación, desempleo ni estructura ocupacional— confirma el peso estructural del fenómeno. La ventaja de 2,68x de Random Forest frente a Lasso evidencia relaciones no lineales y saltos discretos.*

---

## 4. Principales Hallazgos Empíricos

### A. Brecha Territorial Confirmada (PCA + K-Means)
La reducción mediante PCA (65,72 % de varianza acumulada en 2 componentes) y la partición óptima (`k = 2`, Coeficiente de Silueta = `0,7211`) dividen la isla en dos bloques nítidos:
* **Clúster 0 — Residencial y Metropolitano (N = 550):** renta media de **38.729,76 €**, densidad media de **40,83 plazas/km²** y ratio de presión VUT/renta de **0,53**.
* **Clúster 1 — Polo de Alta Concentración Vacacional en el Sur (N = 52, Arona/Adeje):** renta media de **34.347,92 € (-4.381,84 €)**, densidad media de **209,20 plazas/km²** (>5x superior) y ratio de presión de **0,81**.

![Clustering y Zonificación Cartográfica de Tenerife](outputs/figura_07_modelo_06_clustering_pca_diagnostico.png)

### B. Densidad Relativa > Volumen Bruto (TreeSHAP)
La descomposición exacta en euros sobre el Random Forest ganador (valor base `E[f(x)] = 38.288,22 €`) demuestra que la concentración espacial domina sobre el stock absoluto:
* **Densidad de plazas/km² (`±735,67 €`)** multiplica por **4,19** el impacto de las plazas brutas disponibles (`±175,59 €`).
* **Densidad de VUT/km² (`±721,41 €`)** multiplica por **4,92** el impacto del stock absoluto de VUT (`±146,54 €`).
* **Estancia media (`±850,74 €`)** destaca como el principal predictor turístico: las estancias más largas del sur vacacional penalizan la renta estimada frente a las estancias cortas urbanas.

![Impacto Marginal SHAP en Euros](outputs/figura_08_shap_summary_beeswarm.png)

### C. Umbral de Saturación: > 200 plazas/km²
La curva de dependencia SHAP dibuja una relación no lineal con un **punto de ruptura claro por encima de las 200 plazas/km²**: todas las secciones de prueba que superan ese umbral (asociadas a estancias medias de 4,1 a 4,6 días) muestran un impacto unánimemente negativo de entre **-802,65 € y -1.303,19 €** por hogar, convergiendo con el Clúster 1 del sur (209,20 plazas/km²).

![Curva de Dependencia SHAP - Umbral 200 plazas/km2](outputs/figura_10_shap_dependence_densidad.png)

---

## 5. Limitaciones Metodológicas
* **Asimetría de escala espacial:** La renta (INE) y la cartografía (IGN) operan a nivel de sección censal (602), mientras que los datos oficiales de VUT (ISTAC) se publican a escala municipal (31).
* **Diseño transversal (2024):** Identifica asociaciones estadísticas robustas y un umbral operativo, no causalidad temporal estricta.
* **Fuentes públicas no disponibles a escala censal:** No se incorporaron microdatos de precios efectivos de alquiler (€/m²) ni indicadores sanitarios desagregados por sección censal.

---

## 6. Stack Técnico y Estructura
* **Lenguaje y Librerías:** Python 3 (`pandas`, `numpy`, `geopandas`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, `seaborn`, `openpyxl`).
* **Flujo de ejecución:**
  1. `scripts/01_etl_integracion_geoespacial.py` — Ingesta, limpieza, reproyección `EPSG:4083`, ingeniería de variables y auditoría IQR.
  2. `scripts/02_eda_y_modelizacion_ml.py` — Correlación de Spearman (ρ = -0,727 entre ratio de presión y renta; ρ ≥ 0,98 en volúmenes brutos), entrenamiento de los 5 modelos supervisados y *clustering* `PCA + K-Means`.
  3. `scripts/03_explicabilidad_shap.py` — Cálculo exacto `TreeSHAP` y gráficos marginales en euros.
