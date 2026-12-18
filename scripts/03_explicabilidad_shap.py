"""
TFM UNED — Fase 3: Explicabilidad avanzada (TreeSHAP) sobre el modelo ganador
(Random Forest Regressor) y generación de gráficos de impacto marginal en euros.
Corresponde a los Códigos 7.1 a 7.4 del TFM.
"""

import os
import geopandas as gpd
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Rutas relativas del repositorio
dir_proc = os.path.join("data", "processed")
dir_fig = "outputs"
os.makedirs(dir_fig, exist_ok=True)


# ==============================================================================
# 7.1. Cálculo exacto de valores TreeSHAP sobre el Random Forest ganador
# ==============================================================================
gdf_600 = gpd.read_file(
    os.path.join(dir_proc, "master_tenerife_600_secciones.gpkg")
)
y = gdf_600["Renta neta media por hogar"].values

nombres = {
    "viviendas_vacacionales_disponibles_oct_2024": "VUT Disponibles (Stock)",
    "plazas_disponibles_oct_2024": "Plazas Disponibles",
    "ingresos_totales_oct_2024": "Ingresos Totales VUT (€)",
    "tasa_de_vivienda_reservada_oct_2024": "Tasa Ocupación VUT (%)",
    "estancia_media_en_la_vivienda_vacacional_oct_2024": "Estancia Media (Días)",
    "densidad_vut_km2_mun": "Densidad VUT/km²",
    "densidad_plazas_km2_mun": "Densidad Plazas/km²",
    "area_km2": "Superficie Sección (km²)",
    "area_mun_km2": "Superficie Municipio (km²)",
}
X = gdf_600[list(nombres.keys())].rename(columns=nombres)

# Partición idéntica al entrenamiento (Train = 481, Test = 121)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

rf_optimo = RandomForestRegressor(
    n_estimators=200,
    max_depth=6,
    max_features="sqrt",
    min_samples_leaf=1,
    min_samples_split=10,
    random_state=42,
    n_jobs=-1,
).fit(X_train, y_train)

explainer = shap.TreeExplainer(rf_optimo)
shap_values = explainer(X_test)  # E[f(x)] = 38.288,22 €


# ==============================================================================
# 7.2. Gráfico de barras de importancia global (|SHAP| en euros)
# ==============================================================================
plt.figure(figsize=(10, 5), dpi=300)
shap.plots.bar(shap_values, show=False)
titulo_bar = (
    "Jerarquía Global de Predictores por Importancia Marginal\n"
    "(Media de Valores Absolutos SHAP en €)"
)
plt.title(titulo_bar, fontsize=11, fontweight="bold", pad=15)
plt.tight_layout()
ruta_f8 = os.path.join(dir_fig, "figura_09_shap_bar_importance.png")
plt.savefig(ruta_f8, dpi=300, bbox_inches="tight")
plt.close("all")


# ==============================================================================
# 7.3. Gráfico Beeswarm (magnitud y dirección del impacto en €)
# ==============================================================================
plt.figure(figsize=(11, 6), dpi=300)
shap.summary_plot(shap_values, X_test, show=False)
titulo_bee = (
    "Impacto de Factores Turísticos y Espaciales en la Renta\n"
    "(SHAP Summary Plot - Random Forest)"
)
plt.title(titulo_bee, fontsize=11, fontweight="bold", pad=15)
plt.xlabel(
    "Valor SHAP (Impacto marginal sobre la Renta del Hogar en €)",
    fontsize=10,
)
plt.tight_layout()
ruta_f9 = os.path.join(dir_fig, "figura_08_shap_summary_beeswarm.png")
plt.savefig(ruta_f9, dpi=300, bbox_inches="tight")
plt.close("all")


# ==============================================================================
# 7.4. Curva de dependencia SHAP (Densidad Plazas/km² × Estancia Media)
# ==============================================================================
plt.figure(figsize=(9, 5), dpi=300)
shap.dependence_plot(
    "Densidad Plazas/km²",
    shap_values.values,
    X_test,
    interaction_index="Estancia Media (Días)",
    show=False,
)
plt.title(
    "Curva de Dependencia SHAP: Densidad de Plazas vs. Renta",
    fontsize=11,
    fontweight="bold",
    pad=15,
)
plt.ylabel("Impacto SHAP en Renta (€)", fontsize=10)
plt.tight_layout()
ruta_f10 = os.path.join(dir_fig, "figura_10_shap_dependence_densidad.png")
plt.savefig(ruta_f10, dpi=300, bbox_inches="tight")
plt.close("all")
