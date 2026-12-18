"""
TFM UNED — Fase 2: Análisis exploratorio (Spearman), configuración experimental
(80/20 + RobustScaler), modelos supervisados (Lasso, Ridge, Random Forest,
XGBoost, SVR, MLP) y clustering espacial no supervisado (PCA + K-Means).
Corresponde a los Códigos 4.1 y 5.1 a 5.7 del TFM.
"""

import os
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

# Rutas relativas del repositorio
dir_proc = os.path.join("data", "processed")
dir_fig = "outputs"
os.makedirs(dir_proc, exist_ok=True)
os.makedirs(dir_fig, exist_ok=True)

# Carga de la base depurada de Tenerife (N = 602 secciones censales)
gdf_600 = gpd.read_file(
    os.path.join(dir_proc, "master_tenerife_600_secciones.gpkg")
)


# ==============================================================================
# 4.1. Matriz de correlación de Spearman y mapa de calor (N = 602)
# ==============================================================================
cols_corr = {
    "Renta neta media por hogar": "Renta_Hogar",
    "Renta neta media por persona": "Renta_Persona",
    "viviendas_vacacionales_disponibles_oct_2024": "VUT_Disponibles",
    "plazas_disponibles_oct_2024": "Plazas_Disponibles",
    "ingresos_totales_oct_2024": "Ingresos_VUT",
    "tasa_de_vivienda_reservada_oct_2024": "Tasa_Ocupacion",
    "densidad_plazas_km2_mun": "Densidad_Plazas_km2",
    "ratio_presion_vut_renta": "Ratio_Presion_VUT",
    "area_km2": "Superficie_km2",
}

df_corr = gdf_600[list(cols_corr.keys())].rename(columns=cols_corr)
matriz_spearman = df_corr.corr(method="spearman").round(3)
matriz_spearman.to_csv(os.path.join(dir_proc, "matriz_correlacion_spearman.csv"))

plt.figure(figsize=(10, 8), dpi=300)
mask = np.triu(np.ones_like(matriz_spearman, dtype=bool))
sns.heatmap(
    matriz_spearman,
    mask=mask,
    cmap="coolwarm",
    vmax=1.0,
    vmin=-1.0,
    center=0,
    square=True,
    linewidths=0.8,
    annot=True,
    fmt=".2f",
    cbar_kws={"shrink": 0.8, "label": "Coeficiente de Spearman (ρ)"},
)
titulo = (
    "Matriz de Correlación de Spearman\n"
    f"(Tenerife, N = {len(gdf_600)} Secciones Censales)"
)
plt.title(titulo, fontsize=12, fontweight="bold", pad=15)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
ruta_f1 = os.path.join(dir_fig, "figura_01_heatmap_correlacion_tenerife.png")
plt.savefig(ruta_f1, dpi=300, bbox_inches="tight")
plt.close()


# ==============================================================================
# 5.1. Configuración experimental común (Modelos supervisados M1-M5)
# ==============================================================================
y = gdf_600["Renta neta media por hogar"].values

# 9 predictores (se excluye ratio_presion_vut_renta por data leakage)
feature_cols = [
    "viviendas_vacacionales_disponibles_oct_2024",
    "plazas_disponibles_oct_2024",
    "ingresos_totales_oct_2024",
    "tasa_de_vivienda_reservada_oct_2024",
    "estancia_media_en_la_vivienda_vacacional_oct_2024",
    "densidad_vut_km2_mun",
    "densidad_plazas_km2_mun",
    "area_km2",
    "area_mun_km2",
]
X = gdf_600[feature_cols].copy()

# Partición reproducible 80 % train (N = 481) / 20 % test (N = 121)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def calcular_metricas(y_real, y_pred, nombre):
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    return {
        "Modelo": nombre,
        "R2 (Test)": round(r2_score(y_real, y_pred), 4),
        "MAE (€)": round(mean_absolute_error(y_real, y_pred), 2),
        "RMSE (€)": round(rmse, 2),
    }


# ==============================================================================
# 5.2. Modelo 1: Regresión lineal regularizada (LassoCV y RidgeCV)
# ==============================================================================
lasso_model = LassoCV(
    alphas=np.logspace(-3, 4, 100), cv=5, random_state=42, max_iter=10000
).fit(X_train_scaled, y_train)

ridge_model = RidgeCV(
    alphas=np.logspace(-3, 4, 100),
    cv=5,
    scoring="neg_root_mean_squared_error",
).fit(X_train_scaled, y_train)

y_pred_lasso = lasso_model.predict(X_test_scaled)
y_pred_ridge = ridge_model.predict(X_test_scaled)

metricas_lasso = calcular_metricas(y_test, y_pred_lasso, "Lasso (L1)")
metricas_ridge = calcular_metricas(y_test, y_pred_ridge, "Ridge (L2)")

df_coef = pd.DataFrame({
    "Predictor": feature_cols,
    "Coef_Lasso": lasso_model.coef_,
    "Coef_Ridge": ridge_model.coef_,
}).sort_values("Coef_Lasso", key=abs, ascending=False)

fig, axs = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
col = ["#d95f02" if c < 0 else "#1b9e77" for c in df_coef["Coef_Lasso"]]
axs[0].barh(df_coef["Predictor"], df_coef["Coef_Lasso"], color=col, alpha=0.85)
axs[0].axvline(0, color="k", ls="--", lw=0.8)
axs[0].set_title("Selección de Variables por Lasso (L1)")
axs[0].invert_yaxis()

lims = [
    min(y_test.min(), y_pred_lasso.min()),
    max(y_test.max(), y_pred_lasso.max()),
]
axs[1].scatter(y_test, y_pred_lasso, alpha=0.6, color="#2b83ba", edgecolors="k")
axs[1].plot(lims, lims, "r--", label="Predicción Ideal")
r2_l, mae_l = metricas_lasso["R2 (Test)"], metricas_lasso["MAE (€)"]
axs[1].set_title(f"Lasso | R²={r2_l:.3f} | MAE={mae_l:.0f} €")
axs[1].legend()
plt.tight_layout()
ruta_f2 = os.path.join(dir_fig, "figura_02_modelo_01_lasso_diagnostico.png")
plt.savefig(ruta_f2, dpi=300, bbox_inches="tight")
plt.close()


# ==============================================================================
# 5.3. Modelo 2: Random Forest Regressor con GridSearchCV (5-Fold CV)
# ==============================================================================
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [4, 6, 8, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.7],
}
grid_rf = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
).fit(X_train, y_train)

best_rf = grid_rf.best_estimator_
y_pred_rf = best_rf.predict(X_test)
metricas_rf = calcular_metricas(y_test, y_pred_rf, "Random Forest")

df_imp_rf = pd.DataFrame({
    "Predictor": feature_cols,
    "Importancia": best_rf.feature_importances_,
}).sort_values("Importancia", ascending=False)

fig, axs = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
axs[0].barh(
    df_imp_rf["Predictor"], df_imp_rf["Importancia"], color="#2c7fb8", alpha=0.85
)
axs[0].set_title("Importancia de Predictores (Random Forest - MDI)")
axs[0].invert_yaxis()

lims = [
    min(y_test.min(), y_pred_rf.min()),
    max(y_test.max(), y_pred_rf.max()),
]
axs[1].scatter(y_test, y_pred_rf, alpha=0.6, color="#7fcdbb", edgecolors="k")
axs[1].plot(lims, lims, "r--", label="Predicción Ideal")
r2_rf, mae_rf = metricas_rf["R2 (Test)"], metricas_rf["MAE (€)"]
axs[1].set_title(f"Random Forest | R²={r2_rf:.3f} | MAE={mae_rf:.0f} €")
axs[1].legend()
plt.tight_layout()
ruta_f3 = os.path.join(dir_fig, "figura_03_modelo_02_random_forest_diagnostico.png")
plt.savefig(ruta_f3, dpi=300, bbox_inches="tight")
plt.close()


# ==============================================================================
# 5.4. Modelo 3: XGBoost Regressor con regularización L1/L2 y GridSearchCV
# ==============================================================================
param_grid_xgb = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [3, 4, 5],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "reg_alpha": [0.1, 1.0],
    "reg_lambda": [1.0, 5.0],
}
xgb_base = XGBRegressor(
    objective="reg:squarederror", random_state=42, n_jobs=-1
)
grid_xgb = GridSearchCV(
    xgb_base,
    param_grid_xgb,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
).fit(X_train, y_train)

best_xgb = grid_xgb.best_estimator_
y_pred_xgb = best_xgb.predict(X_test)
metricas_xgb = calcular_metricas(y_test, y_pred_xgb, "XGBoost")

df_imp_xgb = pd.DataFrame({
    "Predictor": feature_cols,
    "Gain": best_xgb.feature_importances_,
}).sort_values("Gain", ascending=False)

fig, axs = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
axs[0].barh(
    df_imp_xgb["Predictor"], df_imp_xgb["Gain"], color="#d95f02", alpha=0.85
)
axs[0].set_title("Importancia de Predictores (XGBoost - Gain)")
axs[0].invert_yaxis()

lims = [
    min(y_test.min(), y_pred_xgb.min()),
    max(y_test.max(), y_pred_xgb.max()),
]
axs[1].scatter(y_test, y_pred_xgb, alpha=0.6, color="#e7298a", edgecolors="k")
axs[1].plot(lims, lims, "r--", label="Predicción Ideal")
r2_x, mae_x = metricas_xgb["R2 (Test)"], metricas_xgb["MAE (€)"]
axs[1].set_title(f"XGBoost | R²={r2_x:.3f} | MAE={mae_x:.0f} €")
axs[1].legend()
plt.tight_layout()
ruta_f4 = os.path.join(dir_fig, "figura_04_modelo_03_xgboost_diagnostico.png")
plt.savefig(ruta_f4, dpi=300, bbox_inches="tight")
plt.close()


# ==============================================================================
# 5.5. Modelo 4: Support Vector Regression (SVR kernel RBF)
# ==============================================================================
svr_base = TransformedTargetRegressor(
    regressor=SVR(kernel="rbf"),
    transformer=RobustScaler(),
)
param_grid_svr = {
    "regressor__C": [0.5, 1.0, 5.0, 10.0, 20.0],
    "regressor__epsilon": [0.05, 0.1, 0.2, 0.3],
    "regressor__gamma": ["scale", "auto", 0.05, 0.1, 0.2],
}
grid_svr = GridSearchCV(
    svr_base,
    param_grid_svr,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
).fit(X_train_scaled, y_train)

y_pred_svr = grid_svr.best_estimator_.predict(X_test_scaled)
metricas_svr = calcular_metricas(y_test, y_pred_svr, "SVR RBF")

fig, axs = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
residuos = y_test - y_pred_svr
axs[0].scatter(y_pred_svr, residuos, alpha=0.6, color="#7570b3", edgecolors="k")
axs[0].axhline(0, color="r", ls="--", lw=1.2)
axs[0].set_title("Distribución de Residuos (SVR RBF en Test)")

lims = [
    min(y_test.min(), y_pred_svr.min()),
    max(y_test.max(), y_pred_svr.max()),
]
axs[1].scatter(y_test, y_pred_svr, alpha=0.6, color="#984ea3", edgecolors="k")
axs[1].plot(lims, lims, "r--", label="Predicción Ideal")
r2_s, mae_s = metricas_svr["R2 (Test)"], metricas_svr["MAE (€)"]
axs[1].set_title(f"SVR RBF | R²={r2_s:.3f} | MAE={mae_s:.0f} €")
axs[1].legend()
plt.tight_layout()
ruta_f5 = os.path.join(dir_fig, "figura_05_modelo_04_svr_diagnostico.png")
plt.savefig(ruta_f5, dpi=300, bbox_inches="tight")
plt.close()


# ==============================================================================
# 5.6. Modelo 5: Red Neuronal Perceptrón Multicapa (MLPRegressor)
# ==============================================================================
mlp_reg = MLPRegressor(
    activation="relu",
    solver="adam",
    max_iter=1500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=25,
)
mlp_base = TransformedTargetRegressor(
    regressor=mlp_reg, transformer=RobustScaler()
)
param_grid_mlp = {
    "regressor__hidden_layer_sizes": [(32,), (64,), (64, 32), (32, 16)],
    "regressor__alpha": [0.001, 0.01, 0.1, 1.0],
    "regressor__learning_rate_init": [0.005, 0.01],
}
grid_mlp = GridSearchCV(
    mlp_base,
    param_grid_mlp,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
).fit(X_train_scaled, y_train)

best_mlp = grid_mlp.best_estimator_
y_pred_mlp = best_mlp.predict(X_test_scaled)
metricas_mlp = calcular_metricas(y_test, y_pred_mlp, "MLP")

fig, axs = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
lims = [
    min(y_test.min(), y_pred_mlp.min()),
    max(y_test.max(), y_pred_mlp.max()),
]
axs[0].scatter(y_test, y_pred_mlp, alpha=0.6, color="#1b9e77", edgecolors="k")
axs[0].plot(lims, lims, "r--", label="Predicción Ideal")
r2_m, mae_m = metricas_mlp["R2 (Test)"], metricas_mlp["MAE (€)"]
axs[0].set_title(f"MLP | R²={r2_m:.3f} | MAE={mae_m:.0f} €")
axs[0].legend()

axs[1].plot(best_mlp.regressor_.loss_curve_, color="#1b9e77", lw=2)
axs[1].set_title("Evolución de la Función de Pérdida (MLP)")
axs[1].grid(True, ls=":", alpha=0.6)
plt.tight_layout()
ruta_f6 = os.path.join(dir_fig, "figura_06_modelo_05_mlp_diagnostico.png")
plt.savefig(ruta_f6, dpi=300, bbox_inches="tight")
plt.close()


# ==============================================================================
# Resumen comparativo de modelos supervisados (N = 121 test)
# ==============================================================================
df_comparativa = pd.DataFrame([
    metricas_lasso,
    metricas_ridge,
    metricas_rf,
    metricas_xgb,
    metricas_svr,
    metricas_mlp,
])
print(df_comparativa.to_string(index=False))


# ==============================================================================
# 5.7. Modelo 6: Clustering espacial no supervisado (PCA + K-Means)
# ==============================================================================
cols_cl = [
    "Renta neta media por hogar",
    "Renta neta media por persona",
    "viviendas_vacacionales_disponibles_oct_2024",
    "plazas_disponibles_oct_2024",
    "ingresos_totales_oct_2024",
    "tasa_de_vivienda_reservada_oct_2024",
    "densidad_plazas_km2_mun",
    "ratio_presion_vut_renta",
    "area_km2",
]
X_std = StandardScaler().fit_transform(gdf_600[cols_cl])

# Varianza retenida: PC1 41,71 % + PC2 24,01 % = 65,72 %
X_pca = PCA(n_components=2, random_state=42).fit_transform(X_std)

inercia, siluetas, rango_k = [], [], range(2, 8)
for k in rango_k:
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
    etq = km.fit_predict(X_pca)
    inercia.append(km.inertia_)
    siluetas.append(silhouette_score(X_pca, etq))

k_optimo = rango_k[np.argmax(siluetas)]  # k = 2 (Silueta = 0,7211)
km_fin = KMeans(
    n_clusters=k_optimo, init="k-means++", n_init=30, random_state=42
)
gdf_600["cluster"] = km_fin.fit_predict(X_pca)
gdf_600["PC1"], gdf_600["PC2"] = X_pca[:, 0], X_pca[:, 1]

ruta_cl = os.path.join(dir_proc, "master_tenerife_clustered_600.gpkg")
gdf_600.to_file(ruta_cl, driver="GPKG")

cmap_cl = ListedColormap(["#e41a1c", "#377eb8"])
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5), dpi=300)

ax1.plot(rango_k, inercia, "o-", color="tab:blue", lw=2)
ax1.twinx().plot(rango_k, siluetas, "s--", color="tab:red", lw=2)
ax1.set_title("Optimización de k: Codo y Silueta")

ax2.scatter(
    gdf_600["PC1"],
    gdf_600["PC2"],
    c=gdf_600["cluster"],
    cmap=cmap_cl,
    alpha=0.7,
    edgecolors="k",
    s=40,
)
centros = km_fin.cluster_centers_
ax2.scatter(
    centros[:, 0],
    centros[:, 1],
    s=160,
    c="yellow",
    marker="X",
    edgecolors="k",
    label="Centroides",
)
ax2.set_title("Espacio Latente PCA (Varianza: 65.7%)")
ax2.legend()

gdf_600.plot(
    column="cluster",
    cmap=cmap_cl,
    categorical=True,
    legend=True,
    ax=ax3,
    edgecolor="k",
    lw=0.2,
    legend_kwds={"title": "Clúster Territorial", "loc": "lower left"},
)
ax3.set_title(f"Zonificación Cartográfica (Tenerife, N={len(gdf_600)})")
ax3.axis("off")

plt.tight_layout()
ruta_f7 = os.path.join(dir_fig, "figura_07_modelo_06_clustering_pca_diagnostico.png")
plt.savefig(ruta_f7, dpi=300, bbox_inches="tight")
plt.close()
