"""
TFM UNED — Fase 1: Ingesta, limpieza, integración geoespacial (EPSG:4083),
ingeniería de características, auditoría IQR de Tukey y filtrado a Tenerife (N = 602).
Corresponde a los Códigos 3.1 a 3.5 del TFM.
"""

import glob
import os
import re
import geopandas as gpd
import numpy as np
import pandas as pd

# Rutas relativas del repositorio
dir_raw = os.path.join("data", "raw")
dir_proc = os.path.join("data", "processed")
os.makedirs(dir_proc, exist_ok=True)


# ==============================================================================
# 3.1. Carga, limpieza y pivotaje del ADRH (INE, 2024)
# ==============================================================================
ruta_in = os.path.join(dir_raw, "ine_adrh_renta_tenerife_2024.csv")
ruta_out = os.path.join(dir_proc, "ine_renta_2024_procesado.csv")

try:
    df_raw = pd.read_csv(ruta_in, sep=";", encoding="utf-8-sig", dtype=str)
except UnicodeDecodeError:
    df_raw = pd.read_csv(ruta_in, sep=";", encoding="latin-1", dtype=str)

filtro = (df_raw["Periodo"] == "2024") & (df_raw["Secciones"].notna())
df_secc = df_raw[filtro].copy()


def extraer_cusec(texto):
    m = re.search(r"\b(38\d{8})\b", str(texto))
    return m.group(1) if m else None


df_secc["seccion_censal"] = df_secc["Secciones"].apply(extraer_cusec)
if df_secc["seccion_censal"].isnull().all():
    df_secc["seccion_censal"] = df_secc["Secciones"].str.extract(r"^(\d{10})")[0]

tot = (
    df_secc["Total"]
    .str.replace(".", "", regex=False)
    .str.replace(",", ".", regex=False)
)
df_secc["Total_num"] = pd.to_numeric(tot, errors="coerce")

df_renta = df_secc.pivot_table(
    index=["seccion_censal", "Municipios"],
    columns="Indicadores de renta media y mediana",
    values="Total_num",
    aggfunc="first",
).reset_index()
df_renta.columns.name = None
df_renta.to_csv(ruta_out, index=False, encoding="utf-8")
print(f"Secciones procesadas: {len(df_renta)} | Shape: {df_renta.shape}")


# ==============================================================================
# 3.2. Transformación, mapeo de códigos INE y depuración VUT (ISTAC, 2024)
# ==============================================================================
ruta_vut = os.path.join(dir_raw, "istac_vut_tenerife.xlsx")
df_raw_vut = pd.read_excel(ruta_vut, header=None)

cols_mes = [str(c).strip() for c in list(df_raw_vut.iloc[14])[2:]]
df_d = df_raw_vut.iloc[15:].copy()
df_d.columns = ["indicador", "municipio"] + cols_mes
df_d["indicador"] = df_d["indicador"].ffill().astype(str).str.strip()
df_d["municipio"] = df_d["municipio"].astype(str).str.strip()

excl = ["Tenerife", "Canary Islands", "Canarias", "Total", "nan", "None"]
mask_mun = ~df_d["municipio"].isin(excl) & (df_d["municipio"].str.len() > 0)
df_d = df_d[mask_mun].copy()

for c in cols_mes:
    txt = (
        df_d[c].astype(str)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    df_d[c] = pd.to_numeric(txt, errors="coerce")

col_oct = "10/2024" if "10/2024" in cols_mes else cols_mes[0]
df_d["acum_2024"] = df_d[cols_mes].sum(axis=1)
df_d["med_2024"] = df_d[cols_mes].mean(axis=1)
df_d["oct_2024"] = df_d[col_oct]


def limpiar_ind(t):
    t = t.lower()
    reemp = [
        (r"[áàä]", "a"),
        (r"[éèë]", "e"),
        (r"[íìï]", "i"),
        (r"[óòö]", "o"),
        (r"[úùü]", "u"),
    ]
    for p, r in reemp:
        t = re.sub(p, r, t)
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]", "_", t)).strip("_")


df_d["ind"] = df_d["indicador"].apply(limpiar_ind)

p_acum = df_d.pivot_table(
    index="municipio", columns="ind", values="acum_2024", aggfunc="first"
).add_suffix("_acum_2024")
p_med = df_d.pivot_table(
    index="municipio", columns="ind", values="med_2024", aggfunc="first"
).add_suffix("_media_2024")
p_oct = df_d.pivot_table(
    index="municipio", columns="ind", values="oct_2024", aggfunc="first"
).add_suffix("_oct_2024")
df_vut = p_acum.join(p_med).join(p_oct).reset_index()

dic_ine_tenerife = {
    "Adeje": "38001", "Arafo": "38004", "Arico": "38005", "Arona": "38006",
    "Buenavista del Norte": "38010", "Candelaria": "38011", "Fasnia": "38012",
    "Garachico": "38015", "Granadilla de Abona": "38017", "La Guancha": "38018",
    "Guía de Isora": "38019", "Güímar": "38020", "Icod de los Vinos": "38022",
    "San Cristóbal de La Laguna": "38023", "La Matanza de Acentejo": "38025",
    "La Orotava": "38026", "Puerto de la Cruz": "38028", "Los Realejos": "38031",
    "El Rosario": "38032", "San Juan de la Rambla": "38034",
    "San Miguel de Abona": "38035", "Santa Cruz de Tenerife": "38038",
    "Santa Úrsula": "38039", "Santiago del Teide": "38040", "El Sauzal": "38041",
    "Los Silos": "38042", "Tacoronte": "38043", "El Tanque": "38044",
    "Tegueste": "38046", "La Victoria de Acentejo": "38051",
    "Vilaflor de Chasna": "38052",
}

df_vut["codigo_municipio_ine"] = df_vut["municipio"].map(dic_ine_tenerife)
ruido = ["copyright", "contacts", "rights_holder"]
cols_drop = [c for c in df_vut.columns if any(m in c.lower() for m in ruido)]
df_vut_limpio = df_vut[df_vut["codigo_municipio_ine"].notna()].drop(columns=cols_drop)

cols_geo = ["codigo_municipio_ine", "municipio"]
otras = sorted([c for c in df_vut_limpio.columns if c not in cols_geo])
df_vut_limpio = df_vut_limpio[cols_geo + otras]
df_vut_limpio.to_csv(
    os.path.join(dir_proc, "istac_vut_2024_procesado.csv"),
    index=False,
    encoding="utf-8",
)


# ==============================================================================
# 3.3. Integración geoespacial (IGN + INE + ISTAC) y reproyección a EPSG:4083
# ==============================================================================
df_renta = pd.read_csv(
    os.path.join(dir_proc, "ine_renta_2024_procesado.csv"),
    dtype={"seccion_censal": str},
)
df_vut = pd.read_csv(
    os.path.join(dir_proc, "istac_vut_2024_procesado.csv"),
    dtype={"codigo_municipio_ine": str},
)

shps = (
    glob.glob(os.path.join(dir_raw, "cartografia", "**", "*.shp"), recursive=True)
    + glob.glob(os.path.join(dir_raw, "cartografia", "*.shp"))
)
gdf_raw = gpd.read_file(shps[0])
gdf_raw["cusec_clean"] = gdf_raw["CUSEC"].astype(str).str.zfill(10)
gdf_tf = gdf_raw[gdf_raw["cusec_clean"].str.startswith("38")].copy()

if gdf_tf.crs is None or gdf_tf.crs.to_epsg() != 4083:
    gdf_tf = gdf_tf.to_crs(epsg=4083)

gdf_tf["area_km2"] = gdf_tf.geometry.area / 1_000_000.0
gdf_master = gdf_tf.merge(
    df_renta, left_on="cusec_clean", right_on="seccion_censal", how="inner"
)
gdf_master["codigo_municipio_ine"] = gdf_master["cusec_clean"].str[:5]
gdf_master = gdf_master.merge(df_vut, on="codigo_municipio_ine", how="left")

drop_ign = [
    "CPRO", "CMUN", "CDIS", "CSEC", "CNUT0", "CNUT1",
    "CNUT2", "CNUT3", "CLAU2", "NPRO", "NMUN",
]
cols_drop = [c for c in drop_ign if c in gdf_master.columns]
gdf_master = gdf_master.drop(columns=cols_drop, errors="ignore")

ruta_gpkg = os.path.join(dir_proc, "master_tenerife_secciones_2024.gpkg")
ruta_csv = os.path.join(dir_proc, "master_tenerife_secciones_2024.csv")
gdf_master.to_file(ruta_gpkg, driver="GPKG")
gdf_master.drop(columns="geometry").to_csv(ruta_csv, index=False, encoding="utf-8")


# ==============================================================================
# 3.4. Ingeniería de características: superficies, densidades y ratio de presión
# ==============================================================================
gdf = gpd.read_file(ruta_gpkg)
sup_mun = (
    gdf.groupby("codigo_municipio_ine")["area_km2"]
    .sum()
    .rename("area_mun_km2")
)
gdf = gdf.merge(sup_mun, on="codigo_municipio_ine", how="left")

col_vut = "viviendas_vacacionales_disponibles_oct_2024"
col_plz = "plazas_disponibles_oct_2024"
col_ing = "ingresos_totales_oct_2024"

gdf["densidad_vut_km2_mun"] = gdf[col_vut] / gdf["area_mun_km2"]
gdf["densidad_plazas_km2_mun"] = gdf[col_plz] / gdf["area_mun_km2"]
gdf["ingreso_medio_por_vut_oct"] = (
    gdf[col_ing] / gdf[col_vut]
).replace([np.inf, -np.inf], np.nan)

renta_mes = gdf["Renta neta media por hogar"] / 12.0
gdf["ratio_presion_vut_renta"] = gdf["ingreso_medio_por_vut_oct"] / renta_mes
gdf["ratio_renta_pers_hogar"] = (
    gdf["Renta neta media por persona"] / gdf["Renta neta media por hogar"]
)


# ==============================================================================
# 3.5. Auditoría de outliers (IQR de Tukey) y filtrado definitivo (N = 602)
# ==============================================================================
vars_iqr = [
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

resumen = []
for v in vars_iqr:
    s = gdf[v].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    resumen.append({
        "Variable": v,
        "Recuento": int(s.count()),
        "Media": round(s.mean(), 2),
        "Desv. Típica": round(s.std(), 2),
        "Mínimo": round(s.min(), 2),
        "Q1 (25%)": round(q1, 2),
        "Mediana": round(s.median(), 2),
        "Q3 (75%)": round(q3, 2),
        "Máximo": round(s.max(), 2),
        "Outliers (IQR)": n_out,
        "% Outliers": round(n_out / len(s) * 100, 2),
    })

ruta_tab = os.path.join(dir_proc, "tabla_estadisticos_descriptivos_uned.csv")
pd.DataFrame(resumen).to_csv(ruta_tab, index=False, encoding="utf-8")

gdf.to_file(
    os.path.join(dir_proc, "master_tenerife_features_2024.gpkg"), driver="GPKG"
)

# Exclusión de 82 secciones de islas menores -> Tenerife N = 602
gdf_tenerife = gdf[gdf[col_vut].notna()].copy()
gdf_tenerife.to_file(
    os.path.join(dir_proc, "master_tenerife_600_secciones.gpkg"), driver="GPKG"
)
gdf_tenerife.drop(columns="geometry").to_csv(
    os.path.join(dir_proc, "master_tenerife_600_secciones.csv"),
    index=False,
    encoding="utf-8",
)
