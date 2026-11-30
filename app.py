"""
App Streamlit — Predicción del % de ocupación de habitaciones (TNOH) del mes siguiente (t+1)
por segmento hotelero. SI709 Business Predictive Analytics — Grupo 5.

Requiere la carpeta `salidas_hito2/` generada por el notebook (sección 11):
  modelo_tnoh.joblib, pronostico_siguiente_mes.csv, predicciones_test.csv,
  metricas_cv.csv, metricas_mes_cv.csv, metricas_baselines_cv.csv,
  metricas_test.csv, metricas_test_por_nivel.csv
"""
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Ocupación hotelera t+1", page_icon="🏨", layout="wide")

CARPETA = Path(os.environ.get("CARPETA_SALIDA", Path(__file__).parent / "salidas_hito2"))
SEG = ["DEPARTAMENTO", "DESCRIPCIÓN CLASE", "DESCRIPCIÓN CATEGORÍA"]


# ----------------------------------------------------------------------------- carga
@st.cache_resource
def cargar_modelo():
    ruta = CARPETA / "modelo_tnoh.joblib"
    return joblib.load(ruta) if ruta.exists() else None


@st.cache_data
def leer(nombre, fechas=None):
    ruta = CARPETA / nombre
    if not ruta.exists():
        return None
    return pd.read_csv(ruta, parse_dates=fechas or [])


def importancia(paquete):
    pipe = paquete["modelo"]
    nombres = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["modelo"].feature_importances_, index=nombres)

    def original(n):
        n = n.split("__", 1)[1]
        for c in paquete["cat_cols"]:
            if n.startswith(c + "_"):
                return c
        return n.replace("missingindicator_", "FALTA_")

    return imp.groupby(imp.index.map(original)).sum().sort_values(ascending=False)


paquete = cargar_modelo()
pronostico = leer("pronostico_siguiente_mes.csv", ["PERIODO_OBJ"])
test = leer("predicciones_test.csv", ["PERIODO_OBJ"])
m_cv = leer("metricas_cv.csv")
m_mes = leer("metricas_mes_cv.csv")
m_base = leer("metricas_baselines_cv.csv")
m_test = leer("metricas_test.csv")
m_nivel = leer("metricas_test_por_nivel.csv")

if paquete is None or pronostico is None:
    st.error(
        f"No encuentro los archivos del notebook en `{CARPETA}`. "
        "Copia la carpeta `salidas_hito2/` junto a `app.py` (ver README / instrucciones)."
    )
    st.stop()

MAE_TEST = float(m_test.iloc[-1]["MAE"]) if m_test is not None else float("nan")

# ----------------------------------------------------------------------------- navegación
st.sidebar.title("🏨 TNOH t+1")
pagina = st.sidebar.radio(
    "Sección",
    ["1. Contexto", "2. Exploración", "3. Modelos y métricas", "4. Predicción", "5. Análisis de resultados"],
)
st.sidebar.caption("SI709 Business Predictive Analytics · Grupo 5")

# ----------------------------------------------------------------------------- 1. contexto
if pagina.startswith("1"):
    st.title("Predicción del % de ocupación de habitaciones del mes siguiente")
    st.markdown(
        """
**Problema.** Con la información disponible al cierre del mes *t* se predice el **TNOH** (tasa neta de
ocupación de habitaciones, %) del mes *t+1* para cada **segmento hotelero**
(departamento × clase × categoría), con datos publicados por MINCETUR (2015 – 1.er semestre 2025).

**Usuarios y decisión.** Gremios hoteleros, cadenas con presencia regional y DIRCETUR/MINCETUR que
planifican personal temporal, promociones y tarifas según la ocupación esperada del segmento.
Un hotel individual lo usa como **referencia de mercado**, no como predicción de su propia ocupación.

**Modelo.** XGBoost con rezagos (t, t-1, t-2, mismo mes del año anterior), indicador COVID y
codificación del mes; validado con CV temporal de ventana expansiva y comparado contra dos baselines.
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Segmentos con pronóstico", f"{len(pronostico):,}")
    c2.metric("Mes pronosticado", pronostico["PERIODO_OBJ"].iloc[0].strftime("%Y-%m"))
    c3.metric("Error medio en TEST (MAE)", f"±{MAE_TEST:.1f} pp")

# ----------------------------------------------------------------------------- 2. exploración
elif pagina.startswith("2"):
    st.title("Exploración de los datos")
    st.caption("Basada en los segmentos con pronóstico para el mes siguiente y en el periodo de TEST.")

    st.subheader("Tipos de segmento")
    st.bar_chart(pronostico["NIVEL"].value_counts())

    st.subheader("TNOH del último mes observado por departamento (totales)")
    tot = pronostico[pronostico["NIVEL"] == "TOTAL DEPARTAMENTO"].sort_values("TNOH_T", ascending=False)
    st.bar_chart(tot.set_index("DEPARTAMENTO")["TNOH_T"])

    st.subheader("Distribución del TNOH del último mes")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(pronostico["TNOH_T"].dropna(), bins=40, color="teal")
    ax.set_xlabel("TNOH último mes (%)")
    ax.set_ylabel("Segmentos")
    st.pyplot(fig)

    if test is not None:
        st.subheader("Serie del TEST por departamento (TNOH real)")
        depto = st.selectbox("Departamento", sorted(test["DEPARTAMENTO"].unique()), key="exp_dep")
        s = test[(test["DEPARTAMENTO"] == depto) & (test["NIVEL"] == "TOTAL DEPARTAMENTO")]
        st.line_chart(s.sort_values("PERIODO_OBJ").set_index("PERIODO_OBJ")["TNOH_REAL"])

# ----------------------------------------------------------------------------- 3. modelos
elif pagina.startswith("3"):
    st.title("Modelos y métricas")
    st.caption("Validación cruzada temporal (TRAIN): valida en 2019, 2022 y 2023.")

    if m_cv is not None:
        st.subheader("Comparación de modelos vs baselines (CV)")
        etiqueta = m_cv["Modelo"] + np.where(m_cv["Variables"] == "-", "", " (" + m_cv["Variables"].astype(str) + ")")
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.barh(etiqueta, m_cv["MAE_CV"], color=["firebrick" if "Baseline" in e else "teal" for e in etiqueta])
        ax.invert_yaxis()
        ax.set_xlabel("MAE promedio CV (puntos porcentuales)")
        st.pyplot(fig)
        st.dataframe(m_cv, use_container_width=True)
    if m_mes is not None:
        st.subheader("¿Cómo representar el mes?")
        st.dataframe(m_mes, use_container_width=True)
    if m_base is not None:
        st.subheader("Baselines")
        st.dataframe(m_base, use_container_width=True)

# ----------------------------------------------------------------------------- 4. predicción
elif pagina.startswith("4"):
    st.title("Predicción por segmento")
    c1, c2, c3 = st.columns(3)
    depto = c1.selectbox("Departamento", sorted(pronostico["DEPARTAMENTO"].unique()))
    clases = sorted(pronostico.loc[pronostico["DEPARTAMENTO"] == depto, "DESCRIPCIÓN CLASE"].unique())
    clase = c2.selectbox("Clase", clases)
    m = (pronostico["DEPARTAMENTO"] == depto) & (pronostico["DESCRIPCIÓN CLASE"] == clase)
    cats = sorted(pronostico.loc[m, "DESCRIPCIÓN CATEGORÍA"].unique())
    cat = c3.selectbox("Categoría", cats)

    fila = pronostico[
        (pronostico["DEPARTAMENTO"] == depto)
        & (pronostico["DESCRIPCIÓN CLASE"] == clase)
        & (pronostico["DESCRIPCIÓN CATEGORÍA"] == cat)
    ].copy()

    if fila.empty:
        st.warning("No hay datos del último mes para ese segmento.")
    else:
        base = float(fila["TNOH_T"].iloc[0])
        tnoh = st.slider(
            "TNOH del último mes (%) — editable para simular escenarios",
            0.0, 100.0, base, 0.1, key=f"sl_{depto}_{clase}_{cat}",
        )
        fila["TNOH_T"] = tnoh
        fila["TNOH_MEDIA3"] = fila[["TNOH_T", "TNOH_T1", "TNOH_T2"]].mean(axis=1)
        fila["TNOH_TENDENCIA"] = fila["TNOH_T"] - fila["TNOH_T1"]
        cols = paquete["cat_cols"] + paquete["num_cols"]
        pred = float(np.clip(paquete["modelo"].predict(fila[cols])[0], 0, 100))
        nivel = "ALTA" if pred >= 40 else "MEDIA" if pred >= 25 else "BAJA"

        k1, k2, k3 = st.columns(3)
        k1.metric(f"Ocupación esperada {fila['PERIODO_OBJ'].iloc[0].strftime('%Y-%m')}", f"{pred:.1f} %",
                  f"{pred - tnoh:+.1f} pp vs último mes")
        k2.metric("Demanda esperada", nivel)
        k3.metric("Error medio del modelo (TEST)", f"±{MAE_TEST:.1f} pp")
        st.caption("Rangos de demanda: ALTA ≥ 40 %, MEDIA 25–40 %, BAJA < 25 %. "
                   "Los segmentos de detalle son más volátiles que los totales por departamento.")

    st.divider()
    st.subheader("Ranking de departamentos (totales) para el mes siguiente")
    if "TNOH_PREDICHO" in pronostico.columns:
        rk = (pronostico[pronostico["NIVEL"] == "TOTAL DEPARTAMENTO"]
              [["DEPARTAMENTO", "TNOH_T", "TNOH_PREDICHO"]]
              .rename(columns={"TNOH_T": "TNOH último mes", "TNOH_PREDICHO": "TNOH predicho"})
              .sort_values("TNOH predicho", ascending=False).round(2))
        st.dataframe(rk, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------- 5. análisis
else:
    st.title("Análisis de resultados (TEST ene-2024 → jun-2025)")

    if m_test is not None:
        st.subheader("Modelo vs baselines en TEST")
        st.dataframe(m_test, use_container_width=True, hide_index=True)
    if m_nivel is not None:
        st.subheader("Error por nivel de agregación")
        st.dataframe(m_nivel, use_container_width=True, hide_index=True)

    if test is not None:
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.scatter(test["TNOH_REAL"], test["TNOH_PREDICHO"], s=4, alpha=0.3)
        ax.plot([0, 100], [0, 100], "r--")
        ax.set_xlabel("TNOH real")
        ax.set_ylabel("TNOH predicho")
        ax.set_title("Real vs predicho")
        c1.pyplot(fig)

        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.hist(test["TNOH_REAL"] - test["TNOH_PREDICHO"], bins=80, color="teal")
        ax.set_xlabel("Real − Predicho")
        ax.set_title("Residuos")
        c2.pyplot(fig)

        st.subheader("Real vs predicho por departamento (totales)")
        depto = st.selectbox("Departamento", sorted(test["DEPARTAMENTO"].unique()), key="an_dep")
        s = (test[(test["DEPARTAMENTO"] == depto) & (test["NIVEL"] == "TOTAL DEPARTAMENTO")]
             .sort_values("PERIODO_OBJ").set_index("PERIODO_OBJ"))
        st.line_chart(s[["TNOH_REAL", "TNOH_PREDICHO", "TNOH_MES_ANTERIOR"]]
                      .rename(columns={"TNOH_MES_ANTERIOR": "Último valor (baseline)"}))

    st.subheader("Importancia de variables (XGBoost final)")
    imp = importancia(paquete).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", color="teal", ax=ax)
    st.pyplot(fig)

    st.markdown(
        "**Limitaciones:** no incluye variables externas (feriados, eventos, clima, reservas, conectividad aérea); "
        "reacciona con retraso a caídas bruscas; supone disponibilidad oportuna de los datos del mes *t*."
    )
