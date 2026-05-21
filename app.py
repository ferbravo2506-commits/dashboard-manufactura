# Dashboard Streamlit FULL Profesional — Manufactura Bajío
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller
import os

# =========================================================
# CONFIG
# =========================================================

st.set_page_config(
    page_title="Dashboard Manufacturero Bajío",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# ESTILO
# =========================================================

st.markdown("""
<style>
.main {
    background-color: #F5F7FA;
}
[data-testid="metric-container"] {
    background-color: white;
    border-radius: 10px;
    padding: 15px;
    box-shadow: 0px 0px 8px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# CARGA
# =========================================================

ruta = os.path.join(
    os.path.dirname(__file__),
    "Base de datos.csv"
)

df = pd.read_csv(ruta)

# =========================================================
# LIMPIEZA
# =========================================================

cols = [
    "Personal ocupado total ",
    "Remuneraciones pagadas ",
    "INPC (mensual)"
]

for c in cols:

    df[c] = (
        df[c]
        .astype(str)
        .str.replace(",", "")
        .str.strip()
    )

    df[c] = pd.to_numeric(
        df[c], errors="coerce")

# =========================================================
# FECHAS
# =========================================================

months_es = {
    'Ene':1,'Feb':2,'Mar':3,'Abr':4,
    'May':5,'Jun':6,'Jul':7,'Ago':8,
    'Sep':9,'Oct':10,'Nov':11,'Dic':12
}

def parse_fecha(s):

    m, y = s.split()

    return pd.Timestamp(
        year=int(y),
        month=months_es[m],
        day=1
    )


df["fecha"] = df["Fecha"].apply(parse_fecha)

# =========================================================
# VARIABLES
# =========================================================


df["salario_nominal"] = (
    df["Remuneraciones pagadas "] /
    df["Personal ocupado total "]
)


df["salario_real"] = (
    df["salario_nominal"] /
    df["INPC (mensual)"]
) * 100


df["ln_salario_real"] = np.log(df["salario_real"])

df["ln_personal"] = np.log(df["Personal ocupado total "])

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("⚙️ Controles")

entidades = [
    "San Luis Potosi",
    "Aguascalientes",
    "Queretaro",
    "Guanajuato"
]

entidad = st.sidebar.selectbox(
    "Entidad principal",
    entidades
)

comparar = st.sidebar.multiselect(
    "Comparar estados",
    entidades,
    default=["San Luis Potosi", "Guanajuato"]
)

# =========================================================
# FILTRADO
# =========================================================

base = df[df["Entidad"] == entidad].copy()
base = base.sort_values("fecha")

base["crecimiento"] = (
    base["Personal ocupado total "]
    .pct_change(12)
) * 100

base["tendencia"] = np.arange(len(base))

# =========================================================
# TITULO
# =========================================================

st.title("📊 Dashboard Manufacturero del Bajío")

st.markdown("""
### Crecimiento industrial, empleo y salarios reales
Análisis econométrico regional manufacturero.
""")

# =========================================================
# KPIs
# =========================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "👷 Personal ocupado",
    f"{base['Personal ocupado total '].iloc[-1]:,.0f}"
)

c2.metric(
    "💰 Salario real",
    f"{base['salario_real'].iloc[-1]:.2f}"
)

c3.metric(
    "🏭 Remuneraciones",
    f"${base['Remuneraciones pagadas '].iloc[-1]:,.0f}"
)

crec = ((base['Personal ocupado total '].iloc[-1] /
base['Personal ocupado total '].iloc[0]) - 1) * 100

c4.metric(
    "📈 Crecimiento empleo",
    f"{crec:.2f}%"
)

# =========================================================
# TABS
# =========================================================


tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Dashboard Ejecutivo",
    "📐 Econometría",
    "🗺️ Comparativo Regional",
    "📋 Base de Datos"
])

# =========================================================
# TAB 1
# =========================================================

with tab1:

    fig1 = px.line(
        base,
        x="fecha",
        y="Personal ocupado total ",
        title=f"Personal ocupado — {entidad}"
    )

    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.line(
        base,
        x="fecha",
        y="salario_real",
        title=f"Salario real — {entidad}"
    )

    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.bar(
        base,
        x="fecha",
        y="crecimiento",
        title="Crecimiento anual del empleo"
    )

    st.plotly_chart(fig3, use_container_width=True)

    fig4 = px.scatter(
        base,
        x="Personal ocupado total ",
        y="salario_real",
        trendline="ols",
        title="Relación empleo-salario"
    )

    st.plotly_chart(fig4, use_container_width=True)

# =========================================================
# TAB 2
# =========================================================

with tab2:

    X = sm.add_constant(
        base[["ln_personal", "tendencia"]]
    )

    y = base["ln_salario_real"]

    modelo = sm.OLS(y, X).fit(
        cov_type='HAC',
        cov_kwds={'maxlags':4}
    )

    st.text(modelo.summary())

    beta = modelo.params["ln_personal"]
    pval = modelo.pvalues["ln_personal"]

    if pval < 0.05:

        st.success(
            f"Elasticidad empleo-salario: {beta:.2f}"
        )

    else:

        st.error(
            "Relación no significativa"
        )

    fitted = modelo.fittedvalues

    comp = pd.DataFrame({
        "fecha": base["fecha"],
        "real": np.exp(y),
        "ajustado": np.exp(fitted)
    })

    fig5 = go.Figure()

    fig5.add_trace(
        go.Scatter(
            x=comp["fecha"],
            y=comp["real"],
            name="Real"
        )
    )

    fig5.add_trace(
        go.Scatter(
            x=comp["fecha"],
            y=comp["ajustado"],
            name="Ajustado"
        )
    )

    st.plotly_chart(fig5, use_container_width=True)

    residuos = modelo.resid

    fig6 = px.line(
        x=base["fecha"],
        y=residuos,
        title="Residuos"
    )

    st.plotly_chart(fig6, use_container_width=True)

    dw = durbin_watson(residuos)
    adf = adfuller(residuos)[1]

    k1, k2, k3 = st.columns(3)

    k1.metric("R²", f"{modelo.rsquared:.3f}")
    k2.metric("Durbin-Watson", f"{dw:.3f}")
    k3.metric("ADF p-value", f"{adf:.3f}")

# =========================================================
# TAB 3
# =========================================================

with tab3:

    fig7 = go.Figure()

    for e in comparar:

        temp = df[df["Entidad"] == e]

        fig7.add_trace(
            go.Scatter(
                x=temp["fecha"],
                y=temp["salario_real"],
                name=e
            )
        )

    st.plotly_chart(fig7, use_container_width=True)

    fig8 = px.box(
        df,
        x="Entidad",
        y="salario_real",
        color="Entidad"
    )

    st.plotly_chart(fig8, use_container_width=True)

    corr = base[[
        "Personal ocupado total ",
        "Remuneraciones pagadas ",
        "INPC (mensual)",
        "salario_real"
    ]].corr()

    fig9 = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig9, use_container_width=True)

# =========================================================
# TAB 4
# =========================================================

with tab4:

    st.dataframe(base)

    csv = base.to_csv(index=False).encode('utf-8')

    st.download_button(
        "⬇️ Descargar CSV",
        csv,
        "base_filtrada.csv",
        "text/csv"
    )

st.markdown("---")

st.caption(
    "Dashboard econométrico manufacturero | INEGI + Python + Streamlit"
)




    


