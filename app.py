"""Terminal interactiva de análisis técnico y backtesting (Streamlit).

Ejecutar localmente:  streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.backtester import FORMATO_METRICAS, evaluar, operaciones
from src.config import (COMISION_DEFAULT, PARAMS_DEFAULT, RUTA_HISTORICO, RUTA_LOG_CSV, RUTA_SCAN_JSON,
                        SLIPPAGE_DEFAULT, TICKERS_BASE, WARMUP_SESIONES, moneda, periodos_por_anio)
from src.data import descargar_yfinance, inicio_con_calentamiento, leer_historico
from src.indicators import calcular_indicadores
from src.strategies import (ESTRATEGIAS, NOMBRES_SISTEMAS, REGIMENES, S2_REVERSION, S2_TENDENCIA,
                            calcular_sistema, describir, mandato_global)

st.set_page_config(page_title="Terminal de Indicadores Técnicos", page_icon="📈", layout="wide")

# Estilo propio (inyección de CSS): métricas en tarjetas y pestañas más legibles.
st.markdown("""
<style>
div[data-testid="stMetric"] {
    background-color: #ffffff; border: 1px solid #e3e7ee; border-radius: 10px;
    padding: 10px 12px; box-shadow: 0 1px 3px rgba(16, 24, 40, 0.06);
}
div[data-testid="stMetricLabel"] p {font-size: 0.9rem; color: #5b6472;}
div[data-testid="stMetricValue"] {color: #1a4f8f; font-weight: 700; font-size: 1.45rem;}
div[data-testid="stMetricDelta"] {font-size: 0.8rem;}
div[data-testid="stMetricValue"] > div, div[data-testid="stMetricDelta"] > div {
    white-space: normal; overflow: visible; text-overflow: clip;
}
button[data-baseweb="tab"] p {font-size: 1.02rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

ICONO_MANDATO = {"COMPRAR": "🟢", "MANTENER": "🟢", "VENDER": "🔴", "ESPERAR": "⚪"}

COL = dict(azul="#257de0", naranja="#f47230", aqua="#00b894", amarillo="#f2a600", magenta="#ee7fac",
           verde="#008a17", violeta="#6a4ce2", rojo="#ec4647", tinta="#191919", gris="#8a8a8a", claro="#c2c2c2")
SERIES = [COL["azul"], COL["naranja"], COL["aqua"], COL["amarillo"], COL["magenta"], COL["verde"],
          COL["violeta"], COL["rojo"]]
HORIZONTES = {"6 meses": 0.5, "1 año": 1, "2 años": 2, "3 años": 3, "5 años": 5}


# ----------------------------------------------------------------------------------
# Datos (con caché)
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cargar_historico() -> dict:
    return leer_historico() if RUTA_HISTORICO.exists() else {}


@st.cache_data(ttl=3600, show_spinner="Descargando precios de Yahoo Finance…")
def cargar_precios(ticker: str, inicio: date, fin: date):
    """Descarga en línea; si falla, usa el histórico del repositorio (modo sin conexión)."""
    error = ""
    try:
        df = descargar_yfinance(ticker, inicio=inicio, fin=fin)
        if len(df) > 0:
            return df, "Yahoo Finance (en línea, caché de 1 hora)"
        error = "la descarga regresó 0 filas"
    except Exception as e:
        error = str(e)
    hist = cargar_historico()
    if ticker in hist:
        return hist[ticker], f"Histórico del repositorio (sin conexión: {error})"
    return pd.DataFrame(), error


@st.cache_data(ttl=900, show_spinner=False)
def leer_escaneo():
    """Lee lo que dejó el escáner de GitHub Actions en data/ (se refresca cada 15 minutos)."""
    scan = json.loads(RUTA_SCAN_JSON.read_text(encoding="utf-8")) if RUTA_SCAN_JSON.exists() else None
    log = pd.read_csv(RUTA_LOG_CSV) if RUTA_LOG_CSV.exists() else pd.DataFrame()
    return scan, log


def nombre(clave: str) -> str:
    if clave in NOMBRES_SISTEMAS:
        return NOMBRES_SISTEMAS[clave]
    return f"{clave} · {describir(clave)[:60]}"


# ----------------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuración")
opcion = st.sidebar.selectbox("Activo", TICKERS_BASE + ["Otro (escribir ticker)"], index=0)
if opcion.startswith("Otro"):
    ticker = st.sidebar.text_input("Ticker de Yahoo Finance", value="WALMEX.MX",
                                   help="Emisoras de la BMV con sufijo .MX (WALMEX.MX, GFNORTEO.MX), "
                                        "ETFs (QQQ, NAFTRAC.MX) o criptoactivos (ETH-USD).").strip().upper()
else:
    ticker = opcion
horizonte = st.sidebar.selectbox("Horizonte de análisis", list(HORIZONTES), index=3)

with st.sidebar.expander("Medias móviles y MACD"):
    media_rapida = st.number_input("Media rápida (SMA/EMA)", 5, 100, PARAMS_DEFAULT["media_rapida"])
    media_lenta = st.number_input("Media lenta (SMA/EMA)", 10, 250, PARAMS_DEFAULT["media_lenta"])
    macd_rapida = st.number_input("MACD: EMA rápida", 3, 50, PARAMS_DEFAULT["macd_rapida"])
    macd_lenta = st.number_input("MACD: EMA lenta", 10, 100, PARAMS_DEFAULT["macd_lenta"])
    macd_senal = st.number_input("MACD: señal", 3, 30, PARAMS_DEFAULT["macd_senal"])
with st.sidebar.expander("RSI y Estocástico"):
    rsi_n = st.number_input("RSI: periodos", 2, 50, PARAMS_DEFAULT["rsi_n"])
    rsi_sc, rsi_sv = st.slider("RSI: sobreventa / sobrecompra", 5, 95,
                               (PARAMS_DEFAULT["rsi_sobreventa"], PARAMS_DEFAULT["rsi_sobrecompra"]))
    est_n = st.number_input("Estocástico: %K periodos", 3, 50, PARAMS_DEFAULT["est_n"])
    est_d = st.number_input("Estocástico: %D suavizado", 1, 10, PARAMS_DEFAULT["est_d"])
    est_sv, est_sc = st.slider("Estocástico: sobreventa / sobrecompra", 5, 95,
                               (PARAMS_DEFAULT["est_sobreventa"], PARAMS_DEFAULT["est_sobrecompra"]))
with st.sidebar.expander("Bollinger, ADX, SAR y OBV"):
    bb_n = st.number_input("Bollinger: periodos", 5, 100, PARAMS_DEFAULT["bb_n"])
    bb_k = st.number_input("Bollinger: k (desviaciones)", 0.5, 4.0, PARAMS_DEFAULT["bb_k"], step=0.25)
    adx_n = st.number_input("ADX: periodos", 5, 50, PARAMS_DEFAULT["adx_n"])
    adx_umbral = st.number_input("ADX: umbral de tendencia", 10, 50, PARAMS_DEFAULT["adx_umbral"])
    sar_paso = st.number_input("SAR: paso del AF", 0.005, 0.1, PARAMS_DEFAULT["sar_paso"], step=0.005, format="%.3f")
    sar_max = st.number_input("SAR: AF máximo", 0.05, 0.5, PARAMS_DEFAULT["sar_max"], step=0.01, format="%.2f")
    obv_sma = st.number_input("OBV: SMA", 5, 100, PARAMS_DEFAULT["obv_sma"])

st.sidebar.markdown("**Backtesting**")
comision = st.sidebar.number_input("Comisión por operación (%)", 0.0, 2.0, COMISION_DEFAULT * 100, step=0.05) / 100
slippage = st.sidebar.number_input("Slippage por operación (%)", 0.0, 2.0, SLIPPAGE_DEFAULT * 100, step=0.05) / 100
opciones_bt = ["S1", "S2", "R", "C1", "C2", "C3"] + [e.clave for e in ESTRATEGIAS]
seleccion = st.sidebar.multiselect("Estrategias a comparar contra Buy & Hold", opciones_bt,
                                   default=["S2", "S1", "MM4"], format_func=nombre)

p = dict(PARAMS_DEFAULT, media_rapida=int(media_rapida), media_lenta=int(media_lenta), macd_rapida=int(macd_rapida),
         macd_lenta=int(macd_lenta), macd_senal=int(macd_senal), rsi_n=int(rsi_n), rsi_sobreventa=int(rsi_sc),
         rsi_sobrecompra=int(rsi_sv), est_n=int(est_n), est_d=int(est_d), est_sobreventa=int(est_sv),
         est_sobrecompra=int(est_sc), bb_n=int(bb_n), bb_k=float(bb_k), adx_n=int(adx_n), adx_umbral=int(adx_umbral),
         sar_paso=float(sar_paso), sar_max=float(sar_max), obv_sma=int(obv_sma))

# ----------------------------------------------------------------------------------
# Carga y cálculo
# ----------------------------------------------------------------------------------
hoy = date.today()
anios = HORIZONTES[horizonte]
inicio_vista = pd.Timestamp(hoy) - pd.DateOffset(days=int(365.25 * anios))
inicio_descarga = inicio_con_calentamiento(inicio_vista, WARMUP_SESIONES).date()
df, fuente = cargar_precios(ticker, inicio_descarga, hoy)

st.title("📈 Terminal de Indicadores Técnicos y Backtesting")
if df.empty:
    st.error(f"No se pudieron obtener datos para **{ticker}**. Detalle: {fuente}. "
             "Revisa que el ticker exista en Yahoo Finance (p. ej. WALMEX.MX, QQQ, ETH-USD).")
    st.stop()

# La ventana de análisis se ancla en el último dato disponible (en línea o sin conexión)
fin_vista = df.index[-1]
inicio_vista = fin_vista - pd.DateOffset(days=int(365.25 * anios))
if p["media_lenta"] <= p["media_rapida"] or p["macd_lenta"] <= p["macd_rapida"]:
    st.warning("La media lenta debe ser mayor que la rápida (también en el MACD). Ajusta la barra lateral.")
    st.stop()
d_full = calcular_indicadores(df, p)
calentamiento = int((d_full.index < inicio_vista).sum())
d = d_full.loc[inicio_vista:]
if len(d) < 30:
    st.error("Hay muy pocas sesiones en la ventana elegida. Prueba con un horizonte mayor.")
    st.stop()
mon, A = moneda(ticker), periodos_por_anio(ticker)
mg = mandato_global(d_full, p).loc[inicio_vista:]

st.caption(f"**{ticker}** · precios en **{mon}** · del {d.index[0]:%d/%m/%Y} al {d.index[-1]:%d/%m/%Y} "
           f"({len(d)} sesiones) · calentamiento previo: {calentamiento} sesiones · fuente: {fuente}")
if calentamiento < 100:
    st.warning("El historial previo es corto: los primeros valores de EMA, RSI y ADX pueden no estar estabilizados.")

u = d.iloc[-1]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Último cierre", f"{u['Close']:,.2f} {mon}", f"{d['Close'].iloc[-1] / d['Close'].iloc[0] - 1:+.1%} en el horizonte")
k2.metric("RSI", f"{u['RSI']:.1f}")
k3.metric(f"ADX ({'con tendencia' if u['ADX'] >= p['adx_umbral'] else 'lateral'})", f"{u['ADX']:.1f}")
k4.metric("Señal MACD", "Alcista" if u["MACD"] > u["MACD_Senal"] else "Bajista",
          help=f"MACD {u['MACD']:.3f} contra su línea de señal {u['MACD_Senal']:.3f}")
k5.metric("Mandato Global Sugerido", f"{ICONO_MANDATO.get(mg['Mandato'].iloc[-1], '')} {mg['Mandato'].iloc[-1]}")
st.caption(f"Régimen: **{mg['Regimen'].iloc[-1]}** · módulo activo: **{mg['Modulo'].iloc[-1]}** · "
           f"consenso ortogonal (contexto): **{int(mg['Puntaje'].iloc[-1]):+d}** de ±3")

tab1, tab2, tab3 = st.tabs(["📊 Análisis Gráfico", "🧮 Desglose Técnico", "🧪 Evaluación y Backtesting"])

# ----------------------------------------------------------------------------------
# Pestaña 1: Análisis gráfico
# ----------------------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns([3, 2])
    paneles = c1.multiselect("Paneles inferiores", ["MACD", "RSI", "Estocástico", "ADX / DMI", "OBV"],
                             default=["MACD", "RSI", "ADX / DMI"])
    capas = c2.multiselect("Capas sobre el precio", ["Medias", "Bollinger", "SAR"], default=["Medias", "Bollinger"])
    filas = 1 + len(paneles)
    alturas = [0.5] + [0.5 / max(len(paneles), 1)] * len(paneles) if paneles else [1.0]
    fig = make_subplots(rows=filas, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=alturas,
                        subplot_titles=[f"{ticker} ({mon})"] + paneles)
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 name="Precio", increasing_line_color=COL["aqua"],
                                 decreasing_line_color=COL["rojo"]), row=1, col=1)
    if "Bollinger" in capas:
        fig.add_trace(go.Scatter(x=d.index, y=d["BB_UB"], line=dict(color=COL["azul"], width=1),
                                 name=f"Banda sup. ({p['bb_n']}, {p['bb_k']})"), row=1, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["BB_LB"], line=dict(color=COL["azul"], width=1), fill="tonexty",
                                 fillcolor="rgba(37,125,224,0.08)", name="Banda inf."), row=1, col=1)
    if "Medias" in capas:
        fig.add_trace(go.Scatter(x=d.index, y=d["EMA_rapida"], line=dict(color=COL["naranja"], width=1.5),
                                 name=f"EMA {p['media_rapida']}"), row=1, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["EMA_lenta"], line=dict(color=COL["violeta"], width=1.5),
                                 name=f"EMA {p['media_lenta']}"), row=1, col=1)
    if "SAR" in capas:
        alc = d["SAR_Tend"] == 1
        fig.add_trace(go.Scatter(x=d.index[alc], y=d["SAR"][alc], mode="markers", marker=dict(size=3, color=COL["azul"]),
                                 name="SAR alcista"), row=1, col=1)
        fig.add_trace(go.Scatter(x=d.index[~alc], y=d["SAR"][~alc], mode="markers",
                                 marker=dict(size=3, color=COL["magenta"]), name="SAR bajista"), row=1, col=1)
    for i, panel in enumerate(paneles, start=2):
        if panel == "MACD":
            fig.add_trace(go.Bar(x=d.index, y=d["MACD_Hist"], name="Histograma",
                                 marker_color=np.where(d["MACD_Hist"] >= 0, COL["aqua"], COL["rojo"])), row=i, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], line=dict(color=COL["azul"], width=1.3), name="MACD"), row=i, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["MACD_Senal"], line=dict(color=COL["naranja"], width=1.3),
                                     name="Señal"), row=i, col=1)
        elif panel == "RSI":
            fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], line=dict(color=COL["violeta"], width=1.4), name="RSI"), row=i, col=1)
            for nivel in (p["rsi_sobreventa"], 50, p["rsi_sobrecompra"]):
                fig.add_hline(y=nivel, line=dict(color=COL["claro"], width=1), row=i, col=1)
        elif panel == "Estocástico":
            fig.add_trace(go.Scatter(x=d.index, y=d["%K"], line=dict(color=COL["azul"], width=1.2), name="%K"), row=i, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["%D"], line=dict(color=COL["naranja"], width=1.2), name="%D"), row=i, col=1)
            for nivel in (p["est_sobreventa"], p["est_sobrecompra"]):
                fig.add_hline(y=nivel, line=dict(color=COL["claro"], width=1), row=i, col=1)
        elif panel == "ADX / DMI":
            fig.add_trace(go.Scatter(x=d.index, y=d["ADX"], line=dict(color=COL["tinta"], width=2), name="ADX"), row=i, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["+DI"], line=dict(color=COL["aqua"], width=1.1), name="+DI"), row=i, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["-DI"], line=dict(color=COL["rojo"], width=1.1), name="−DI"), row=i, col=1)
            fig.add_hline(y=p["adx_umbral"], line=dict(color=COL["gris"], width=1), row=i, col=1)
        elif panel == "OBV":
            fig.add_trace(go.Scatter(x=d.index, y=d["OBV"], line=dict(color=COL["violeta"], width=1.3), name="OBV"), row=i, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["OBV_SMA"], line=dict(color=COL["naranja"], width=1.1),
                                     name=f"SMA {p['obv_sma']} del OBV"), row=i, col=1)
    fig.update_layout(height=430 + 170 * len(paneles), xaxis_rangeslider_visible=False, hovermode="x unified",
                      margin=dict(l=10, r=10, t=40, b=10), template="plotly_white",
                      legend=dict(orientation="h", yanchor="top", y=-0.04, x=0))
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Régimen de mercado en el horizonte (según el ADX)**")
    reg = mg["Regimen"].value_counts(normalize=True).reindex(REGIMENES).fillna(0)
    cols = st.columns(3)
    for col, (nombre_reg, frac) in zip(cols, reg.items()):
        col.metric(nombre_reg, f"{frac:.0%} de los días")

# ----------------------------------------------------------------------------------
# Pestaña 2: Desglose técnico
# ----------------------------------------------------------------------------------
with tab2:
    st.subheader("Lectura actual por familia de indicadores")

    def lectura(cond, si, no):
        return si if cond else no

    COMPRA, VENTA, NEUTRAL = "🟢 COMPRA", "🔴 VENTA", "⚪ NEUTRAL"

    def por_zonas(valor, sobreventa, sobrecompra):
        """Lectura clásica de un oscilador: sobreventa = compra, sobrecompra = venta, zona media = neutral."""
        return COMPRA if valor < sobreventa else VENTA if valor > sobrecompra else NEUTRAL

    senal_adx = NEUTRAL if u["ADX"] < p["adx_umbral"] else (COMPRA if u["+DI"] > u["-DI"] else VENTA)

    tabla = pd.DataFrame([
        ["Tendencia", f"EMA {p['media_rapida']} vs EMA {p['media_lenta']}",
         f"{u['EMA_rapida']:,.2f} vs {u['EMA_lenta']:,.2f}",
         lectura(u["EMA_rapida"] > u["EMA_lenta"], "Rápida arriba: sesgo alcista", "Rápida abajo: sesgo bajista"),
         lectura(u["EMA_rapida"] > u["EMA_lenta"], COMPRA, VENTA), f"{int(mg['Tendencia'].iloc[-1]):+d}"],
        ["Tendencia", "MACD vs señal", f"{u['MACD']:.3f} vs {u['MACD_Senal']:.3f}",
         lectura(u["MACD"] > u["MACD_Senal"], "Impulso acelerando", "Impulso frenando"),
         lectura(u["MACD"] > u["MACD_Senal"], COMPRA, VENTA), "—"],
        ["Tendencia", "Parabolic SAR", f"{u['SAR']:,.2f} (AF {u['SAR_AF']:.2f})",
         lectura(u["SAR_Tend"] == 1, "SAR abajo del precio: soporte dinámico", "SAR arriba del precio: resistencia"),
         lectura(u["SAR_Tend"] == 1, COMPRA, VENTA), "—"],
        ["Fuerza", "ADX / +DI / −DI", f"{u['ADX']:.1f} / {u['+DI']:.1f} / {u['-DI']:.1f}",
         lectura(u["ADX"] >= p["adx_umbral"], "Hay tendencia: favorece seguidores de tendencia",
                 "Sin tendencia: favorece osciladores"), senal_adx, "—"],
        ["Momentum", f"RSI ({p['rsi_n']})", f"{u['RSI']:.1f}",
         "Sobrecompra" if u["RSI"] > p["rsi_sobrecompra"] else "Sobreventa" if u["RSI"] < p["rsi_sobreventa"]
         else lectura(u["RSI"] > 50, "Dominan compradores (> 50)", "Dominan vendedores (< 50)"),
         por_zonas(u["RSI"], p["rsi_sobreventa"], p["rsi_sobrecompra"]), f"{int(mg['Momentum'].iloc[-1]):+d}"],
        ["Momentum", f"Estocástico %K / %D ({p['est_n']}, {p['est_d']})", f"{u['%K']:.1f} / {u['%D']:.1f}",
         "Zona alta" if u["%K"] > p["est_sobrecompra"] else "Zona baja" if u["%K"] < p["est_sobreventa"] else "Zona media",
         por_zonas(u["%K"], p["est_sobreventa"], p["est_sobrecompra"]), "—"],
        ["Volatilidad", f"Bollinger %B y ancho ({p['bb_n']}, {p['bb_k']})", f"%B {u['BB_%B']:.2f} · ancho {u['BB_Ancho']:.3f}",
         ("Squeeze activo; " if u["BB_Squeeze"] else "") +
         ("Arriba de la banda superior" if u["BB_%B"] > 1 else "Abajo de la banda inferior" if u["BB_%B"] < 0
          else "Dentro del canal"), por_zonas(u["BB_%B"], 0, 1), "—"],
        ["Volumen", f"OBV vs SMA {p['obv_sma']}", lectura(u["OBV"] > u["OBV_SMA"], "OBV arriba", "OBV abajo"),
         lectura(u["OBV"] > u["OBV_SMA"], "Acumulación", "Distribución"),
         lectura(u["OBV"] > u["OBV_SMA"], COMPRA, VENTA), f"{int(mg['Volumen'].iloc[-1]):+d}"],
    ], columns=["Familia", "Indicador", "Valor actual", "Lectura", "Señal individual", "Voto en el consenso"])
    st.dataframe(tabla, hide_index=True, width="stretch")
    st.caption("Señal individual: lectura clásica de cada indicador por separado (los de tendencia por su dirección; "
               "RSI, Estocástico y Bollinger por sus zonas extremas; el ADX solo da señal cuando hay tendencia). "
               "El Mandato Global no es la suma de estas señales: sigue la regla jerárquica descrita abajo.")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Mandato Global Sugerido")
        ult = mg.iloc[-1]
        st.markdown(f"### {ult['Mandato']}")
        st.markdown(f"Régimen: **{ult['Regimen']}** → módulo activo: **{ult['Modulo']}** → posición "
                    f"**{'comprado' if ult['Posicion'] == 1 else 'en efectivo'}**.")
        st.markdown(f"Consenso ortogonal (contexto): tendencia **{int(ult['Tendencia']):+d}**, momentum "
                    f"**{int(ult['Momentum']):+d}**, volumen **{int(ult['Volumen']):+d}** → puntaje "
                    f"**{int(ult['Puntaje']):+d}** (es la regla del sistema S1).")
        if ult["Alertas"]:
            st.info(f"Alertas de contexto: {ult['Alertas']}")
        with st.expander("Regla exacta del mandato"):
            st.markdown(
                f"1. **Régimen (ADX/DMI):** si ADX ≥ {p['adx_umbral']} y −DI ≥ +DI (tendencia bajista fuerte) se activa "
                f"el módulo de reversión **{S2_REVERSION}** ({describir(S2_REVERSION, p)}); en cualquier otro caso, el "
                f"módulo de tendencia **{S2_TENDENCIA}** ({describir(S2_TENDENCIA, p)}).\n"
                "2. **Posición:** se toma la posición (0 o 1) del módulo activo ese día.\n"
                "3. **Mandato:** de efectivo a comprado = COMPRAR; comprado y sigue = MANTENER; de comprado a efectivo = "
                "VENDER; en efectivo y sigue = ESPERAR.\n\n"
                "El consenso ortogonal y las alertas son contexto: no cambian el mandato. El mandato coincide exactamente "
                "con la posición del sistema S2 que se evalúa en la pestaña de backtesting.")
    with c2:
        st.subheader("Últimos 15 días")
        hist = mg[["Regimen", "Modulo", "Posicion", "Mandato", "Puntaje"]].tail(15).iloc[::-1]
        hist.index = hist.index.strftime("%Y-%m-%d")
        st.dataframe(hist, width="stretch")

    st.divider()
    st.subheader("Escáner programado (GitHub Actions)")
    scan, log = leer_escaneo()
    if scan:
        st.caption(f"Última ejecución: {scan['generado_utc']} (UTC) · parámetros por defecto · "
                   f"fuente: data/latest_market_scan.json")
        df_scan = pd.DataFrame(scan["activos"])
        cols_scan = ["activo", "moneda", "fecha_dato", "cierre", "regimen", "modulo", "rsi", "adx", "pct_b", "puntaje",
                     "mandato", "alertas"]
        st.dataframe(df_scan[[c for c in cols_scan if c in df_scan.columns]], hide_index=True, width="stretch")
        if scan.get("errores"):
            st.warning("Activos con error en el último escaneo: " + ", ".join(e["activo"] for e in scan["errores"]))
    else:
        st.info("Todavía no existe data/latest_market_scan.json.")
    if not log.empty:
        activos_log = sorted(log["activo"].unique())
        elegido = st.selectbox("Historial de señales (data/signals_log.csv)", activos_log,
                               index=activos_log.index(ticker) if ticker in activos_log else 0)
        st.dataframe(log[log["activo"] == elegido].sort_values("fecha_dato", ascending=False).head(30),
                     hide_index=True, width="stretch")

# ----------------------------------------------------------------------------------
# Pestaña 3: Evaluación y backtesting
# ----------------------------------------------------------------------------------
with tab3:
    st.subheader(f"Backtesting de {ticker} en {mon}: {d.index[0]:%d/%m/%Y} a {d.index[-1]:%d/%m/%Y}")
    st.caption(f"Solo posiciones largas. La decisión del cierre de t gana el rendimiento de t+1 (shift(1)). "
               f"Costo por cambio de posición: comisión {comision:.2%} + slippage {slippage:.2%}. "
               f"Anualización con {A} periodos por año y tasa libre de riesgo igual a 0.")
    claves = ["B&H"] + [c for c in seleccion if c != "B&H"]
    posiciones = {c: calcular_sistema(c, d_full, p) for c in claves}
    bts, met = evaluar(d_full, posiciones, inicio=d.index[0], fin=d.index[-1], comision=comision,
                       slippage=slippage, periodos_anio=A)
    met.index = [nombre(c) for c in met.index]

    b = met.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Retorno total B&H", f"{b['Retorno total']:+.1%}")
    k2.metric("Volatilidad anual B&H", f"{b['Volatilidad anual']:.1%}")
    k3.metric("Caída máxima B&H", f"{b['Caída máxima']:.1%}")
    k4.metric("Sharpe B&H", f"{b['Sharpe']:.2f}")

    vista = met.copy()
    for col, fmt in FORMATO_METRICAS.items():
        vista[col] = vista[col].map(lambda v, f=fmt: "—" if pd.isna(v) else f.format(v))
    st.dataframe(vista, width="stretch")

    elegida = st.selectbox("Estrategia a detallar (señales y operaciones)", claves[1:] or ["B&H"], format_func=nombre)
    pos_bt = bts[elegida]["posicion"]
    previa = pos_bt.shift(1).fillna(0)
    compras = pos_bt.index[(pos_bt == 1) & (previa == 0)]
    ventas = pos_bt.index[(pos_bt == 0) & (previa == 1)]
    fig_s = go.Figure()
    fig_s.add_trace(go.Scatter(x=d.index, y=d["Close"], line=dict(color=COL["tinta"], width=1.3), name="Cierre"))
    fig_s.add_trace(go.Scatter(x=compras, y=d.loc[compras, "Close"], mode="markers", name="Compra",
                               marker=dict(symbol="triangle-up", size=12, color=COL["verde"],
                                           line=dict(color="white", width=1))))
    fig_s.add_trace(go.Scatter(x=ventas, y=d.loc[ventas, "Close"], mode="markers", name="Venta",
                               marker=dict(symbol="triangle-down", size=12, color=COL["rojo"],
                                           line=dict(color="white", width=1))))
    fig_s.update_layout(title=f"Precio y señales de trading · {nombre(elegida)}", height=380, template="plotly_white",
                        hovermode="x unified", margin=dict(l=10, r=10, t=50, b=10),
                        legend=dict(orientation="h", y=-0.15), yaxis_title=mon)
    st.plotly_chart(fig_s, width="stretch")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.62, 0.38],
                        subplot_titles=[f"Capital acumulado (1 {mon} invertido)", "Caída desde el máximo (%)"])
    for i, (c, bt) in enumerate(bts.items()):
        color = COL["gris"] if c == "B&H" else SERIES[(i - 1) % len(SERIES)]
        ancho = 2.6 if c == "B&H" else 1.6
        fig.add_trace(go.Scatter(x=bt.index, y=bt["capital"], line=dict(color=color, width=ancho), name=nombre(c),
                                 legendgroup=c), row=1, col=1)
        dd = (bt["capital"] / bt["capital"].cummax() - 1) * 100
        fig.add_trace(go.Scatter(x=bt.index, y=dd, line=dict(color=color, width=1.2), name=nombre(c),
                                 legendgroup=c, showlegend=False), row=2, col=1)
    fig.update_layout(height=620, hovermode="x unified", template="plotly_white",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Reglas de las estrategias seleccionadas**")
    st.table(pd.DataFrame({"Estrategia": [nombre(c).split(" · ")[0] for c in claves],
                           "Regla exacta (src/strategies.py)": [describir(c, p) for c in claves]}).set_index("Estrategia"))
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Lectura rápida contra Buy & Hold**")
        for c in claves[1:]:
            fila = met.loc[nombre(c)]
            st.markdown(f"- **{nombre(c).split(' · ')[0]}**: retorno {fila['Retorno total']:+.1%} "
                        f"({fila['Retorno total'] - b['Retorno total']:+.1%} vs B&H), caída máx. "
                        f"{fila['Caída máxima']:.1%} ({(fila['Caída máxima'] - b['Caída máxima']) * 100:+.1f} pp), "
                        f"Sharpe {fila['Sharpe']:.2f}.")
    with c2:
        st.markdown(f"**Operaciones de {nombre(elegida).split(' · ')[0]}**")
        ops = operaciones(bts[elegida])
        if len(ops):
            ops["Rendimiento"] = ops["Rendimiento"].map(lambda v: f"{v:+.2%}")
            ops["Entrada"] = pd.to_datetime(ops["Entrada"]).dt.strftime("%Y-%m-%d")
            ops["Salida"] = ops["Salida"].map(lambda s: s if isinstance(s, str) else s.strftime("%Y-%m-%d"))
            st.dataframe(ops, hide_index=True, width="stretch", height=300)
        else:
            st.info("La estrategia no abrió ninguna operación en este horizonte.")
    st.download_button("Descargar métricas (CSV)", met.to_csv().encode("utf-8"),
                       file_name=f"metricas_{ticker}.csv", mime="text/csv")
    st.caption("Resultados históricos simulados con fines académicos. No constituyen una recomendación de inversión.")
