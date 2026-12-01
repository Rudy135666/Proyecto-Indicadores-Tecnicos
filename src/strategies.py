"""Reglas de trading: 22 estrategias individuales, sistemas de confluencia y Mandato Global.

Codificación usada en todo el proyecto
--------------------------------------
- Señal discreta s_t ∈ {-1, 0, +1}: +1 = evento de compra, -1 = evento de venta, 0 = sin evento.
- Posición p_t ∈ {0, 1}: 1 = comprado, 0 = en efectivo (solo largos, no hay ventas en corto).

Hay dos formas de pasar de una regla a una posición:
- Estado sostenido: p_t = 1 mientras se cumpla la condición (p. ej. precio > EMA lenta).
  La señal se obtiene después como s_t = p_t - p_{t-1}.
- Evento de cruce: la regla solo marca el día del cruce (s_t = +1 o -1) y la posición
  se arrastra hacia adelante con ffill() hasta el siguiente evento contrario.

Ninguna función de este archivo desfasa la posición: el desfase de un día (shift(1))
que evita el sesgo de anticipación se aplica en un solo lugar, src/backtester.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .config import PARAMS_DEFAULT
from .indicators import cruza_abajo, cruza_arriba


# ----------------------------------------------------------------------------------
# Conversión entre señales y posiciones
# ----------------------------------------------------------------------------------
def senal_de_eventos(compra: pd.Series, venta: pd.Series) -> pd.Series:
    """Codifica eventos: +1 compra, -1 venta, 0 nada. Si coinciden el mismo día gana la venta."""
    s = pd.Series(0.0, index=compra.index)
    s[compra.fillna(False).astype(bool)] = 1.0
    s[venta.fillna(False).astype(bool)] = -1.0
    return s


def posicion_de_senal(senal: pd.Series) -> pd.Series:
    """Arrastra la última señal (ffill): después de +1 se queda comprado hasta un -1."""
    return senal.replace(0.0, np.nan).ffill().fillna(0.0).replace(-1.0, 0.0)


def posicion_de_estado(condicion: pd.Series) -> pd.Series:
    return condicion.fillna(False).astype(bool).astype(float)


def senal_de_posicion(posicion: pd.Series) -> pd.Series:
    """s_t = p_t - p_{t-1} (la primera fecha se compara contra estar en efectivo)."""
    return posicion.diff().fillna(posicion.iloc[0] if len(posicion) else 0.0)


def posicion_por_puntaje(puntaje: pd.Series, entrar: int = 3, salir: int = -1) -> pd.Series:
    """Histéresis: entra cuando el puntaje llega a `entrar`, sale cuando baja a `salir` o menos,
    y en medio conserva la posición anterior."""
    s = pd.Series(np.nan, index=puntaje.index)
    s[puntaje >= entrar] = 1.0
    s[puntaje <= salir] = 0.0
    return s.ffill().fillna(0.0)


# ----------------------------------------------------------------------------------
# Catálogo de las 22 estrategias individuales
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Estrategia:
    clave: str
    indicador: str
    tipo: str          # Tendencia, Momentum o Reversión
    modo: str          # "estado" o "evento"
    regla: str         # texto con {parámetros}; se formatea con describir()
    funcion: Callable  # estado: f(d, p) -> condición booleana; evento: f(d, p) -> (compra, venta)


def _hist_inflexion(d, p):
    h = d["MACD_Hist"]
    compra = (h < 0) & (h > h.shift(1)) & (h.shift(1) <= h.shift(2))
    venta = (h > 0) & (h < h.shift(1)) & (h.shift(1) > h.shift(2))
    return compra, venta


def _est_zona(d, p):
    k, dd = d["%K"], d["%D"]
    compra = cruza_arriba(k, dd) & (k.shift(1) < p["est_sobreventa"]) & (dd.shift(1) < p["est_sobreventa"])
    venta = cruza_abajo(k, dd) & (k.shift(1) > p["est_sobrecompra"]) & (dd.shift(1) > p["est_sobrecompra"])
    return compra, venta


ESTRATEGIAS = [
    Estrategia("MM1", "Medias móviles", "Tendencia", "estado", "Precio > SMA {media_lenta}",
               lambda d, p: d["Close"] > d["SMA_lenta"]),
    Estrategia("MM2", "Medias móviles", "Tendencia", "estado", "SMA {media_rapida} > SMA {media_lenta}",
               lambda d, p: d["SMA_rapida"] > d["SMA_lenta"]),
    Estrategia("MM3", "Medias móviles", "Tendencia", "estado", "Precio > EMA {media_lenta}",
               lambda d, p: d["Close"] > d["EMA_lenta"]),
    Estrategia("MM4", "Medias móviles", "Tendencia", "estado", "EMA {media_rapida} > EMA {media_lenta}",
               lambda d, p: d["EMA_rapida"] > d["EMA_lenta"]),
    Estrategia("MACD1", "MACD", "Momentum", "estado", "MACD > línea de señal",
               lambda d, p: d["MACD"] > d["MACD_Senal"]),
    Estrategia("MACD2", "MACD", "Tendencia", "estado", "MACD > 0 (línea cero)",
               lambda d, p: d["MACD"] > 0),
    Estrategia("MACD3", "MACD", "Reversión", "evento",
               "Compra: histograma < 0 que deja de caer; venta: histograma > 0 que deja de subir",
               _hist_inflexion),
    Estrategia("SAR1", "Parabolic SAR", "Tendencia", "estado", "SAR en modo alcista",
               lambda d, p: d["SAR_Tend"] == 1),
    Estrategia("SAR2", "Parabolic SAR", "Tendencia", "estado", "SAR alcista y precio > EMA {media_lenta}",
               lambda d, p: (d["SAR_Tend"] == 1) & (d["Close"] > d["EMA_lenta"])),
    Estrategia("ADX1", "ADX", "Tendencia", "estado", "+DI > −DI",
               lambda d, p: d["+DI"] > d["-DI"]),
    Estrategia("ADX2", "ADX", "Tendencia", "estado", "+DI > −DI y ADX > {adx_umbral}",
               lambda d, p: (d["+DI"] > d["-DI"]) & (d["ADX"] > p["adx_umbral"])),
    Estrategia("RSI1", "RSI", "Reversión", "evento",
               "Compra: RSI cruza {rsi_sobreventa} hacia arriba; venta: RSI cruza {rsi_sobrecompra} hacia abajo",
               lambda d, p: (cruza_arriba(d["RSI"], p["rsi_sobreventa"]), cruza_abajo(d["RSI"], p["rsi_sobrecompra"]))),
    Estrategia("RSI2", "RSI", "Tendencia", "estado", "RSI > 50",
               lambda d, p: d["RSI"] > 50),
    Estrategia("RSI3", "RSI", "Momentum", "estado", "RSI > su SMA {rsi_sma}",
               lambda d, p: d["RSI"] > d["RSI_SMA"]),
    Estrategia("RSI4", "RSI", "Reversión", "evento",
               "Compra: RSI cruza 20 hacia arriba; venta: RSI cruza 80 hacia abajo",
               lambda d, p: (cruza_arriba(d["RSI"], 20), cruza_abajo(d["RSI"], 80))),
    Estrategia("EST1", "Estocástico", "Reversión", "evento",
               "Compra: %K cruza {est_sobreventa} hacia arriba; venta: %K cruza {est_sobrecompra} hacia abajo",
               lambda d, p: (cruza_arriba(d["%K"], p["est_sobreventa"]), cruza_abajo(d["%K"], p["est_sobrecompra"]))),
    Estrategia("EST2", "Estocástico", "Momentum", "estado", "%K > %D",
               lambda d, p: d["%K"] > d["%D"]),
    Estrategia("EST3", "Estocástico", "Reversión", "evento",
               "Compra: %K cruza %D hacia arriba con ambos < {est_sobreventa} el día previo; "
               "venta: %K cruza %D hacia abajo con ambos > {est_sobrecompra}",
               _est_zona),
    Estrategia("BB1", "Bollinger", "Reversión", "evento",
               "Compra: cierre cruza la banda inferior hacia abajo; venta: cierre cruza la banda superior hacia arriba",
               lambda d, p: (cruza_abajo(d["Close"], d["BB_LB"]), cruza_arriba(d["Close"], d["BB_UB"]))),
    Estrategia("BB2", "Bollinger", "Tendencia", "evento",
               "Compra: cierre rompe la banda superior; venta: cierre pierde la banda central",
               lambda d, p: (cruza_arriba(d["Close"], d["BB_UB"]), cruza_abajo(d["Close"], d["BB_MB"]))),
    Estrategia("OBV1", "OBV", "Tendencia", "estado", "OBV > su SMA {obv_sma}",
               lambda d, p: d["OBV"] > d["OBV_SMA"]),
    Estrategia("OBV2", "OBV", "Tendencia", "estado", "Precio > SMA {media_rapida} y OBV > su SMA {obv_sma}",
               lambda d, p: (d["Close"] > d["SMA_rapida"]) & (d["OBV"] > d["OBV_SMA"])),
]
CATALOGO = {e.clave: e for e in ESTRATEGIAS}
INDICADORES = ["Medias móviles", "MACD", "Parabolic SAR", "ADX", "RSI", "Estocástico", "Bollinger", "OBV"]


def describir(clave: str, p: dict | None = None) -> str:
    p = {**PARAMS_DEFAULT, **(p or {})}
    if clave in CATALOGO:
        return CATALOGO[clave].regla.format(**p)
    return SISTEMAS_DESCRIPCION.get(clave, clave).format(**p)


def tabla_catalogo(p: dict | None = None) -> pd.DataFrame:
    return pd.DataFrame([{"Clave": e.clave, "Indicador": e.indicador, "Tipo": e.tipo, "Modo": e.modo,
                          "Regla": describir(e.clave, p)} for e in ESTRATEGIAS]).set_index("Clave")


def calcular_estrategia(clave: str, d: pd.DataFrame, p: dict | None = None) -> pd.DataFrame:
    """Regresa la señal discreta (-1, 0, +1) y la posición (0/1) de una estrategia individual."""
    p = {**PARAMS_DEFAULT, **(p or {})}
    e = CATALOGO[clave]
    if e.modo == "estado":
        pos = posicion_de_estado(e.funcion(d, p))
        sen = senal_de_posicion(pos)
    else:
        compra, venta = e.funcion(d, p)
        sen = senal_de_eventos(compra, venta)
        pos = posicion_de_senal(sen)
    return pd.DataFrame({"senal": sen, "posicion": pos}, index=d.index)


# ----------------------------------------------------------------------------------
# Régimen de mercado
# ----------------------------------------------------------------------------------
REGIMENES = ["Tendencia alcista", "Lateral", "Tendencia bajista"]


def clasificar_regimen(d: pd.DataFrame, umbral: float = 25) -> pd.Series:
    r = pd.Series("Lateral", index=d.index)
    r[(d["ADX"] >= umbral) & (d["+DI"] > d["-DI"])] = "Tendencia alcista"
    r[(d["ADX"] >= umbral) & (d["+DI"] <= d["-DI"])] = "Tendencia bajista"
    return r


# ----------------------------------------------------------------------------------
# Sistemas de confluencia
# ----------------------------------------------------------------------------------
# Estrategias que usa S2 en cada régimen. Se eligieron con la muestra de diseño 2020-2022
# (sección 7 del notebook) con esta regla: en días de tendencia bajista fuerte, la estrategia de
# reversión con mayor rendimiento medio anualizado en ese régimen; en el resto de los días, la
# estrategia de tendencia con mayor rendimiento medio. No se modifican con datos de 2023 en adelante.
S2_TENDENCIA = "MM4"
S2_REVERSION = "EST1"

SISTEMAS_DESCRIPCION = {
    "B&H": "Comprar el primer día y mantener",
    "C1": "Compra: MACD cruza su señal hacia arriba con precio > EMA {media_lenta} y MACD < 0; "
          "venta: MACD cruza su señal hacia abajo con precio < EMA {media_lenta} y MACD > 0",
    "C2": "Compra: cierre < banda inferior y RSI cruza {rsi_sobreventa} hacia arriba; "
          "venta: cierre > banda superior y RSI cruza {rsi_sobrecompra} hacia abajo",
    "C3": "Compra: ADX > {adx_umbral}, precio > EMA {media_lenta} y %K cruza %D hacia arriba con %K < {est_sobreventa}; "
          "venta: ADX > {adx_umbral}, precio < EMA {media_lenta} y %K cruza %D hacia abajo con %K > {est_sobrecompra}",
    "R": "Votos ±1 de RSI vs 50, %K vs 50 y MACD vs señal; entra con puntaje +3, sale con puntaje ≤ −1",
    "S1": "Votos ±1 de EMA {media_rapida} vs EMA {media_lenta}, RSI vs 50 y OBV vs su SMA {obv_sma}; "
          "entra con puntaje +3, sale con puntaje ≤ −1",
    "S2": "Si ADX ≥ {adx_umbral} y −DI ≥ +DI (tendencia bajista fuerte) sigue la posición de " + S2_REVERSION
          + "; en cualquier otro caso sigue la de " + S2_TENDENCIA,
}
NOMBRES_SISTEMAS = {
    "B&H": "Buy & Hold",
    "C1": "C1 Curso: EMA + MACD",
    "C2": "C2 Curso: Bollinger + RSI",
    "C3": "C3 Curso: EMA + ADX + Estocástico",
    "R": "R Redundante: RSI + Estocástico + MACD",
    "S1": "S1 Ortogonal: EMA + RSI + OBV",
    "S2": "S2 Por régimen (ADX)",
}


def _voto(cond: pd.Series) -> pd.Series:
    """+1 si la condición se cumple, −1 si no (incluye el periodo sin datos)."""
    return pd.Series(np.where(cond.fillna(False), 1, -1), index=cond.index)


def votos_ortogonales(d: pd.DataFrame) -> pd.DataFrame:
    v = pd.DataFrame(index=d.index)
    v["Tendencia"] = _voto(d["EMA_rapida"] > d["EMA_lenta"])
    v["Momentum"] = _voto(d["RSI"] > 50)
    v["Volumen"] = _voto(d["OBV"] > d["OBV_SMA"])
    v["Puntaje"] = v[["Tendencia", "Momentum", "Volumen"]].sum(axis=1)
    return v


def votos_redundantes(d: pd.DataFrame) -> pd.DataFrame:
    v = pd.DataFrame(index=d.index)
    v["RSI"] = _voto(d["RSI"] > 50)
    v["Estocástico"] = _voto(d["%K"] > 50)
    v["MACD"] = _voto(d["MACD"] > d["MACD_Senal"])
    v["Puntaje"] = v[["RSI", "Estocástico", "MACD"]].sum(axis=1)
    return v


def calcular_sistema(clave: str, d: pd.DataFrame, p: dict | None = None) -> pd.Series:
    """Posición (0/1) de los sistemas de confluencia."""
    p = {**PARAMS_DEFAULT, **(p or {})}
    if clave == "B&H":
        return pd.Series(1.0, index=d.index)
    if clave == "C1":
        sen = senal_de_eventos(
            cruza_arriba(d["MACD"], d["MACD_Senal"]) & (d["Close"] > d["EMA_lenta"]) & (d["MACD"] < 0),
            cruza_abajo(d["MACD"], d["MACD_Senal"]) & (d["Close"] < d["EMA_lenta"]) & (d["MACD"] > 0))
        return posicion_de_senal(sen)
    if clave == "C2":
        sen = senal_de_eventos(
            (d["Close"] < d["BB_LB"]) & cruza_arriba(d["RSI"], p["rsi_sobreventa"]),
            (d["Close"] > d["BB_UB"]) & cruza_abajo(d["RSI"], p["rsi_sobrecompra"]))
        return posicion_de_senal(sen)
    if clave == "C3":
        sen = senal_de_eventos(
            (d["ADX"] > p["adx_umbral"]) & (d["Close"] > d["EMA_lenta"]) & cruza_arriba(d["%K"], d["%D"])
            & (d["%K"] < p["est_sobreventa"]),
            (d["ADX"] > p["adx_umbral"]) & (d["Close"] < d["EMA_lenta"]) & cruza_abajo(d["%K"], d["%D"])
            & (d["%K"] > p["est_sobrecompra"]))
        return posicion_de_senal(sen)
    if clave == "R":
        return posicion_por_puntaje(votos_redundantes(d)["Puntaje"], entrar=3, salir=-1)
    if clave == "S1":
        return posicion_por_puntaje(votos_ortogonales(d)["Puntaje"], entrar=3, salir=-1)
    if clave == "S2":
        p_t = calcular_estrategia(S2_TENDENCIA, d, p)["posicion"]
        p_r = calcular_estrategia(S2_REVERSION, d, p)["posicion"]
        bajista_fuerte = clasificar_regimen(d, p["adx_umbral"]) == "Tendencia bajista"
        return pd.Series(np.where(bajista_fuerte, p_r, p_t), index=d.index)
    if clave in CATALOGO:
        return calcular_estrategia(clave, d, p)["posicion"]
    raise KeyError(f"Estrategia o sistema desconocido: {clave}")


def todas_las_posiciones(d: pd.DataFrame, p: dict | None = None, incluir_sistemas: bool = True) -> dict:
    pos = {"B&H": calcular_sistema("B&H", d, p)}
    pos.update({e.clave: calcular_estrategia(e.clave, d, p)["posicion"] for e in ESTRATEGIAS})
    if incluir_sistemas:
        pos.update({k: calcular_sistema(k, d, p) for k in ["C1", "C2", "C3", "R", "S1", "S2"]})
    return pos


# ----------------------------------------------------------------------------------
# Mandato Global Sugerido
# ----------------------------------------------------------------------------------
def mandato_global(d: pd.DataFrame, p: dict | None = None) -> pd.DataFrame:
    """Mandato Global Sugerido (MGS). Regla exacta, en tres niveles jerárquicos:

    Nivel 1. Régimen (ADX/DMI): si ADX_t ≥ umbral y −DI_t ≥ +DI_t (tendencia bajista fuerte) se activa
             el módulo de reversión (S2_REVERSION); en cualquier otro caso, el módulo de tendencia (S2_TENDENCIA).
    Nivel 2. Posición: p_t es la posición (0/1) del módulo activo ese día, calculada con su propia regla
             (estado sostenido o evento de cruce con ffill). Es exactamente la posición del sistema S2.
    Nivel 3. Mandato a partir de la transición de la posición:
             p_{t-1}=0 y p_t=1 → COMPRAR;  p_{t-1}=1 y p_t=1 → MANTENER;
             p_{t-1}=1 y p_t=0 → VENDER;   p_{t-1}=0 y p_t=0 → ESPERAR.
    Contexto (no cambia el mandato): consenso ortogonal (votos ±1 de tendencia, momentum y volumen) y alertas.
    """
    p = {**PARAMS_DEFAULT, **(p or {})}
    salida = votos_ortogonales(d)
    regimen = clasificar_regimen(d, p["adx_umbral"])
    pos = calcular_sistema("S2", d, p)
    previa = pos.shift(1).fillna(0.0)
    salida["Regimen"] = regimen
    salida["Modulo"] = np.where(regimen == "Tendencia bajista", f"Reversión ({S2_REVERSION})",
                                f"Tendencia ({S2_TENDENCIA})")
    salida["Posicion"] = pos
    salida["Mandato"] = np.select([(previa == 0) & (pos == 1), (previa == 1) & (pos == 1), (previa == 1) & (pos == 0)],
                                  ["COMPRAR", "MANTENER", "VENDER"], default="ESPERAR")
    salida["Alertas"] = alertas(d, p)
    return salida


def alertas(d: pd.DataFrame, p: dict | None = None) -> pd.Series:
    p = {**PARAMS_DEFAULT, **(p or {})}
    reglas = [
        (d["RSI"] > p["rsi_sobrecompra"], f"RSI > {p['rsi_sobrecompra']} (sobrecompra)"),
        (d["RSI"] < p["rsi_sobreventa"], f"RSI < {p['rsi_sobreventa']} (sobreventa)"),
        (d["BB_%B"] > 1, "Cierre arriba de la banda superior"),
        (d["BB_%B"] < 0, "Cierre abajo de la banda inferior"),
        (d["BB_Squeeze"].fillna(False).astype(bool), "Squeeze de volatilidad"),
        (d["ADX"] < p["adx_umbral"], f"ADX < {p['adx_umbral']} (sin tendencia)"),
    ]
    textos = [np.where(c.fillna(False), t, "") for c, t in reglas]
    return pd.Series(["; ".join(x for x in fila if x) for fila in zip(*textos)], index=d.index)
