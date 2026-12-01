"""Cálculo de los ocho indicadores técnicos del módulo.

Cada función recibe series de pandas y regresa series (o un DataFrame con varias
columnas). `calcular_indicadores` junta todo en una sola matriz de características.

Convenciones:
- EMA con alfa = 2/(n+1) y suavizado de Wilder (RMA) con alfa = 1/n, ambos con
  `adjust=False` (forma recursiva). La EMA de pandas inicia con el primer precio; por
  eso se descargan sesiones extra de calentamiento antes del periodo de análisis.
- Ninguna función usa datos futuros: todo valor en t depende solo de t, t-1, t-2, ...
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PARAMS_DEFAULT


# ----------------------------------------------------------------------------------
# Suavizados base y utilidades
# ----------------------------------------------------------------------------------
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    """Suavizado de Wilder: EMA con alfa = 1/n."""
    return s.ewm(alpha=1 / n, adjust=False).mean()


def cruza_arriba(a: pd.Series, b) -> pd.Series:
    """True el día en que `a` cruza hacia arriba a `b` (serie o número)."""
    b_prev = b.shift(1) if isinstance(b, pd.Series) else b
    return (a > b) & (a.shift(1) <= b_prev)


def cruza_abajo(a: pd.Series, b) -> pd.Series:
    b_prev = b.shift(1) if isinstance(b, pd.Series) else b
    return (a < b) & (a.shift(1) >= b_prev)


# ----------------------------------------------------------------------------------
# Tendencia
# ----------------------------------------------------------------------------------
def calcular_macd(close: pd.Series, rapida=12, lenta=26, senal=9) -> pd.DataFrame:
    linea = ema(close, rapida) - ema(close, lenta)
    linea_senal = ema(linea, senal)
    return pd.DataFrame({"MACD": linea, "MACD_Senal": linea_senal,
                         "MACD_Hist": linea - linea_senal}, index=close.index)


def calcular_sar(high: pd.Series, low: pd.Series, paso=0.02, af_max=0.20) -> pd.DataFrame:
    """Parabolic SAR de Wilder (recursivo, por eso se calcula con un ciclo)."""
    h, l = high.to_numpy(dtype=float), low.to_numpy(dtype=float)
    n = len(h)
    sar, ep, af = np.zeros(n), np.zeros(n), np.zeros(n)
    tend = np.ones(n)                       # 1 = alcista, -1 = bajista
    if n == 0:
        return pd.DataFrame(columns=["SAR", "SAR_Tend", "SAR_AF", "SAR_EP"], index=high.index)
    sar[0], ep[0], af[0] = l[0], h[0], paso
    for i in range(1, n):
        sar[i] = sar[i - 1] + af[i - 1] * (ep[i - 1] - sar[i - 1])
        if tend[i - 1] == 1:
            # El SAR alcista no puede quedar arriba de los mínimos de los dos días previos
            sar[i] = min(sar[i], l[i - 1], l[i - 2] if i >= 2 else l[i - 1])
            if l[i] < sar[i]:                                   # flip a bajista
                tend[i], sar[i], ep[i], af[i] = -1, ep[i - 1], l[i], paso
            else:
                tend[i] = 1
                if h[i] > ep[i - 1]:
                    ep[i], af[i] = h[i], min(af_max, af[i - 1] + paso)
                else:
                    ep[i], af[i] = ep[i - 1], af[i - 1]
        else:
            sar[i] = max(sar[i], h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
            if h[i] > sar[i]:                                   # flip a alcista
                tend[i], sar[i], ep[i], af[i] = 1, ep[i - 1], h[i], paso
            else:
                tend[i] = -1
                if l[i] < ep[i - 1]:
                    ep[i], af[i] = l[i], min(af_max, af[i - 1] + paso)
                else:
                    ep[i], af[i] = ep[i - 1], af[i - 1]
    return pd.DataFrame({"SAR": sar, "SAR_Tend": tend, "SAR_AF": af, "SAR_EP": ep}, index=high.index)


# ----------------------------------------------------------------------------------
# Fuerza de tendencia
# ----------------------------------------------------------------------------------
def calcular_adx(high: pd.Series, low: pd.Series, close: pd.Series, n=14) -> pd.DataFrame:
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    up, down = high.diff(), -low.diff()
    pdm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=close.index)
    mdm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=close.index)
    atr = rma(tr, n)
    pdi = 100 * rma(pdm, n) / atr
    mdi = 100 * rma(mdm, n) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return pd.DataFrame({"TR": tr, "ATR": atr, "+DI": pdi, "-DI": mdi, "DX": dx, "ADX": rma(dx, n)})


# ----------------------------------------------------------------------------------
# Momentum
# ----------------------------------------------------------------------------------
def calcular_rsi(close: pd.Series, n=14) -> pd.Series:
    delta = close.diff()
    ganancias = delta.clip(lower=0)
    perdidas = delta.clip(upper=0).abs()          # pérdidas con signo positivo
    rs = rma(ganancias, n) / rma(perdidas, n)
    return 100 - 100 / (1 + rs)


def calcular_estocastico(high, low, close, n=14, d=3) -> pd.DataFrame:
    minimo, maximo = low.rolling(n).min(), high.rolling(n).max()
    k = 100 * (close - minimo) / (maximo - minimo)
    return pd.DataFrame({"%K": k, "%D": k.rolling(d).mean()}, index=close.index)


# ----------------------------------------------------------------------------------
# Volatilidad
# ----------------------------------------------------------------------------------
def calcular_bollinger(close: pd.Series, n=20, k=2.0) -> pd.DataFrame:
    mb = sma(close, n)
    sd = close.rolling(n).std(ddof=0)             # desviación poblacional, como Bollinger
    ub, lb = mb + k * sd, mb - k * sd
    return pd.DataFrame({"BB_MB": mb, "BB_UB": ub, "BB_LB": lb, "BB_Sigma": sd,
                         "BB_%B": (close - lb) / (ub - lb), "BB_Ancho": (ub - lb) / mb}, index=close.index)


# ----------------------------------------------------------------------------------
# Volumen
# ----------------------------------------------------------------------------------
def calcular_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (np.sign(close.diff()).fillna(0) * volume).cumsum()


# ----------------------------------------------------------------------------------
# Matriz completa
# ----------------------------------------------------------------------------------
def calcular_indicadores(df: pd.DataFrame, p: dict | None = None) -> pd.DataFrame:
    """Agrega al DataFrame OHLCV todas las columnas de los ocho indicadores."""
    p = {**PARAMS_DEFAULT, **(p or {})}
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["SMA_rapida"], d["SMA_lenta"] = sma(c, p["media_rapida"]), sma(c, p["media_lenta"])
    d["EMA_rapida"], d["EMA_lenta"] = ema(c, p["media_rapida"]), ema(c, p["media_lenta"])
    d = d.join(calcular_macd(c, p["macd_rapida"], p["macd_lenta"], p["macd_senal"]))
    d = d.join(calcular_sar(h, l, p["sar_paso"], p["sar_max"]))
    d = d.join(calcular_adx(h, l, c, p["adx_n"]))
    d["RSI"] = calcular_rsi(c, p["rsi_n"])
    d["RSI_SMA"] = sma(d["RSI"], p["rsi_sma"])
    d = d.join(calcular_estocastico(h, l, c, p["est_n"], p["est_d"]))
    d = d.join(calcular_bollinger(c, p["bb_n"], p["bb_k"]))
    umbral = d["BB_Ancho"].rolling(p["squeeze_ventana"], min_periods=p["bb_n"]).quantile(p["squeeze_percentil"])
    d["BB_Squeeze"] = d["BB_Ancho"] < umbral
    d["OBV"] = calcular_obv(c, v)
    d["OBV_SMA"] = sma(d["OBV"], p["obv_sma"])
    return d


def caracteristicas(d: pd.DataFrame) -> pd.DataFrame:
    """Versiones estacionarias y sin unidades de cada indicador (para medir correlaciones)."""
    f = pd.DataFrame(index=d.index)
    f["Dist. EMA lenta"] = (d["Close"] / d["EMA_lenta"] - 1) * 100
    f["Spread EMA rápida/lenta"] = (d["EMA_rapida"] / d["EMA_lenta"] - 1) * 100
    f["MACD (% precio)"] = d["MACD"] / d["Close"] * 100
    f["Hist. MACD (% precio)"] = d["MACD_Hist"] / d["Close"] * 100
    f["Dist. SAR"] = (d["Close"] - d["SAR"]) / d["Close"] * 100
    f["+DI − −DI"] = d["+DI"] - d["-DI"]
    f["ADX"] = d["ADX"]
    f["RSI"] = d["RSI"]
    f["%K"] = d["%K"]
    f["%B Bollinger"] = d["BB_%B"]
    f["Ancho Bollinger"] = d["BB_Ancho"]
    f["ATR (% precio)"] = d["ATR"] / d["Close"] * 100
    f["Flujo OBV 20d"] = d["OBV"].diff(20) / d["Volume"].rolling(20).sum()
    return f


# ----------------------------------------------------------------------------------
# Versiones "de libro" usadas solo para comprobar los ejemplos hechos a mano en clase
# ----------------------------------------------------------------------------------
def ema_semilla_sma(s: pd.Series, n: int) -> pd.Series:
    """EMA cuyo primer valor es la SMA de los primeros n datos (como en los ejemplos manuales)."""
    k = 2 / (n + 1)
    salida = pd.Series(np.nan, index=s.index)
    salida.iloc[n - 1] = s.iloc[:n].mean()
    for i in range(n, len(s)):
        salida.iloc[i] = k * s.iloc[i] + (1 - k) * salida.iloc[i - 1]
    return salida


def rsi_wilder_manual(close: pd.Series, n: int) -> pd.DataFrame:
    """RSI con inicialización de Wilder: promedio simple de los primeros n cambios y luego recursión."""
    delta = close.diff()
    U, D = delta.clip(lower=0), delta.clip(upper=0).abs()
    avgU = pd.Series(np.nan, index=close.index)
    avgD = pd.Series(np.nan, index=close.index)
    avgU.iloc[n], avgD.iloc[n] = U.iloc[1:n + 1].mean(), D.iloc[1:n + 1].mean()
    for i in range(n + 1, len(close)):
        avgU.iloc[i] = (avgU.iloc[i - 1] * (n - 1) + U.iloc[i]) / n
        avgD.iloc[i] = (avgD.iloc[i - 1] * (n - 1) + D.iloc[i]) / n
    rs = avgU / avgD
    return pd.DataFrame({"Precio": close, "Ganancia U": U, "Pérdida D": D,
                         "AvgU": avgU, "AvgD": avgD, "RS": rs, "RSI": 100 - 100 / (1 + rs)})
