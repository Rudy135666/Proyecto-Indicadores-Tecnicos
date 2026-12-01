"""Ingesta y limpieza de datos OHLCV.

Hay dos caminos de entrada de datos en el proyecto:
1. Descarga en línea con yfinance (la usan el escáner programado y la app de Streamlit).
2. Lectura del histórico fijo data/precios_indicadores.csv (base del análisis 2020-2025,
   para reproducir los resultados con los mismos números, y respaldo de la app sin conexión).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RUTA_HISTORICO, WARMUP_SESIONES

COLUMNAS = ["Open", "High", "Low", "Close", "Volume"]


def limpiar_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Deja un DataFrame OHLCV limpio, ordenado y con índice de fechas sin zona horaria.

    - Aplana el MultiIndex que regresan las versiones recientes de yfinance.
    - Elimina fechas duplicadas y filas sin precio de cierre.
    - Si falta Open/High/Low en un día, lo rellena con el cierre de ese día.
    - Corrige máximos/mínimos inconsistentes (High debe ser el mayor de O, H, L, C).
    - El volumen faltante se toma como 0 (no suma ni resta al OBV).
    """
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=COLUMNAS)
    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[[c for c in COLUMNAS if c in d.columns]].copy()
    if "Volume" not in d.columns:
        d["Volume"] = 0.0
    d.index = pd.to_datetime(d.index)
    if getattr(d.index, "tz", None) is not None:
        d.index = d.index.tz_localize(None)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d.dropna(subset=["Close"])
    for c in ["Open", "High", "Low"]:
        d[c] = d[c].fillna(d["Close"])
    d["High"] = d[["Open", "High", "Low", "Close"]].max(axis=1)
    d["Low"] = d[["Open", "High", "Low", "Close"]].min(axis=1)
    d["Volume"] = d["Volume"].fillna(0.0).astype(float)
    return d[COLUMNAS].astype(float)


def descargar_yfinance(ticker: str, inicio=None, fin=None, periodo: str | None = None) -> pd.DataFrame:
    """Descarga precios ajustados (splits y dividendos) de Yahoo Finance."""
    import yfinance as yf
    if periodo:
        df = yf.download(ticker, period=periodo, auto_adjust=True, progress=False)
    else:
        df = yf.download(ticker, start=inicio, end=fin, auto_adjust=True, progress=False)
    return limpiar_ohlcv(df)


def leer_historico(ruta=RUTA_HISTORICO) -> dict[str, pd.DataFrame]:
    """Lee el CSV histórico (formato largo: Date, OHLCV, Ticker) y regresa un DataFrame por activo."""
    datos = pd.read_csv(ruta, parse_dates=["Date"])
    return {t: limpiar_ohlcv(g.drop(columns="Ticker").set_index("Date"))
            for t, g in datos.groupby("Ticker")}


def inicio_con_calentamiento(inicio, sesiones: int = WARMUP_SESIONES) -> pd.Timestamp:
    """Fecha desde la que hay que descargar para tener `sesiones` días hábiles de calentamiento.

    Se usa un factor de 1.5 días naturales por sesión para cubrir fines de semana y festivos.
    """
    return pd.Timestamp(inicio) - pd.Timedelta(days=int(np.ceil(sesiones * 1.5)))
