"""Pruebas: los indicadores reproducen los ejemplos numéricos hechos a mano en clase
y el motor de backtest no usa información futura."""
import numpy as np
import pandas as pd
import pytest

from src.backtester import backtest, metricas
from src.indicators import (calcular_bollinger, calcular_estocastico, calcular_obv, calcular_rsi,
                            ema_semilla_sma, rsi_wilder_manual, sma)
from src.strategies import posicion_de_senal, posicion_por_puntaje, senal_de_eventos


def test_sma_y_ema_ejemplo_clase():
    p = pd.Series([10, 11, 12, 14, 13, 15], dtype=float)
    assert sma(p, 3).round(2).tolist()[2:] == [11.0, 12.33, 13.0, 14.0]
    assert ema_semilla_sma(p, 3).round(3).tolist()[2:] == [11.0, 12.5, 12.75, 13.875]


def test_rsi_ejemplo_clase():
    p = pd.Series([10.0, 11.5, 10.5, 12.5, 11.5, 10.0])
    rsi = rsi_wilder_manual(p, 3)["RSI"].round(2)
    assert rsi.iloc[3] == pytest.approx(77.78, abs=0.01)
    assert rsi.iloc[4] == pytest.approx(58.33, abs=0.01)
    assert rsi.iloc[5] == pytest.approx(37.33, abs=0.01)


def test_estocastico_ejemplo_clase():
    low = pd.Series([48, 49, 51, 47, 46, 48, 50], dtype=float)
    high = pd.Series([52, 54, 56, 53, 50, 52, 55], dtype=float)
    close = pd.Series([50, 53, 55, 48, 49, 51, 54], dtype=float)
    est = calcular_estocastico(high, low, close, n=5, d=3)
    assert est["%K"].round(2).tolist()[4:] == [30.0, 50.0, 80.0]
    assert est["%D"].iloc[6] == pytest.approx(53.33, abs=0.01)


def test_bollinger_ejemplo_clase():
    bb = calcular_bollinger(pd.Series([10, 11, 12, 14, 10], dtype=float), n=3, k=2)
    assert bb["BB_Sigma"].round(3).tolist()[2:] == [0.816, 1.247, 1.633]
    assert bb["BB_UB"].iloc[4] == pytest.approx(15.266, abs=0.001)


def test_obv_ejemplo_clase():
    obv = calcular_obv(pd.Series([10, 11, 11, 10.5, 12, 13]), pd.Series([5000, 8000, 4000, 12000, 15000, 6000]))
    assert obv.tolist() == [0, 8000, 8000, -4000, 11000, 17000]


def test_rsi_en_rango():
    rng = np.random.default_rng(0)
    p = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 500))))
    r = calcular_rsi(p).dropna()
    assert r.between(0, 100).all()


def test_codificacion_y_ffill():
    compra = pd.Series([False, True, False, False, False, False])
    venta = pd.Series([False, False, False, True, False, False])
    s = senal_de_eventos(compra, venta)
    assert s.tolist() == [0, 1, 0, -1, 0, 0]
    assert posicion_de_senal(s).tolist() == [0, 1, 1, 0, 0, 0]


def test_histeresis_puntaje():
    puntaje = pd.Series([1, 3, 1, 1, -1, 1, 3])
    assert posicion_por_puntaje(puntaje, 3, -1).tolist() == [0, 1, 1, 1, 0, 0, 1]


def test_sin_sesgo_de_anticipacion():
    # Una posición que "sabe" el rendimiento de hoy no debe poder capturarlo:
    # el motor aplica p_{t-1}, así que la ganancia del día t queda fuera.
    precios = pd.DataFrame({"Close": [100, 110, 100, 110, 100, 110]}, dtype=float)
    trampa = (precios["Close"].pct_change() > 0).astype(float)   # 1 justo el día que sube
    bt = backtest(precios, trampa, comision=0.0)
    assert bt["capital"].iloc[-1] < 1.0                           # compra tarde: pierde


def test_costos_se_cobran_por_cambio():
    precios = pd.DataFrame({"Close": [100.0] * 5})
    pos = pd.Series([1.0, 1.0, 0.0, 1.0, 1.0])
    bt = backtest(precios, pos, comision=0.001, slippage=0.0005)
    assert bt["costo"].sum() == pytest.approx(3 * 0.0015)
    assert metricas(bt)["Operaciones"] == 2
