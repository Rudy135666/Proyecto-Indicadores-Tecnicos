"""Motor de backtesting vectorizado (solo posiciones largas).

Modelo:
    R_t = p_{t-1} · r_t − (c + s) · |p_t − p_{t-1}|
    K_t = K_0 · Π (1 + R_j)

donde p_t ∈ {0, 1} es la posición decidida con el cierre de t, r_t = C_t / C_{t-1} − 1,
c es la comisión y s el deslizamiento (slippage), ambos proporcionales al monto operado.
El término p_{t-1} (shift(1)) es lo que evita el sesgo de anticipación: la decisión
tomada con el cierre de hoy solo puede ganar el rendimiento de mañana.

Supuestos explícitos: se opera al precio de cierre, sin apalancamiento, sin ventas en
corto, sin impuestos, sin dividendos adicionales (los precios ya vienen ajustados) y con
tasa libre de riesgo r_f = 0 en el Sharpe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COMISION_DEFAULT, SLIPPAGE_DEFAULT


def backtest(d: pd.DataFrame, posicion: pd.Series, inicio=None, fin=None,
             comision: float = COMISION_DEFAULT, slippage: float = SLIPPAGE_DEFAULT) -> pd.DataFrame:
    """Curva de capital de una posición. Todas las estrategias empiezan en efectivo el primer
    día de la ventana y pagan el costo de entrada (incluido Buy & Hold)."""
    pos = posicion.loc[inicio:fin].astype(float)
    r = d["Close"].pct_change().loc[inicio:fin].fillna(0.0)
    pos_previa = pos.shift(1).fillna(0.0)                    # p_{t-1}
    cambio = (pos - pos_previa).abs()                        # |p_t − p_{t-1}|
    ret = pos_previa * r - (comision + slippage) * cambio
    return pd.DataFrame({"posicion": pos, "r_activo": r, "costo": (comision + slippage) * cambio,
                         "ret": ret, "capital": (1 + ret).cumprod()})


def operaciones(bt: pd.DataFrame) -> pd.DataFrame:
    """Lista de operaciones cerradas o abiertas: fecha de entrada, salida, días y rendimiento bruto."""
    pos = bt["posicion"]
    previa = pos.shift(1).fillna(0.0)
    entradas = list(bt.index[(pos == 1) & (previa == 0)])
    salidas = list(bt.index[(pos == 0) & (previa == 1)])
    filas = []
    for i, ent in enumerate(entradas):
        sal = next((s for s in salidas if s > ent), None)
        tramo = bt.loc[ent:sal].iloc[1:] if sal is not None else bt.loc[ent:].iloc[1:]
        filas.append({"Entrada": ent, "Salida": sal if sal is not None else "abierta",
                      "Días": len(tramo), "Rendimiento": float((1 + tramo["r_activo"]).prod() - 1)})
    return pd.DataFrame(filas)


def metricas(bt: pd.DataFrame, periodos_anio: int = 252) -> pd.Series:
    """Métricas de desempeño.

    Retorno total  = K_T / K_0 − 1
    CAGR           = (K_T / K_0)^(A / T) − 1
    Vol. anual     = σ(R_t) · √A
    Sharpe         = (media(R_t) / σ(R_t)) · √A       (r_f = 0)
    Caída máxima   = min_t (K_t / max_{s≤t} K_s − 1)
    con A = 252 sesiones por año (365 en criptoactivos).
    """
    ret, cap, pos = bt["ret"], bt["capital"], bt["posicion"]
    n = len(ret)
    if n < 2:
        return pd.Series(dtype=float)
    mdd = float((cap / cap.cummax() - 1).min())
    cagr = float(cap.iloc[-1] ** (periodos_anio / n) - 1)
    sd = ret.std()
    ops = operaciones(bt)
    return pd.Series({
        "Retorno total": float(cap.iloc[-1] - 1),
        "CAGR": cagr,
        "Volatilidad anual": float(sd * np.sqrt(periodos_anio)),
        "Sharpe": float(ret.mean() / sd * np.sqrt(periodos_anio)) if sd > 0 else np.nan,
        "Caída máxima": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Operaciones": int(len(ops)),
        "Exposición": float(pos.mean()),
        "Acierto": float((ops["Rendimiento"] > 0).mean()) if len(ops) else np.nan,
    })


def evaluar(d: pd.DataFrame, posiciones: dict, inicio=None, fin=None, comision: float = COMISION_DEFAULT,
            slippage: float = SLIPPAGE_DEFAULT, periodos_anio: int = 252):
    """Corre el backtest de varias posiciones y regresa (diccionario de curvas, tabla de métricas)."""
    bts = {k: backtest(d, p, inicio, fin, comision, slippage) for k, p in posiciones.items()}
    tabla = pd.DataFrame({k: metricas(bt, periodos_anio) for k, bt in bts.items()}).T
    return bts, tabla


FORMATO_METRICAS = {"Retorno total": "{:.1%}", "CAGR": "{:.1%}", "Volatilidad anual": "{:.1%}",
                    "Sharpe": "{:.2f}", "Caída máxima": "{:.1%}", "Calmar": "{:.2f}",
                    "Operaciones": "{:.0f}", "Exposición": "{:.0%}", "Acierto": "{:.0%}"}
