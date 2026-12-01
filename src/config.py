"""Parámetros generales del proyecto.

Todo lo que se puede ajustar (activos, parámetros de los indicadores, costos)
vive en este archivo para que el escáner, la app y el notebook usen exactamente
los mismos valores.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CARPETA_DATOS = RAIZ / "data"
RUTA_SCAN_JSON = CARPETA_DATOS / "latest_market_scan.json"
RUTA_LOG_CSV = CARPETA_DATOS / "signals_log.csv"
RUTA_HISTORICO = CARPETA_DATOS / "precios_indicadores.csv"

# Activos que revisa el escáner programado (GitHub Actions) y que aparecen por defecto en la app.
# FEMSAUBD.MX y NAFTRAC.MX cotizan en la BMV (MXN); BTC-USD se usa para discutir la convención de 365 días.
TICKERS_BASE = ["AAPL", "GOOGL", "MSFT", "AMD", "AMZN", "NVDA", "TSLA", "META", "SPY",
                "FEMSAUBD.MX", "NAFTRAC.MX", "BTC-USD"]

# Parámetros por defecto de los indicadores (valores de los autores originales).
PARAMS_DEFAULT = {
    "media_rapida": 20,      # SMA/EMA rápida
    "media_lenta": 50,       # SMA/EMA lenta
    "macd_rapida": 12,
    "macd_lenta": 26,
    "macd_senal": 9,
    "rsi_n": 14,
    "rsi_sma": 9,            # media del RSI usada como gatillo dinámico
    "rsi_sobrecompra": 70,
    "rsi_sobreventa": 30,
    "est_n": 14,
    "est_d": 3,
    "est_sobrecompra": 80,
    "est_sobreventa": 20,
    "bb_n": 20,
    "bb_k": 2.0,
    "adx_n": 14,
    "adx_umbral": 25,
    "sar_paso": 0.02,
    "sar_max": 0.20,
    "obv_sma": 20,
    "squeeze_ventana": 126,  # ~6 meses de sesiones para el percentil del ancho de banda
    "squeeze_percentil": 0.20,
}

# Costos por cada cambio de posición (proporcionales al monto operado).
COMISION_DEFAULT = 0.001     # 0.10 %
SLIPPAGE_DEFAULT = 0.0       # 0.00 % (se puede subir en la app para simular deslizamiento)

# Sesiones previas al inicio del análisis que se descargan solo para "calentar" los indicadores.
WARMUP_SESIONES = 252


def parametros(**cambios):
    """Regresa una copia de los parámetros por defecto con los cambios indicados."""
    p = dict(PARAMS_DEFAULT)
    p.update({k: v for k, v in cambios.items() if v is not None})
    return p


def es_cripto(ticker: str) -> bool:
    return ticker.upper().endswith(("-USD", "-USDT", "-EUR", "-MXN"))


def moneda(ticker: str) -> str:
    """Divisa en la que cotiza el activo (regla por sufijo de Yahoo Finance)."""
    t = ticker.upper()
    if t.endswith(".MX") or t.endswith("-MXN"):
        return "MXN"
    if t.endswith("-EUR"):
        return "EUR"
    return "USD"


def periodos_por_anio(ticker: str) -> int:
    """252 sesiones para acciones y ETFs; 365 días para criptoactivos que operan 24/7."""
    return 365 if es_cripto(ticker) else 252
