"""Escáner de mercado programado.

Lo ejecuta GitHub Actions (.github/workflows/scanner.yml) en días hábiles después del
cierre. Para cada activo:
    1. Descarga ~2 años de precios (para calentar indicadores y el percentil del squeeze).
    2. Calcula los ocho indicadores y el Mandato Global Sugerido.
    3. Guarda la foto más reciente en data/latest_market_scan.json (se sobrescribe).
    4. Agrega una fila por activo a data/signals_log.csv (historial; no se repiten
       combinaciones fecha-activo).

Uso local:
    python -m src.scanner
    python -m src.scanner --tickers AAPL FEMSAUBD.MX --periodo 2y
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import pandas as pd

from .config import PARAMS_DEFAULT, RUTA_LOG_CSV, RUTA_SCAN_JSON, TICKERS_BASE, moneda
from .data import descargar_yfinance
from .indicators import calcular_indicadores
from .strategies import mandato_global

COLUMNAS_LOG = ["fecha_escaneo_utc", "fecha_dato", "activo", "moneda", "cierre", "regimen", "modulo", "adx", "rsi",
                "pct_b", "voto_tendencia", "voto_momentum", "voto_volumen", "puntaje", "mandato", "alertas"]


def diagnosticar(ticker: str, df: pd.DataFrame, p: dict | None = None) -> dict:
    """Diagnóstico técnico del último día disponible de un activo."""
    p = {**PARAMS_DEFAULT, **(p or {})}
    d = calcular_indicadores(df, p)
    m = mandato_global(d, p)
    u, um = d.iloc[-1], m.iloc[-1]
    return {
        "activo": ticker,
        "moneda": moneda(ticker),
        "fecha_dato": d.index[-1].strftime("%Y-%m-%d"),
        "cierre": round(float(u["Close"]), 2),
        "ema_rapida": round(float(u["EMA_rapida"]), 2),
        "ema_lenta": round(float(u["EMA_lenta"]), 2),
        "rsi": round(float(u["RSI"]), 1),
        "pct_k": round(float(u["%K"]), 1),
        "macd_hist": round(float(u["MACD_Hist"]), 3),
        "adx": round(float(u["ADX"]), 1),
        "pct_b": round(float(u["BB_%B"]), 2),
        "squeeze": bool(u["BB_Squeeze"]),
        "sar_tendencia": "alcista" if u["SAR_Tend"] == 1 else "bajista",
        "obv_sobre_media": bool(u["OBV"] > u["OBV_SMA"]),
        "regimen": um["Regimen"],
        "modulo": um["Modulo"],
        "voto_tendencia": int(um["Tendencia"]),
        "voto_momentum": int(um["Momentum"]),
        "voto_volumen": int(um["Volumen"]),
        "puntaje": int(um["Puntaje"]),
        "mandato": um["Mandato"],
        "alertas": um["Alertas"],
    }


def ejecutar_escaneo(tickers=TICKERS_BASE, periodo: str = "2y", p: dict | None = None,
                     ruta_json=RUTA_SCAN_JSON, ruta_csv=RUTA_LOG_CSV, descargar=descargar_yfinance) -> list[dict]:
    ahora = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    resultados, errores = [], []
    for t in tickers:
        try:
            df = descargar(t, periodo=periodo)
            if len(df) < 60:
                raise ValueError(f"solo {len(df)} sesiones descargadas")
            resultados.append(diagnosticar(t, df, p))
            print(f"[ok] {t}: {resultados[-1]['mandato']} ({resultados[-1]['regimen']})")
        except Exception as e:                       # un activo con error no detiene el escaneo
            errores.append({"activo": t, "error": str(e)})
            print(f"[error] {t}: {e}")

    salida = {"generado_utc": ahora, "periodo_descarga": periodo,
              "parametros": {**PARAMS_DEFAULT, **(p or {})}, "activos": resultados, "errores": errores}
    ruta_json.parent.mkdir(parents=True, exist_ok=True)
    ruta_json.write_text(json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8")

    if resultados:
        nuevo = pd.DataFrame(resultados).assign(fecha_escaneo_utc=ahora)[COLUMNAS_LOG]
        if ruta_csv.exists() and ruta_csv.stat().st_size > 0:
            log = pd.concat([pd.read_csv(ruta_csv), nuevo], ignore_index=True)
        else:
            log = nuevo
        log = log.drop_duplicates(subset=["fecha_dato", "activo"], keep="last")
        log.sort_values(["fecha_dato", "activo"]).to_csv(ruta_csv, index=False)
    return resultados


def main():
    parser = argparse.ArgumentParser(description="Escáner técnico multi-activo")
    parser.add_argument("--tickers", nargs="*", default=TICKERS_BASE)
    parser.add_argument("--periodo", default="2y")
    args = parser.parse_args()
    res = ejecutar_escaneo(args.tickers, args.periodo)
    print(f"Escaneo terminado: {len(res)} de {len(args.tickers)} activos.")
    if not res:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
