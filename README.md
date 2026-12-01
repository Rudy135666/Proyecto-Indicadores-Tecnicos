# Indicadores técnicos, ortogonalidad y regímenes de mercado

Proyecto integrador del **Módulo VI: Indicadores técnicos y estrategias de inversión** del Diplomado en Finanzas Bursátiles Cuantitativas con Python.

El proyecto implementa los ocho indicadores del módulo (SMA/EMA, MACD, RSI, Bandas de Bollinger, OBV, Estocástico, Parabolic SAR y ADX), evalúa 22 estrategias individuales y 6 sistemas de confluencia con backtesting, mide qué indicadores repiten información (ortogonalidad) y en qué régimen de mercado funciona cada familia, y despliega el resultado en un escáner automático y una terminal web.

---

## Estructura del repositorio

```
proyecto-indicadores-tecnicos/
├── app.py                         # Terminal interactiva (Streamlit, 3 pestañas)
├── requirements.txt               # Dependencias con versión mínima
├── .gitignore
├── .github/workflows/scanner.yml  # Escáner programado (GitHub Actions)
├── .streamlit/config.toml         # Tema de la app
├── src/
│   ├── config.py                  # Activos, parámetros por defecto, divisa y días por año
│   ├── data.py                    # Descarga (yfinance), limpieza OHLCV y calentamiento
│   ├── indicators.py              # Los 8 indicadores
│   ├── strategies.py              # 22 estrategias, 6 sistemas y Mandato Global Sugerido
│   ├── backtester.py              # Motor de backtest y métricas
│   └── scanner.py                 # Diagnóstico diario y escritura de data/
├── data/
│   ├── precios_indicadores.csv    # Histórico fijo 2019-2025 (reproducibilidad)
│   ├── latest_market_scan.json    # Última ejecución del escáner
│   └── signals_log.csv            # Historial de mandatos
└── tests/test_indicators.py       # Pruebas con los ejemplos numéricos de clase
```

## Arquitectura y flujo de datos

```mermaid
flowchart LR
    Y[Yahoo Finance<br/>yfinance] --> D[src/data.py<br/>limpieza OHLCV]
    D --> I[src/indicators.py<br/>8 indicadores]
    I --> S[src/strategies.py<br/>reglas y mandato]
    S --> B[src/backtester.py<br/>métricas]
    S --> SC[src/scanner.py]
    GA[GitHub Actions<br/>días hábiles 22:30 UTC] --> SC
    SC --> J[data/latest_market_scan.json]
    SC --> L[data/signals_log.csv]
    J --> APP[app.py<br/>Streamlit]
    L --> APP
    Y -- descarga interactiva<br/>caché 1 h --> APP
    B --> APP
    H[data/precios_indicadores.csv] -- respaldo sin conexión --> APP
```

Hay dos flujos de datos separados:

1. **Escáner programado.** GitHub Actions ejecuta `python -m src.scanner` de lunes a viernes a las 22:30 UTC (después del cierre de NYSE y BMV, equivalente a las 16:30hrs centro de México). Descarga dos años de precios de 12 activos, calcula los indicadores con los parámetros por defecto y hace *commit* de `data/latest_market_scan.json` (se sobrescribe) y `data/signals_log.csv` (se agrega una fila por activo y fecha, sin duplicados).
2. **Análisis interactivo.** La app descarga el activo y horizonte que elija el usuario con `@st.cache_data(ttl=3600)` (una descarga por combinación cada hora) y recalcula todo con los parámetros de la barra lateral. Si Yahoo Finance no responde, usa el histórico del repositorio (modo sin conexión) y lo indica en pantalla.

**Tratamiento de los datos OHLCV.** `limpiar_ohlcv` aplana el *MultiIndex* de yfinance, elimina fechas duplicadas y filas sin cierre, rellena un máximo/mínimo faltante con el cierre del día, corrige máximos y mínimos inconsistentes y toma como cero el volumen faltante. Antes de cada ventana de análisis se descargan **252 sesiones de calentamiento** para que la EMA, el RSI y el ADX (que usan suavizados recursivos) ya estén estabilizados; los valores `NaN` del inicio quedan fuera de la ventana evaluada.

## Indicadores y parámetros por defecto

| Familia | Indicador | Parámetros |
|---|---|---|
| Tendencia | SMA / EMA | rápida 20, lenta 50 |
| Tendencia / momentum | MACD | 12, 26, 9 |
| Tendencia | Parabolic SAR | paso 0.02, máximo 0.20 |
| Fuerza | ADX / DMI | 14, umbral 25 |
| Momentum | RSI | 14, zonas 30/70 |
| Momentum | Estocástico | %K 14, %D 3, zonas 20/80 |
| Volatilidad | Bandas de Bollinger | 20, k = 2 (σ poblacional) |
| Volumen | OBV | SMA 20 |

## Lógica de señales

- **Codificación:** señal discreta $s_t \in \{-1, 0, +1\}$ (venta, nada, compra) y posición $p_t \in \{0, 1\}$ (solo largos).
- **Estado sostenido** (p. ej. EMA 20 > EMA 50): la posición es la condición; la señal es $p_t - p_{t-1}$.
- **Evento de cruce** (p. ej. RSI cruza 30): la señal marca el día del cruce y la posición se arrastra con `ffill()`.
- **Sin anticipación:** el motor usa $p_{t-1}$ (`shift(1)`): la decisión del cierre de hoy gana el rendimiento de mañana.
- **Costos:** $R_t = p_{t-1} r_t - (c + s)\,|p_t - p_{t-1}|$, con comisión $c$ = 0.10% y *slippage* $s$ ajustable en la app.

### Mandato Global Sugerido

1. **Régimen (ADX/DMI):** si ADX ≥ 25 y −DI ≥ +DI (tendencia bajista fuerte) se activa el módulo de reversión **EST1** (%K cruza 20 hacia arriba / cruza 80 hacia abajo); en cualquier otro caso, el módulo de tendencia **MM4** (EMA 20 > EMA 50).
2. **Posición:** la del módulo activo ese día.
3. **Mandato:** de 0 a 1 = COMPRAR; 1 y 1 = MANTENER; de 1 a 0 = VENDER; 0 y 0 = ESPERAR.

El consenso ortogonal (votos ±1 de tendencia, momentum y volumen) y las alertas (sobrecompra, *squeeze*, ADX bajo) se muestran como contexto y no cambian el mandato. El mandato es exactamente la posición del sistema **S2**, cuyo backtest se puede consultar en la pestaña *Evaluación y Backtesting* de la app.

## Uso local

```bash
git clone https://github.com/Rudy135666/Proyecto-Indicadores-Tecnicos.git
cd Proyecto-Indicadores-Tecnicos
python -m venv venv
source venv/bin/activate          # en Windows: venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py              # terminal web en http://localhost:8501
python -m src.scanner             # escáner manual (también: python src/scanner.py)
python -m pytest -q tests         # pruebas
```

## Resultados principales (2020-2025)

| | AAPL (USD) B&H | AAPL (USD) S2 | FEMSAUBD.MX (MXN) B&H | FEMSAUBD.MX (MXN) S2 |
|---|---|---|---|---|
| Retorno total | +274.8% | +273.1% | +21.2% | +39.1% |
| Volatilidad anual | 31.8% | 26.4% | 25.6% | 19.6% |
| Caída máxima | −33.4% | −33.1% | −37.7% | −25.2% |
| Sharpe (r_f = 0) | 0.85 | 0.97 | 0.25 | 0.38 |

Fuera de muestra (2023-2025), S2 redujo la caída máxima frente a *buy & hold* en 10 de 11 activos. Los detalles, la prueba de hipótesis y las limitaciones están en el reporte técnico del proyecto, que se entrega por separado.

> Resultados históricos simulados con fines académicos. No constituyen una recomendación de inversión.

## Autor

Ángel Daniel Ruíz Acuña · Diplomado en Finanzas Bursátiles Cuantitativas con Python · 2026
