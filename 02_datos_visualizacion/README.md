---
aliases:
  - Fase 2
  - Datos y Visualización
tags:
  - fase
  - numpy
  - pandas
  - matplotlib
  - plotly
  - seaborn
fase: 2
---

# 📊 Fase 2 — Datos & Visualización

← [[../INDEX|🏠 Home]] | Siguiente: [[../03_computo_cientifico/README|🔬 Fase 3]] →

> El núcleo del stack científico en Python. NumPy y Pandas como motor de datos; Matplotlib, Seaborn y Plotly para comunicar resultados.

---

## Módulos

| # | Tema | Archivo | Libs principales |
|---|------|---------|-----------------|
| 01 | NumPy — arrays y operaciones | [[01_numpy]] | `numpy` |
| 02 | Pandas — DataFrames | [[02_pandas]] | `pandas` |
| 03 | EDA — Análisis Exploratorio | [[03_eda]] | `pandas`, `numpy` |
| 04 | Matplotlib & Seaborn | [[04_matplotlib_seaborn]] | `matplotlib`, `seaborn` |
| 05 | Plotly interactivo | [[05_plotly]] | `plotly` |
| 06 | Dashboards con Dash | [[06_dash]] | `dash` |

---

## Stack de instalación

```bash
pip install numpy pandas matplotlib seaborn plotly dash
```

---

## Mapa de dependencias

```mermaid
graph LR
    NP[numpy] --> PD[pandas]
    NP --> SB[seaborn]
    NP --> MT[matplotlib]
    PD --> EDA[EDA]
    MT --> SB
    EDA --> PL[plotly]
    PL --> DA[dash]
```

---

## Conceptos clave a dominar

- **NumPy**: broadcasting, indexing avanzado, operaciones vectorizadas, ufuncs
- **Pandas**: selección (`loc`/`iloc`), `groupby`, `merge`/`join`, manejo de NaN, `apply`
- **EDA**: distribuciones, correlaciones, outliers, valores faltantes
- **Viz estática**: subplots, estilos, colormaps, figuras para publicación
- **Viz interactiva**: `go.Figure`, `px` express, hover, sliders

---

## Checklist de fase

- [ ] [[01_numpy|01 NumPy]]
- [ ] [[02_pandas|02 Pandas]]
- [ ] [[03_eda|03 EDA workflow]]
- [ ] [[04_matplotlib_seaborn|04 Matplotlib & Seaborn]]
- [ ] [[05_plotly|05 Plotly]]
- [ ] [[06_dash|06 Dash]]
- [ ] Notebook de práctica completo
