---
aliases: [plotly, visualización interactiva, plotly express, go.Figure]
tags: [plotly, visualizacion-interactiva, ciencia-de-datos]
fase: 2
tema: Plotly — visualización interactiva
libs: [plotly, pandas, numpy]
---

# 05 — Plotly: Visualización Interactiva

← [[04_matplotlib_seaborn]] | [[README|📊 Fase 2]] | Siguiente: [[06_dash]] →

---

## Plotly Express vs Graph Objects

> [!NOTE]
> Plotly tiene dos capas: **`plotly.express` (px)** para gráficos rápidos con DataFrames, y **`plotly.graph_objects` (go)** para control total. Empieza con `px`, cambia a `go` cuando necesites customización fina.

```python
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
```

---

## Plotly Express — gráficos rápidos

```python
# Scatter
fig = px.scatter(df, x="edad", y="salario", color="ciudad",
                 size="salario", hover_data=["nombre"],
                 title="Salario vs Edad",
                 labels={"edad": "Edad", "salario": "Salario (MXN)"})
fig.show()

# Líneas — series temporales
fig = px.line(df_ts, x="fecha", y=["ventas_a", "ventas_b"],
              title="Ventas en el tiempo",
              labels={"value": "Ventas", "variable": "Producto"})
fig.show()

# Histograma
fig = px.histogram(df, x="salario", color="ciudad",
                   barmode="overlay", opacity=0.7,
                   marginal="box",          # boxplot en el margen
                   nbins=30)
fig.show()

# Box plot
fig = px.box(df, x="ciudad", y="salario", color="ciudad",
             points="all",                  # mostrar puntos individuales
             notched=True)                  # muesca de confianza
fig.show()

# Violin
fig = px.violin(df, x="ciudad", y="salario", color="ciudad",
                box=True, points="outliers")
fig.show()

# Barras
fig = px.bar(df.groupby("ciudad")["salario"].mean().reset_index(),
             x="ciudad", y="salario",
             text_auto=".0f",               # etiquetas automáticas
             color="ciudad")
fig.show()

# Heatmap de correlación
corr = df.select_dtypes("number").corr()
fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1, title="Correlación")
fig.show()

# Scatter matrix
fig = px.scatter_matrix(df.select_dtypes("number"),
                        dimensions=["edad", "salario"],
                        color=df.get("ciudad"))
fig.show()
```

---

## Graph Objects — control total

```python
# Figura base
fig = go.Figure()

# Agregar traces
fig.add_trace(go.Scatter(
    x=[1, 2, 3, 4],
    y=[10, 15, 8, 12],
    mode="lines+markers",      # "lines", "markers", "text"
    name="Serie A",
    line=dict(color="#2563eb", width=2, dash="solid"),
    marker=dict(size=8, symbol="circle"),
    hovertemplate="<b>X:</b> %{x}<br><b>Y:</b> %{y}<extra></extra>"
))

fig.add_trace(go.Scatter(
    x=[1, 2, 3, 4],
    y=[8, 12, 14, 9],
    mode="lines+markers",
    name="Serie B",
    line=dict(color="#dc2626", width=2, dash="dash")
))

# Layout
fig.update_layout(
    title=dict(text="Comparación de series", font=dict(size=18)),
    xaxis=dict(title="Tiempo", showgrid=True, gridcolor="#e5e7eb"),
    yaxis=dict(title="Valor", showgrid=True, gridcolor="#e5e7eb"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(family="Arial", size=12),
    hovermode="x unified"       # tooltip unificado
)

fig.show()
```

---

## Subplots

```python
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=("Histograma", "Scatter", "Box", "Bar"),
    shared_xaxes=False,
    vertical_spacing=0.12
)

rng = np.random.default_rng(42)
data = rng.normal(50, 15, 200)

# (1,1) — Histograma
fig.add_trace(go.Histogram(x=data, nbinsx=30, name="Dist"), row=1, col=1)

# (1,2) — Scatter
fig.add_trace(go.Scatter(
    x=rng.normal(0,1,100), y=rng.normal(0,1,100),
    mode="markers", marker=dict(size=5, opacity=0.6), name="Puntos"
), row=1, col=2)

# (2,1) — Box
fig.add_trace(go.Box(y=data, name="Dist", boxpoints="outliers"), row=2, col=1)

# (2,2) — Bar
fig.add_trace(go.Bar(
    x=["A","B","C"], y=[23, 45, 31], name="Grupos"
), row=2, col=2)

fig.update_layout(height=700, showlegend=False, title_text="Dashboard de exploración")
fig.show()
```

---

## Animaciones

```python
# Animación con px — requiere columna de frame
df_gapminder = px.data.gapminder()

fig = px.scatter(df_gapminder, x="gdpPercap", y="lifeExp",
                 animation_frame="year",       # frame de animación
                 animation_group="country",
                 size="pop", color="continent",
                 hover_name="country",
                 log_x=True,
                 range_x=[100, 100000],
                 range_y=[25, 90],
                 title="Gapminder: PIB vs Esperanza de vida")
fig.show()
```

---

## Guardar y exportar

```python
# HTML interactivo (conserva la interactividad)
fig.write_html("figura.html")

# Imagen estática (requiere kaleido: pip install kaleido)
fig.write_image("figura.png", width=1200, height=700, scale=2)
fig.write_image("figura.pdf")
fig.write_image("figura.svg")

# Incrustar en Jupyter sin show()
fig   # en la última línea de una celda muestra la figura
```

---

## Personalización de hover

```python
fig = px.scatter(df, x="edad", y="salario", color="ciudad")

fig.update_traces(
    hovertemplate=(
        "<b>%{customdata[0]}</b><br>"
        "Edad: %{x}<br>"
        "Salario: $%{y:,.0f}<br>"
        "<extra>%{marker.color}</extra>"
    ),
    customdata=df[["nombre"]].values
)
fig.show()
```

---

## Paletas de color

```python
# Paletas cuantitativas (secuenciales)
px.colors.sequential.Viridis
px.colors.sequential.Blues

# Paletas divergentes
px.colors.diverging.RdBu

# Paletas categóricas
px.colors.qualitative.Plotly    # 10 colores
px.colors.qualitative.D3        # estilo D3.js

# Usar en una figura
fig = px.scatter(df, x="x", y="y", color="grupo",
                 color_discrete_sequence=px.colors.qualitative.D3)
```

---

## Ver también

- [[04_matplotlib_seaborn]] — versión estática de los mismos gráficos
- [[06_dash]] — convertir figuras Plotly en dashboards web
- [[03_eda]] — EDA con visualizaciones interactivas
