---
aliases: [dash, dashboards, aplicaciones web, callbacks]
tags: [dash, plotly, dashboards, web]
fase: 2
tema: Dash — Dashboards interactivos
libs: [dash, plotly, pandas]
---

# 06 — Dash: Dashboards Interactivos

← [[05_plotly]] | [[README|📊 Fase 2]]

---

## ¿Qué es Dash?

> [!NOTE]
> Dash es un framework de Python para construir aplicaciones web analíticas **sin escribir JavaScript**. Usa React internamente, Plotly para los gráficos, y un sistema de callbacks reactivos para la interactividad.

```bash
pip install dash dash-bootstrap-components
```

---

## Estructura de una app Dash

```python
from dash import Dash, dcc, html, Input, Output, callback
import plotly.express as px
import pandas as pd

# 1. Crear la app
app = Dash(__name__)

# 2. Layout — estructura HTML + componentes
app.layout = html.Div([
    html.H1("Mi Dashboard"),
    dcc.Dropdown(id="dd-ciudad", options=["CDMX","GDL","MTY"], value="CDMX"),
    dcc.Graph(id="grafico")
])

# 3. Callback — lógica reactiva
@callback(
    Output("grafico", "figure"),   # qué actualizar
    Input("dd-ciudad", "value")    # qué escuchar
)
def actualizar_grafico(ciudad):
    df_filtrado = df[df["ciudad"] == ciudad]
    return px.histogram(df_filtrado, x="salario", title=f"Salarios en {ciudad}")

# 4. Correr
if __name__ == "__main__":
    app.run(debug=True)
```

---

## Componentes esenciales

```python
from dash import dcc, html

# ── Controles ───────────────────────────────────────────────────

# Dropdown
dcc.Dropdown(
    id="mi-dropdown",
    options=[{"label": "CDMX", "value": "cdmx"},
             {"label": "GDL",  "value": "gdl"}],
    value="cdmx",
    multi=True,          # selección múltiple
    clearable=False
)

# Slider
dcc.Slider(id="slider-edad", min=18, max=65, step=1, value=30,
           marks={18:"18", 40:"40", 65:"65"})

dcc.RangeSlider(id="rango", min=0, max=100, value=[20, 80])

# RadioItems y Checklist
dcc.RadioItems(id="radio", options=["A","B","C"], value="A",
               inline=True)
dcc.Checklist(id="check", options=["X","Y","Z"], value=["X"])

# Input de texto
dcc.Input(id="input", type="text", placeholder="Buscar...", debounce=True)

# DatePickerRange
dcc.DatePickerRange(id="fechas", start_date="2023-01-01", end_date="2023-12-31")

# ── Gráfico ─────────────────────────────────────────────────────
dcc.Graph(id="mi-grafico", config={"displayModeBar": True})

# ── Almacenamiento en cliente (sin backend) ─────────────────────
dcc.Store(id="datos-store", storage_type="session")
```

---

## Callbacks — patrones comunes

```python
from dash import callback, Input, Output, State, ctx, no_update

# ── Múltiples inputs ────────────────────────────────────────────
@callback(
    Output("grafico", "figure"),
    Input("dd-ciudad", "value"),
    Input("slider-edad", "value"),
)
def actualizar(ciudad, edad_min):
    df_f = df[(df["ciudad"] == ciudad) & (df["edad"] >= edad_min)]
    return px.scatter(df_f, x="edad", y="salario")


# ── State — leer sin disparar ───────────────────────────────────
@callback(
    Output("output", "children"),
    Input("boton", "n_clicks"),
    State("input-texto", "value"),   # se lee pero no dispara
    prevent_initial_call=True
)
def al_click(n_clicks, texto):
    return f"Buscando: {texto}"


# ── ctx.triggered_id — saber qué input disparó ─────────────────
@callback(
    Output("resultado", "children"),
    Input("btn-1", "n_clicks"),
    Input("btn-2", "n_clicks"),
    prevent_initial_call=True
)
def cual_boton(n1, n2):
    if ctx.triggered_id == "btn-1":
        return "Botón 1"
    return "Botón 2"


# ── no_update — no cambiar la salida ───────────────────────────
@callback(
    Output("grafico", "figure"),
    Input("dd", "value")
)
def filtrar(valor):
    if valor is None:
        return no_update   # no cambiar nada
    return px.bar(df[df["tipo"] == valor], x="x", y="y")
```

---

## Layout con Bootstrap

```python
import dash_bootstrap_components as dbc

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H1("Dashboard de Ventas"), width=12)
    ]),
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Filtros"),
                dbc.CardBody([
                    dbc.Label("Ciudad"),
                    dcc.Dropdown(id="dd-ciudad", options=["CDMX","GDL"]),
                    dbc.Label("Rango de fechas", className="mt-2"),
                    dcc.DatePickerRange(id="fechas")
                ])
            ])
        ], width=3),
        dbc.Col([
            dcc.Graph(id="grafico-principal"),
        ], width=9)
    ]),
    dbc.Row([
        dbc.Col(dcc.Graph(id="hist-salario"), width=6),
        dbc.Col(dcc.Graph(id="bar-ciudad"), width=6)
    ])
], fluid=True)
```

---

## Ejemplo completo — Dashboard EDA

```python
from dash import Dash, dcc, html, Input, Output, callback
import plotly.express as px
import pandas as pd
import dash_bootstrap_components as dbc

# Datos de ejemplo
df = px.data.iris()

app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])

app.layout = dbc.Container([
    html.H2("EDA Interactivo — Iris Dataset", className="my-3"),
    dbc.Row([
        dbc.Col(dcc.Dropdown(
            id="dd-x", options=df.columns[:4].tolist(),
            value="sepal_length", clearable=False
        ), width=3),
        dbc.Col(dcc.Dropdown(
            id="dd-y", options=df.columns[:4].tolist(),
            value="petal_length", clearable=False
        ), width=3),
    ], className="mb-3"),
    dbc.Row([
        dbc.Col(dcc.Graph(id="scatter"), width=8),
        dbc.Col(dcc.Graph(id="hist"),    width=4)
    ])
], fluid=True)

@callback(
    Output("scatter", "figure"),
    Output("hist", "figure"),
    Input("dd-x", "value"),
    Input("dd-y", "value")
)
def actualizar(x_col, y_col):
    fig_scatter = px.scatter(df, x=x_col, y=y_col, color="species",
                             title=f"{x_col} vs {y_col}")
    fig_hist = px.histogram(df, x=x_col, color="species",
                            barmode="overlay", opacity=0.7)
    return fig_scatter, fig_hist

if __name__ == "__main__":
    app.run(debug=True, port=8050)
```

> [!TIP]
> Para correr en Jupyter Notebook agrega `jupyter_mode="inline"` a `app.run()`. Para desplegar en producción usa **Gunicorn**: `gunicorn app:server`.

---

## Cuándo usar Dash vs. otras alternativas

| Herramienta | Cuándo usar |
|-------------|-------------|
| **Dash** | App compleja con múltiples filtros, callbacks, lógica custom |
| **Streamlit** | Prototipo rápido, exploración personal, menos código |
| **Panel** | Si ya usas HoloViews o bokeh |
| **Plotly html** | Compartir una figura única sin servidor |

---

## Ver también

- [[05_plotly]] — las figuras que alimentan los dashboards
- [[02_pandas]] — transformaciones de datos en los callbacks
- [[03_eda]] — convertir un análisis exploratorio en un dashboard
