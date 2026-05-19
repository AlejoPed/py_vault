---
aliases: [matplotlib, seaborn, visualización estática, plots, figuras]
tags: [matplotlib, seaborn, visualizacion, ciencia-de-datos]
fase: 2
tema: Matplotlib y Seaborn — visualización estática
libs: [matplotlib, seaborn, numpy, pandas]
---

# 04 — Matplotlib & Seaborn

← [[03_eda]] | [[README|📊 Fase 2]] | Siguiente: [[05_plotly]] →

---

## La arquitectura de Matplotlib

> [!NOTE]
> Matplotlib tiene dos interfaces: **pyplot** (estilo MATLAB, rápido para exploración) y **API orientada a objetos** (explícita, recomendada para figuras complejas o publicaciones).

```python
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns
```

---

## Figura y Axes — conceptos clave

```python
# La forma correcta: crear figura y axes explícitamente
fig, ax = plt.subplots(figsize=(8, 5))   # retorna Figure y Axes

ax.plot([1, 2, 3], [4, 5, 6])
ax.set_title("Mi título")
ax.set_xlabel("Eje X")
ax.set_ylabel("Eje Y")

plt.tight_layout()
plt.show()

# plt.savefig (ANTES de show)
fig.savefig("figura.png", dpi=150, bbox_inches="tight")
fig.savefig("figura.svg")   # vectorial para publicación
```

> [!TIP]
> Siempre usa `fig, ax = plt.subplots()` en lugar de `plt.plot()` directo. Con `ax` tienes control total y puedes componer subplots fácilmente.

---

## Tipos de gráficos esenciales

```python
x = np.linspace(0, 2*np.pi, 100)
y = np.sin(x)
y2 = np.cos(x)

fig, ax = plt.subplots()

# Líneas
ax.plot(x, y, color="#2563eb", linewidth=2, linestyle="-",
        marker="o", markersize=3, label="sin(x)")
ax.plot(x, y2, color="#dc2626", linewidth=2, linestyle="--", label="cos(x)")

# Área rellena
ax.fill_between(x, y, y2, where=(y > y2), alpha=0.2, color="#2563eb")

ax.legend()
ax.grid(True, alpha=0.3)
ax.axhline(0, color="black", linewidth=0.8)
```

```python
rng = np.random.default_rng(42)
datos = rng.normal(50, 15, 300)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Histograma
axes[0].hist(datos, bins=30, color="#2563eb", edgecolor="white", alpha=0.8)
axes[0].set_title("Histograma")

# Scatter
x2 = rng.normal(0, 1, 200)
y2 = 2*x2 + rng.normal(0, 0.5, 200)
axes[1].scatter(x2, y2, alpha=0.5, s=20, c=x2, cmap="viridis")
axes[1].set_title("Scatter")

# Barras
categorias = ["A", "B", "C", "D"]
valores = rng.integers(10, 100, 4)
axes[2].bar(categorias, valores, color=["#2563eb","#16a34a","#dc2626","#d97706"])
axes[2].set_title("Barras")

plt.tight_layout()
plt.show()
```

---

## Subplots avanzados con `gridspec`

```python
from matplotlib.gridspec import GridSpec

fig = plt.figure(figsize=(12, 8))
gs = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.3)

ax1 = fig.add_subplot(gs[0, :2])   # fila 0, columnas 0-1
ax2 = fig.add_subplot(gs[0, 2])    # fila 0, columna 2
ax3 = fig.add_subplot(gs[1, :])    # fila 1, todas las columnas

ax1.set_title("Gráfico grande izquierda")
ax2.set_title("Gráfico pequeño derecha")
ax3.set_title("Gráfico ancho inferior")

plt.show()
```

---

## Estilo y temas

```python
# Ver estilos disponibles
plt.style.available

# Estilos recomendados
plt.style.use("seaborn-v0_8-whitegrid")   # limpio para datos
plt.style.use("ggplot")                   # inspirado en R
plt.style.use("dark_background")          # para presentaciones oscuras

# Configuración global
mpl.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
})

# Context manager — aplica solo dentro del bloque
with plt.style.context("seaborn-v0_8-poster"):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    plt.show()
```

---

## Seaborn — estadística visual

> [!NOTE]
> Seaborn está construido sobre Matplotlib y produce figuras estadísticamente informativas con menos código. Entiende DataFrames nativamente.

```python
sns.set_theme(style="whitegrid", palette="tab10", font_scale=1.1)
```

### Distribuciones

```python
# histplot — histograma + KDE
sns.histplot(data=df, x="edad", kde=True, bins=30)

# kdeplot — solo densidad
sns.kdeplot(data=df, x="salario", hue="ciudad", fill=True, alpha=0.4)

# boxplot y violinplot
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df, x="ciudad", y="salario", ax=axes[0])
sns.violinplot(data=df, x="ciudad", y="salario", inner="quart", ax=axes[1])
```

### Relaciones

```python
# scatterplot con regresión
sns.lmplot(data=df, x="edad", y="salario", hue="ciudad",
           scatter_kws={"alpha": 0.5}, line_kws={"linewidth": 2})

# regplot — versión axes-level
fig, ax = plt.subplots()
sns.regplot(data=df, x="edad", y="salario", ax=ax,
            scatter_kws={"alpha": 0.4}, ci=95)

# pairplot — todas las relaciones
sns.pairplot(df.select_dtypes("number"), diag_kind="kde", plot_kws={"alpha": 0.5})
```

### Matrices de correlación

```python
corr = df.select_dtypes("number").corr()

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr,
            annot=True, fmt=".2f",
            cmap="RdBu_r", center=0,
            vmin=-1, vmax=1,
            mask=np.triu(np.ones_like(corr, dtype=bool)),
            linewidths=0.5,
            ax=ax)
ax.set_title("Correlaciones")
plt.tight_layout()
```

### Categóricas

```python
# barplot con intervalos de confianza
sns.barplot(data=df, x="ciudad", y="salario", errorbar="ci", capsize=0.2)

# countplot — frecuencias
sns.countplot(data=df, x="ciudad", order=df["ciudad"].value_counts().index)

# stripplot / swarmplot — puntos individuales
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.stripplot(data=df, x="ciudad", y="salario", jitter=True, alpha=0.5, ax=axes[0])
sns.swarmplot(data=df, x="ciudad", y="salario", ax=axes[1])  # sin solapamiento
```

---

## FacetGrid — replicar por subgrupos

```python
# Mismo gráfico repetido por cada valor de una variable
g = sns.FacetGrid(df, col="ciudad", col_wrap=2, height=4, sharex=False)
g.map_dataframe(sns.histplot, x="salario", kde=True)
g.set_titles(col_template="{col_name}")
g.add_legend()
plt.show()
```

---

## Colormaps — elegir el correcto

> [!TIP]
> Elegir el colormap correcto hace la diferencia entre una visualización que comunica y una que engaña.

| Tipo | Cuándo usar | Ejemplos |
|------|-------------|---------|
| **Secuencial** | Variable continua de bajo a alto | `viridis`, `plasma`, `Blues` |
| **Divergente** | Valores alrededor de un centro (ej. correlación) | `RdBu_r`, `coolwarm`, `bwr` |
| **Cualitativo** | Categorías sin orden | `tab10`, `Set1`, `Paired` |

```python
# Paleta de colores coherente para un proyecto
colores_proyecto = sns.color_palette("tab10", n_colors=8)
sns.set_palette(colores_proyecto)
```

---

## Figura publicable — ejemplo completo

```python
rng = np.random.default_rng(42)
df_pub = pd.DataFrame({
    "x": rng.normal(0, 1, 200),
    "y": rng.normal(0, 1, 200),
    "grupo": rng.choice(["Control", "Tratamiento"], 200)
})

fig, ax = plt.subplots(figsize=(7, 5))

for grupo, color in zip(["Control", "Tratamiento"], ["#2563eb", "#dc2626"]):
    sub = df_pub[df_pub["grupo"] == grupo]
    ax.scatter(sub["x"], sub["y"], c=color, label=grupo,
               alpha=0.6, edgecolors="white", linewidths=0.5, s=60)

ax.set_xlabel("Variable X", fontsize=12)
ax.set_ylabel("Variable Y", fontsize=12)
ax.set_title("Distribución por grupo", fontsize=14, fontweight="bold")
ax.legend(frameon=True, framealpha=0.9)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig("figura_publicable.pdf", bbox_inches="tight")
plt.show()
```

---

## Ver también

- [[03_eda]] — las visualizaciones en contexto de análisis
- [[05_plotly]] — versión interactiva de estos gráficos
- [[../04_machine_learning/README|Fase 4]] — curvas ROC, matrices de confusión, importancia de features
