---
aliases: [EDA, análisis exploratorio, datos faltantes, outliers, correlación]
tags: [pandas, numpy, EDA, analisis-datos, ciencia-de-datos]
fase: 2
tema: EDA — Análisis Exploratorio de Datos
libs: [pandas, numpy, matplotlib, seaborn]
---

# 03 — EDA: Análisis Exploratorio de Datos

← [[02_pandas]] | [[README|📊 Fase 2]] | Siguiente: [[04_matplotlib_seaborn]] →

---

## ¿Qué es y por qué importa?

> [!NOTE]
> EDA es el proceso de entender tus datos **antes** de modelar. Revela distribuciones, relaciones, anomalías y errores de calidad que, si se ignoran, producen modelos incorrectos. No existe buen modelo sin buen EDA.

---

## El workflow de EDA

```mermaid
graph LR
    A[Cargar datos] --> B[Inspección inicial]
    B --> C[Calidad: NaN, dtypes, duplicados]
    C --> D[Distribuciones univariadas]
    D --> E[Relaciones bivariadas]
    E --> F[Outliers]
    F --> G[Conclusiones y limpieza]
```

---

## 1. Inspección inicial

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("datos.csv")

# Vista general
print(f"Forma: {df.shape}")
print(f"Memoria: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
df.dtypes
df.head()
df.sample(5)
df.describe(include="all")
```

---

## 2. Calidad de los datos

```python
# ── NaN ─────────────────────────────────────────────────────────
nulos = df.isna().sum().sort_values(ascending=False)
pct_nulos = (df.isna().mean() * 100).round(2)
resumen_nulos = pd.DataFrame({"n": nulos, "pct": pct_nulos})
resumen_nulos[resumen_nulos["n"] > 0]

# ── Duplicados ──────────────────────────────────────────────────
n_dup = df.duplicated().sum()
print(f"Duplicados: {n_dup} ({n_dup/len(df)*100:.1f}%)")
df[df.duplicated(keep=False)]   # ver todos los duplicados

# ── Dtypes problemáticos ────────────────────────────────────────
# Columna numérica guardada como string
df["precio"] = pd.to_numeric(df["precio"], errors="coerce")

# Fechas como string
df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")

# ── Valores únicos en categóricas ──────────────────────────────
for col in df.select_dtypes("object").columns:
    print(f"\n{col}: {df[col].nunique()} únicos")
    print(df[col].value_counts().head(10))
```

---

## 3. Distribuciones univariadas

```python
# ── Variables numéricas ─────────────────────────────────────────
numericas = df.select_dtypes("number").columns

fig, axes = plt.subplots(len(numericas), 2, figsize=(12, 4*len(numericas)))
for i, col in enumerate(numericas):
    # Histograma + KDE
    df[col].dropna().hist(ax=axes[i,0], bins=30, edgecolor="white")
    axes[i,0].set_title(f"{col} — histograma")

    # Boxplot
    df.boxplot(column=col, ax=axes[i,1])
    axes[i,1].set_title(f"{col} — boxplot")

plt.tight_layout()
plt.show()

# ── Estadísticas de forma ──────────────────────────────────────
from scipy import stats

for col in numericas:
    data = df[col].dropna()
    print(f"\n{col}:")
    print(f"  Asimetría (skew):   {data.skew():.3f}")
    print(f"  Curtosis (kurt):    {data.kurtosis():.3f}")
    stat, p = stats.normaltest(data)
    print(f"  Test normalidad:    p={p:.4f} ({'normal' if p > 0.05 else 'NO normal'})")
```

---

## 4. Outliers

```python
def detectar_outliers_iqr(df: pd.DataFrame, col: str) -> pd.Series:
    """Detecta outliers con el método IQR."""
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return (df[col] < lower) | (df[col] > upper)

def resumen_outliers(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for col in df.select_dtypes("number").columns:
        mask = detectar_outliers_iqr(df, col)
        filas.append({
            "columna": col,
            "n_outliers": mask.sum(),
            "pct": f"{mask.mean()*100:.1f}%"
        })
    return pd.DataFrame(filas).set_index("columna")

resumen_outliers(df)
```

> [!TIP]
> El método IQR es robusto para distribuciones asimétricas. Para distribuciones aproximadamente normales puedes usar z-score (|z| > 3). Nunca elimines outliers sin entender su origen — a veces son los datos más interesantes.

---

## 5. Relaciones bivariadas

```python
# ── Numéricas vs numéricas — correlación ──────────────────────
corr = df.select_dtypes("number").corr()

plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))   # solo triángulo inferior
sns.heatmap(corr,
            mask=mask,
            annot=True, fmt=".2f",
            cmap="RdBu_r", center=0,
            vmin=-1, vmax=1,
            linewidths=0.5)
plt.title("Matriz de correlación")
plt.tight_layout()
plt.show()

# Pares con alta correlación
umbral = 0.8
pairs = (corr.abs()
         .unstack()
         .reset_index()
         .rename(columns={0: "corr"})
         .query("level_0 != level_1 and corr > @umbral")
         .sort_values("corr", ascending=False))
print(pairs)

# ── Scatter matrix ─────────────────────────────────────────────
pd.plotting.scatter_matrix(df.select_dtypes("number"), figsize=(12, 12),
                            diagonal="kde", alpha=0.5)
plt.show()

# ── Numérica vs categórica ─────────────────────────────────────
fig, axes = plt.subplots(1, len(categoricas), figsize=(5*len(categoricas), 4))
for ax, cat in zip(axes, categoricas):
    df.boxplot(column="target", by=cat, ax=ax)
    ax.set_title(f"target por {cat}")
plt.suptitle("")
plt.tight_layout()
plt.show()
```

---

## 6. Función de reporte rápido

```python
def eda_rapido(df: pd.DataFrame) -> None:
    """Imprime un reporte compacto de EDA."""
    print("=" * 60)
    print(f"FORMA: {df.shape[0]:,} filas × {df.shape[1]} columnas")
    print(f"MEMORIA: {df.memory_usage(deep=True).sum()/1e6:.1f} MB")
    print(f"DUPLICADOS: {df.duplicated().sum()}")

    print("\n── NULOS ───────────────────────────────────")
    nulos = df.isna().sum()
    nulos = nulos[nulos > 0]
    if len(nulos):
        for col, n in nulos.items():
            print(f"  {col}: {n} ({n/len(df)*100:.1f}%)")
    else:
        print("  Ninguno ✓")

    print("\n── DTYPES ──────────────────────────────────")
    for dtype, cols in df.columns.groupby(df.dtypes):
        print(f"  {dtype}: {list(cols)}")

    print("\n── NUMÉRICAS ───────────────────────────────")
    print(df.describe().round(2).to_string())

    print("\n── CATEGÓRICAS ─────────────────────────────")
    for col in df.select_dtypes(["object", "category"]).columns:
        print(f"  {col}: {df[col].nunique()} únicos — top: {df[col].value_counts().index[:3].tolist()}")


eda_rapido(df)
```

---

## 7. Limpieza — checklist

> [!NOTE]
> El resultado del EDA es un plan de limpieza. Documenta cada decisión.

```python
df_limpio = (
    df
    # 1. Eliminar duplicados exactos
    .drop_duplicates()
    # 2. Corregir dtypes
    .assign(fecha=lambda d: pd.to_datetime(d["fecha"]),
            precio=lambda d: pd.to_numeric(d["precio"], errors="coerce"))
    # 3. Imputar NaN (decisión basada en EDA)
    .assign(edad=lambda d: d["edad"].fillna(d["edad"].median()),
            ciudad=lambda d: d["ciudad"].fillna("Desconocida"))
    # 4. Tratar outliers (aquí los recortamos con clipping)
    .assign(precio=lambda d: d["precio"].clip(
        lower=d["precio"].quantile(0.01),
        upper=d["precio"].quantile(0.99)
    ))
    # 5. Renombrar columnas a snake_case
    .rename(columns=str.lower)
    .rename(columns=lambda c: c.replace(" ", "_"))
    # 6. Reset index limpio
    .reset_index(drop=True)
)
```

---

## Ver también

- [[02_pandas]] — las herramientas usadas en EDA
- [[04_matplotlib_seaborn]] — visualizaciones detalladas de distribuciones
- [[../04_machine_learning/01_preprocesamiento|Fase 4 — Preprocesamiento]] — el EDA informa las decisiones de preprocesamiento
