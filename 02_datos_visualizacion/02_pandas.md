---
aliases: [pandas, DataFrame, Series, groupby, merge, loc, iloc]
tags: [pandas, dataframes, ciencia-de-datos, datos]
fase: 2
tema: Pandas — DataFrames y Series
libs: [pandas, numpy]
---

# 02 — Pandas: DataFrames y Series

← [[01_numpy]] | [[README|📊 Fase 2]] | Siguiente: [[03_eda]] →

---

## Las dos estructuras centrales

> [!NOTE]
> **Series** = array 1D con índice etiquetado. **DataFrame** = tabla 2D = dict de Series con el mismo índice. Todo en pandas vive alrededor de estas dos estructuras.

```python
import pandas as pd
import numpy as np

# Series
s = pd.Series([10, 20, 30], index=["a", "b", "c"], name="valores")
s["b"]      # 20
s[1]        # 20 — también por posición

# DataFrame desde dict
df = pd.DataFrame({
    "nombre": ["Ana", "Luis", "Eva", "Carlos"],
    "edad":   [30, 25, 35, 28],
    "ciudad": ["CDMX", "GDL", "MTY", "CDMX"],
    "salario": [55000, 42000, 68000, 51000]
})
```

---

## Cargar y guardar datos

```python
# CSV
df = pd.read_csv("datos.csv")
df = pd.read_csv("datos.csv",
    sep=";",                    # separador
    encoding="utf-8",
    parse_dates=["fecha"],      # columnas a convertir en datetime
    index_col="id",             # columna como índice
    usecols=["a", "b", "c"],    # solo estas columnas
    nrows=1000,                 # solo primeras N filas
    na_values=["N/A", "?"]      # strings adicionales a tratar como NaN
)

# Excel
df = pd.read_excel("datos.xlsx", sheet_name="Hoja1")

# JSON, Parquet (más eficiente para datos grandes)
df = pd.read_json("datos.json")
df = pd.read_parquet("datos.parquet")

# Guardar
df.to_csv("resultado.csv", index=False)
df.to_parquet("resultado.parquet")
df.to_excel("resultado.xlsx", index=False, sheet_name="Datos")
```

---

## Exploración inicial del DataFrame

```python
df.shape            # (filas, columnas)
df.dtypes           # tipo de cada columna
df.info()           # resumen: dtypes + valores no-null
df.describe()       # estadísticas de columnas numéricas
df.describe(include="all")  # incluye categóricas

df.head(5)          # primeras 5 filas
df.tail(3)          # últimas 3 filas
df.sample(5)        # 5 filas aleatorias

df.columns          # índice de columnas
df.index            # índice de filas
df.nunique()        # valores únicos por columna
df.value_counts()   # solo para Series
```

---

## Selección: `loc` vs `iloc`

> [!NOTE]
> `loc` usa **etiquetas** (nombres de filas/columnas). `iloc` usa **posiciones enteras** (0-based). Son las dos formas primarias de selección — aprender la diferencia evita bugs sutiles.

```python
df = pd.DataFrame({
    "A": [10, 20, 30, 40],
    "B": [100, 200, 300, 400]
}, index=["w", "x", "y", "z"])

# loc — por etiqueta
df.loc["x"]           # fila "x" como Serie
df.loc["x":"y"]       # filas "x" a "y" (INCLUYE el final)
df.loc["x", "A"]      # valor específico: fila "x", col "A"
df.loc["w":"y", "A"]  # submatriz con etiquetas

# iloc — por posición
df.iloc[1]            # fila en posición 1 (= "x")
df.iloc[1:3]          # filas posición 1 a 2 (NO incluye el 3)
df.iloc[0, 1]         # posición (0,1) = "w", "B" = 100
df.iloc[[0, 2], :]    # filas 0 y 2

# Selección de columnas (más directa)
df["A"]               # columna A como Serie
df[["A", "B"]]        # varias columnas → DataFrame
```

> [!WARNING]
> `df["x":"y"]` (sin loc) usa posiciones como iloc para filas, pero etiquetas para columnas. Es confuso — úsa siempre `loc` o `iloc` explícitamente para selección de filas.

---

## Filtrado booleano

```python
# Condición simple
df[df["edad"] > 30]

# Múltiples condiciones — usar & | ~ con paréntesis obligatorios
df[(df["edad"] > 25) & (df["ciudad"] == "CDMX")]
df[(df["ciudad"] == "CDMX") | (df["ciudad"] == "GDL")]
df[~(df["ciudad"] == "MTY")]    # negación

# isin — múltiples valores
df[df["ciudad"].isin(["CDMX", "GDL"])]

# between — rango inclusivo
df[df["salario"].between(45000, 65000)]

# query — sintaxis más limpia para filtros complejos
df.query("edad > 25 and ciudad == 'CDMX'")
df.query("salario > @umbral")   # @ para variables externas
```

---

## Operaciones sobre columnas

```python
# Crear / modificar columna
df["salario_anual"] = df["salario"] * 12
df["nombre_upper"] = df["nombre"].str.upper()

# apply — función fila por fila o columna por columna
df["categoria"] = df["salario"].apply(lambda x: "alto" if x > 55000 else "normal")

# apply sobre filas (axis=1) — más lento, usar con moderación
df["resumen"] = df.apply(lambda row: f"{row['nombre']} ({row['ciudad']})", axis=1)

# assign — encadenable (no modifica el original)
df_nuevo = (df
    .assign(salario_anual=lambda d: d["salario"] * 12)
    .assign(bono=lambda d: d["salario_anual"] * 0.1)
)

# Eliminar columnas
df.drop(columns=["salario_anual"])            # no modifica original
df.drop(columns=["salario_anual"], inplace=True)  # modifica en lugar
```

---

## Métodos de strings (`.str`)

```python
s = df["nombre"]

s.str.lower()
s.str.upper()
s.str.strip()
s.str.replace("Ana", "Anna")
s.str.contains("a", case=False)    # → booleano (mask)
s.str.startswith("A")
s.str.split(" ", expand=True)      # split → varias columnas
s.str.len()
s.str.extract(r"(\d+)")            # regex → captura grupos
```

---

## Valores faltantes (NaN)

```python
df.isna()              # máscara booleana de NaN
df.isna().sum()        # conteo de NaN por columna
df.isna().mean()       # proporción de NaN por columna

# Eliminar
df.dropna()                         # filas con cualquier NaN
df.dropna(subset=["edad", "salario"]) # solo si NaN en esas cols
df.dropna(thresh=3)                 # mantener filas con >= 3 valores no-NaN

# Rellenar
df.fillna(0)                        # reemplazar con constante
df["edad"].fillna(df["edad"].mean()) # con media
df.fillna(method="ffill")           # forward fill (propagar hacia adelante)
df.fillna(method="bfill")           # backward fill

# Interpolación (para series temporales)
df["precio"].interpolate(method="linear")
```

---

## `groupby` — agregaciones por grupo

> [!NOTE]
> `groupby` es el patrón split-apply-combine: divide el DataFrame por grupos, aplica una función a cada grupo y combina los resultados.

```python
# Agregación simple
df.groupby("ciudad")["salario"].mean()
df.groupby("ciudad")["salario"].agg(["mean", "std", "count"])

# Múltiples columnas de agrupación
df.groupby(["ciudad", "categoria"])["salario"].mean()

# agg con funciones distintas por columna
df.groupby("ciudad").agg(
    salario_medio=("salario", "mean"),
    salario_max=("salario", "max"),
    n_empleados=("nombre", "count")
)

# transform — retorna resultado con el mismo índice (no reduce)
df["salario_vs_ciudad"] = df["salario"] - df.groupby("ciudad")["salario"].transform("mean")

# apply sobre grupos
def top_2(grupo):
    return grupo.nlargest(2, "salario")

df.groupby("ciudad").apply(top_2)
```

---

## `merge` y `join` — unir DataFrames

```python
empleados = pd.DataFrame({"id": [1,2,3], "nombre": ["Ana","Luis","Eva"]})
salarios  = pd.DataFrame({"id": [1,2,4], "salario": [5000, 4200, 6800]})

# merge — equivalente a SQL JOIN
pd.merge(empleados, salarios, on="id", how="inner")   # solo coincidencias
pd.merge(empleados, salarios, on="id", how="left")    # todos los empleados
pd.merge(empleados, salarios, on="id", how="right")   # todos los salarios
pd.merge(empleados, salarios, on="id", how="outer")   # todos de ambos

# Claves distintas en cada DataFrame
pd.merge(empleados, salarios, left_on="id", right_on="emp_id")

# concat — apilar DataFrames
pd.concat([df1, df2], axis=0, ignore_index=True)   # apilar filas
pd.concat([df1, df2], axis=1)                      # apilar columnas
```

---

## Pivot y reshape

```python
ventas = pd.DataFrame({
    "mes": ["ene","ene","feb","feb"],
    "producto": ["A","B","A","B"],
    "ventas": [100, 200, 150, 180]
})

# Pivot table
pt = ventas.pivot_table(
    values="ventas",
    index="mes",
    columns="producto",
    aggfunc="sum",
    fill_value=0
)

# Melt — de wide a long (inverso del pivot)
pd.melt(pt.reset_index(), id_vars="mes",
        value_vars=["A","B"],
        var_name="producto",
        value_name="ventas")
```

---

## Datos temporales

```python
# Parsear fechas
df["fecha"] = pd.to_datetime(df["fecha"])
df["fecha"] = pd.to_datetime(df["fecha"], format="%d/%m/%Y")

# Extraer componentes
df["año"]  = df["fecha"].dt.year
df["mes"]  = df["fecha"].dt.month
df["dia"]  = df["fecha"].dt.day
df["dow"]  = df["fecha"].dt.day_of_week   # 0=lunes

# Indexar por fecha
df = df.set_index("fecha")
df["2023"]                             # todo el año 2023
df["2023-06":"2023-08"]                # rango de meses
df.resample("M").mean()                # resample mensual
df.rolling(window=7).mean()           # media móvil 7 días
```

---

## Tipos de datos eficientes

> [!TIP]
> Cambiar los dtypes puede reducir el uso de memoria hasta 10×.

```python
# Ver uso de memoria
df.memory_usage(deep=True).sum() / 1e6   # en MB

# Columnas categóricas (strings repetidos → category ahorra mucho)
df["ciudad"] = df["ciudad"].astype("category")

# Enteros pequeños
df["edad"] = df["edad"].astype(np.int8)    # si valores < 128

# Floats de menor precisión
df["salario"] = df["salario"].astype(np.float32)

# Función de compresión automática
def reducir_memoria(df):
    for col in df.select_dtypes("float"):
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes("integer"):
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes("object"):
        if df[col].nunique() / len(df) < 0.5:
            df[col] = df[col].astype("category")
    return df
```

---

## Encadenamiento de operaciones (method chaining)

> [!TIP]
> El estilo de encadenamiento hace el código más legible y permite un flujo de trabajo sin variables intermedias.

```python
resultado = (
    pd.read_csv("datos.csv")
    .pipe(reducir_memoria)                           # función custom
    .dropna(subset=["edad", "salario"])
    .query("edad >= 18")
    .assign(salario_anual=lambda d: d["salario"] * 12)
    .groupby("ciudad")
    .agg(media_anual=("salario_anual", "mean"),
         n=("nombre", "count"))
    .sort_values("media_anual", ascending=False)
    .reset_index()
)
```

---

## Ver también

- [[01_numpy]] — pandas usa arrays numpy internamente
- [[03_eda]] — workflow completo de análisis exploratorio con pandas
- [[04_matplotlib_seaborn]] — visualizar DataFrames
- [[../04_machine_learning/README|Fase 4]] — sklearn consume DataFrames/arrays
