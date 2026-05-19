---
aliases: [preprocesamiento, pipeline, sklearn, escalado, encoding, imputación]
tags: [sklearn, preprocesamiento, pipeline, machine-learning]
fase: 4
tema: Preprocesamiento y Pipelines
libs: [sklearn, pandas, numpy]
---

# 01 — Preprocesamiento & Pipelines

← [[../INDEX|🏠 Home]] | [[README|🤖 Fase 4]] | Siguiente: [[02_supervisado]] →

---

## ¿Por qué los pipelines son esenciales?

> [!WARNING]
> **Data leakage** es el error más común en ML: aprender estadísticas del conjunto de test antes de evaluar. Si escalas con la media de todo el dataset (train+test), estás haciendo trampa — el modelo "vio" información del test al entrenarse. Los pipelines de sklearn previenen esto aplicando fit solo en train.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
```

---

## Escalado de features

```python
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    Normalizer, MaxAbsScaler
)

X = np.array([[1., -1., 2.],
              [2.,  0., 0.],
              [0.,  1., -1.]])

# StandardScaler: z = (x - μ) / σ  → media=0, std=1
sc = StandardScaler()
X_std = sc.fit_transform(X)
# sc.mean_, sc.scale_ guardan los parámetros aprendidos

# MinMaxScaler: x' = (x - min) / (max - min) → [0, 1]
mms = MinMaxScaler(feature_range=(0, 1))
X_mm = mms.fit_transform(X)

# RobustScaler: usa mediana e IQR → resistente a outliers
rs = RobustScaler()
X_rob = rs.fit_transform(X)
```

> [!TIP]
> **¿Cuál usar?**
> - `StandardScaler`: por defecto para regresión/SVM/redes neuronales
> - `MinMaxScaler`: cuando necesitas valores en [0,1] (ej. imágenes)
> - `RobustScaler`: cuando hay outliers significativos
> - Árboles y bosques: **no necesitan escalado**

---

## Codificación de variables categóricas

```python
from sklearn.preprocessing import (
    OrdinalEncoder, OneHotEncoder, LabelEncoder
)

# OrdinalEncoder — para categóricas con orden
oe = OrdinalEncoder(categories=[["bajo","medio","alto"]])
oe.fit_transform([["bajo"],["alto"],["medio"]])
# [[0.], [2.], [1.]]

# OneHotEncoder — para categóricas sin orden (nominal)
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore",
                    drop="first")   # drop="first" evita multicolinealidad
ohe.fit_transform([["rojo"],["verde"],["azul"],["rojo"]])
# categories_: [['azul', 'rojo', 'verde']]

# LabelEncoder — solo para y (target), nunca para features
le = LabelEncoder()
le.fit_transform(["perro","gato","perro","pez"])
# [1, 0, 1, 2]
```

```python
# TargetEncoder — encode categorías por la media del target (más potente)
from sklearn.preprocessing import TargetEncoder

te = TargetEncoder(smooth="auto")
# Solo en pipeline: fit en train, transform en test
```

---

## Imputación de valores faltantes

```python
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer

# SimpleImputer — estrategias básicas
imp_mean   = SimpleImputer(strategy="mean")       # numérico
imp_median = SimpleImputer(strategy="median")     # numérico + robusto
imp_mode   = SimpleImputer(strategy="most_frequent")  # categórico
imp_const  = SimpleImputer(strategy="constant", fill_value=0)

# KNNImputer — imputa con el promedio de los k vecinos más cercanos
knn_imp = KNNImputer(n_neighbors=5)

# IterativeImputer — modela cada feature con las demás (MICE)
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
iter_imp = IterativeImputer(max_iter=10, random_state=42)
```

> [!TIP]
> Para features numéricas con datos MCAR/MAR: `KNNImputer` suele superar a `SimpleImputer`. Para datos categóricos con pocos NA: `most_frequent`. Para datasets grandes: `SimpleImputer(median)` es suficiente y mucho más rápido.

---

## Transformaciones de distribución

```python
from sklearn.preprocessing import (
    PowerTransformer, QuantileTransformer, FunctionTransformer
)
import numpy as np

# PowerTransformer — acerca a normalidad (Yeo-Johnson o Box-Cox)
pt = PowerTransformer(method="yeo-johnson")   # funciona con negativos
# method="box-cox" requiere datos > 0

# QuantileTransformer — fuerza distribución uniforme o normal
qt = QuantileTransformer(output_distribution="normal", n_quantiles=500)

# FunctionTransformer — función personalizada
log_transform = FunctionTransformer(np.log1p, inverse_func=np.expm1)
```

---

## ColumnTransformer — diferentes transformaciones por columna

> [!NOTE]
> En datasets reales hay columnas numéricas y categóricas mezcladas. `ColumnTransformer` aplica transformaciones distintas a cada grupo de columnas y las concatena al final.

```python
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Definir grupos de columnas
num_cols = ["edad", "salario", "antiguedad"]
cat_cols = ["ciudad", "departamento"]

# Pipelines por tipo
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# Combinar
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols),
], remainder="drop")   # "passthrough" para pasar las demás sin tocar
```

---

## Pipeline completo — el patrón central

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

# Datos de ejemplo
X, y = make_classification(n_samples=1000, n_features=10,
                            n_informative=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Pipeline: preprocesamiento + modelo
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=1000, random_state=42))
])

# fit solo aprende del train (no hay leakage)
pipe.fit(X_train, y_train)

# predict y score usan los parámetros aprendidos en train
print(f"Accuracy test: {pipe.score(X_test, y_test):.4f}")

# Acceder a pasos individuales
pipe["scaler"].mean_        # parámetros del scaler
pipe["clf"].coef_           # coeficientes del modelo
```

```python
# Pipeline con ColumnTransformer + modelo
pipe_completo = Pipeline([
    ("prep", preprocessor),
    ("clf",  LogisticRegression(max_iter=1000))
])

# Todo en una línea:
pipe_completo.fit(X_train, y_train)
pipe_completo.predict_proba(X_test)[:5]
```

---

## Feature Engineering

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_classif, RFE

# Polinomiales — capturar interacciones
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
# Con degree=2 y 3 features: x1, x2, x3, x1², x1x2, x1x3, x2², x2x3, x3²

# Selección univariada — top k features más correladas con y
selector = SelectKBest(score_func=f_classif, k=5)

# Eliminación recursiva (con un modelo)
from sklearn.linear_model import LogisticRegression
rfe = RFE(estimator=LogisticRegression(), n_features_to_select=5)
```

```python
# En pipeline
pipe_feat = Pipeline([
    ("scaler", StandardScaler()),
    ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
    ("select", SelectKBest(f_classif, k=10)),
    ("clf",    LogisticRegression())
])
```

---

## `set_output` — DataFrames en lugar de arrays

> [!TIP]
> Desde sklearn 1.2 puedes hacer que los transformadores devuelvan DataFrames en lugar de arrays numpy, conservando los nombres de columnas. Muy útil para inspección.

```python
from sklearn import set_config
set_config(transform_output="pandas")   # global

# O por transformador
sc = StandardScaler().set_output(transform="pandas")
sc.fit_transform(df_train)  # → DataFrame con nombres de columna
```

---

## Guardar y cargar pipelines

```python
import joblib

# Guardar pipeline entrenado
joblib.dump(pipe, "modelo_pipeline.pkl")

# Cargar y predecir
pipe_cargado = joblib.load("modelo_pipeline.pkl")
pipe_cargado.predict(X_test)
```

---

## Ver también

- [[02_supervisado]] — modelos que van al final del pipeline
- [[04_evaluacion]] — cómo evaluar el pipeline completo
- [[05_tuning]] — GridSearchCV sobre hiperparámetros del pipeline
- [[../03_computo_cientifico/02_scipy_optimize|SciPy Optimize]] — los modelos de sklearn usan optimización internamente
