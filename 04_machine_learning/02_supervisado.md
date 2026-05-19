---
aliases: [modelos supervisados, regresión, clasificación, random forest, gradient boosting, SVM]
tags: [sklearn, supervisado, clasificacion, regresion, ensemble, machine-learning]
fase: 4
tema: Modelos Supervisados
libs: [sklearn, numpy, pandas]
---

# 02 — Modelos Supervisados

← [[01_preprocesamiento]] | [[README|🤖 Fase 4]] | Siguiente: [[03_no_supervisado]] →

---

## El contrato de la API de sklearn

> [!NOTE]
> Todos los modelos de sklearn comparten la misma interfaz: `fit(X, y)`, `predict(X)`, `score(X, y)`. Los clasificadores añaden `predict_proba(X)`. Esta consistencia permite intercambiar modelos en un pipeline sin cambiar el código.

```python
from sklearn.datasets import make_classification, make_regression
import numpy as np

# Dataset de clasificación binaria
X_clf, y_clf = make_classification(n_samples=1000, n_features=10,
                                    n_informative=6, random_state=42)
# Dataset de regresión
X_reg, y_reg = make_regression(n_samples=1000, n_features=8,
                                n_informative=5, noise=20, random_state=42)
```

---

## Modelos lineales

```python
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression, Ridge, Lasso, ElasticNet,
    SGDClassifier, SGDRegressor
)

# ── Regresión lineal ────────────────────────────────────────────
lr = LinearRegression()
lr.fit(X_reg, y_reg)
lr.coef_       # coeficientes
lr.intercept_  # intercepto

# Ridge — regularización L2 (reduce todos los coeficientes)
ridge = Ridge(alpha=1.0)   # alpha = λ (fuerza de regularización)

# Lasso — regularización L1 (hace coeficientes exactamente 0 → selección)
lasso = Lasso(alpha=0.1)

# ElasticNet — combinación L1 + L2
enet = ElasticNet(alpha=0.1, l1_ratio=0.5)  # 50% Lasso, 50% Ridge

# ── Regresión logística (clasificación) ────────────────────────
log_reg = LogisticRegression(
    C=1.0,               # C = 1/λ (inverso de regularización)
    penalty="l2",        # "l1", "l2", "elasticnet", None
    solver="lbfgs",      # "liblinear" para L1, "saga" para elasticnet
    max_iter=1000,
    multi_class="auto",  # one-vs-rest o multinomial automático
    random_state=42
)
log_reg.fit(X_clf, y_clf)
log_reg.predict_proba(X_clf[:3])   # probabilidades de cada clase
```

> [!TIP]
> Siempre empieza con regresión logística/lineal como baseline. Son rápidos, interpretables y sorprendentemente competitivos cuando los datos están bien preprocesados.

---

## Árboles de decisión

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

dt = DecisionTreeClassifier(
    max_depth=5,           # profundidad máxima (principal hiperparámetro)
    min_samples_split=20,  # mínimo de muestras para dividir un nodo
    min_samples_leaf=10,   # mínimo de muestras en hoja
    max_features=None,     # features a considerar en cada split
    criterion="gini",      # "entropy", "log_loss"
    random_state=42
)
dt.fit(X_clf, y_clf)

# Interpretar
print(export_text(dt, max_depth=3))

# Importancia de features
importancias = pd.Series(dt.feature_importances_,
                          index=[f"x{i}" for i in range(X_clf.shape[1])])
importancias.sort_values().plot.barh()
```

> [!WARNING]
> Los árboles sin restricciones hacen **overfitting severo** — un árbol sin `max_depth` memoriza los datos de entrenamiento. Siempre regulariza con `max_depth`, `min_samples_leaf` o `ccp_alpha`.

---

## Ensembles — la mejor relación potencia/esfuerzo

> [!NOTE]
> Los ensembles combinan múltiples modelos débiles para obtener uno fuerte. Son el estado del arte en datos tabulares.

### Random Forest

```python
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

rf = RandomForestClassifier(
    n_estimators=200,       # número de árboles
    max_depth=None,         # árboles profundos (bootstrap controla overfitting)
    max_features="sqrt",    # features por split ("sqrt" para clf, "log2", int, float)
    min_samples_leaf=1,
    bootstrap=True,
    oob_score=True,         # out-of-bag score (estimación gratis del error)
    n_jobs=-1,              # usar todos los núcleos
    random_state=42
)
rf.fit(X_clf, y_clf)
print(f"OOB score: {rf.oob_score_:.4f}")  # sin tocar el test set

# Importancia de features (por impureza)
rf.feature_importances_
```

### Gradient Boosting

```python
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier

# HistGradientBoosting — versión moderna, mucho más rápida, maneja NaN nativo
hgb = HistGradientBoostingClassifier(
    max_iter=300,            # número de boosting rounds
    learning_rate=0.05,      # shrinkage — más bajo = mejor generalización + más lento
    max_depth=4,             # profundidad de cada árbol
    min_samples_leaf=20,
    l2_regularization=0.1,
    early_stopping=True,     # parar cuando val_score no mejora
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42
)
hgb.fit(X_clf, y_clf)
```

```python
# XGBoost — estándar de la industria para datos tabulares
# pip install xgboost
import xgboost as xgb

xgb_clf = xgb.XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,           # fracción de muestras por árbol
    colsample_bytree=0.8,    # fracción de features por árbol
    reg_alpha=0.1,           # L1
    reg_lambda=1.0,          # L2
    eval_metric="logloss",
    early_stopping_rounds=50,
    random_state=42
)
xgb_clf.fit(X_clf, y_clf,
            eval_set=[(X_test, y_test)],
            verbose=False)
```

### Bagging y Voting

```python
from sklearn.ensemble import BaggingClassifier, VotingClassifier, StackingClassifier

# Voting — combinar predicciones de modelos distintos
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

voting = VotingClassifier(
    estimators=[
        ("lr",  LogisticRegression(max_iter=1000)),
        ("rf",  RandomForestClassifier(n_estimators=100, random_state=42)),
        ("hgb", HistGradientBoostingClassifier(random_state=42)),
    ],
    voting="soft",    # promedia probabilidades (mejor que "hard")
    weights=[1, 2, 2] # pesos opcionales
)

# Stacking — usa un meta-modelo sobre las predicciones base
stacking = StackingClassifier(
    estimators=[
        ("rf",  RandomForestClassifier(n_estimators=100)),
        ("hgb", HistGradientBoostingClassifier()),
    ],
    final_estimator=LogisticRegression(),
    cv=5,
    passthrough=False  # True = también pasa features originales al meta-modelo
)
```

---

## SVM — Support Vector Machines

```python
from sklearn.svm import SVC, SVR, LinearSVC

# SVC — clasificación con kernel
svc = SVC(
    C=1.0,            # regularización (mayor C = menos margen, más overfitting)
    kernel="rbf",     # "linear", "poly", "rbf", "sigmoid"
    gamma="scale",    # "scale" = 1/(n_features * X.var()), "auto" = 1/n_features
    probability=True, # habilitar predict_proba (más lento)
    random_state=42
)

# LinearSVC — mucho más rápido para datasets grandes (kernel lineal)
lsvc = LinearSVC(C=1.0, max_iter=5000)
```

> [!WARNING]
> SVM **requiere escalado** (`StandardScaler`). Sin escalar, las features con mayor varianza dominan el kernel y el modelo falla silenciosamente.

---

## Vecinos más cercanos (KNN)

```python
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

knn = KNeighborsClassifier(
    n_neighbors=5,
    weights="uniform",   # "distance" = ponderar por 1/distancia
    metric="euclidean",
    algorithm="auto",    # "ball_tree", "kd_tree", "brute"
    n_jobs=-1
)
```

> [!WARNING]
> KNN es lento en predicción (O(n) por punto) y sufre la maldición de la dimensionalidad. Funciona bien solo en baja dimensión (< 20 features) con datos bien escalados.

---

## Comparación rápida de modelos

```python
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

modelos = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
    "SVM (RBF)":            make_pipeline(StandardScaler(), SVC(probability=True)),
}

resultados = {}
for nombre, modelo in modelos.items():
    scores = cross_val_score(modelo, X_clf, y_clf, cv=5,
                             scoring="roc_auc", n_jobs=-1)
    resultados[nombre] = scores
    print(f"{nombre:30s}: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

## Estimadores personalizados

```python
from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np

class MedianaClasificador(BaseEstimator, ClassifierMixin):
    """Clasifica según si X supera la mediana de cada feature."""

    def fit(self, X, y):
        self.medianas_ = np.median(X, axis=0)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        votos = (X > self.medianas_).sum(axis=1)
        return (votos > X.shape[1] / 2).astype(int)

    def predict_proba(self, X):
        votos = (X > self.medianas_).mean(axis=1)
        return np.column_stack([1 - votos, votos])

# Compatible con pipeline, GridSearchCV, cross_val_score
mc = MedianaClasificador()
cross_val_score(mc, X_clf, y_clf, cv=5).mean()
```

---

## Ver también

- [[01_preprocesamiento]] — siempre en pipeline antes del modelo
- [[04_evaluacion]] — cómo medir correctamente estos modelos
- [[05_tuning]] — optimizar los hiperparámetros de estos modelos
- [[../03_computo_cientifico/02_scipy_optimize|SciPy Optimize]] — lo que los modelos hacen internamente
