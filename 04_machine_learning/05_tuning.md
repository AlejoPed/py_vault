---
aliases: [tuning, hiperparámetros, GridSearchCV, RandomizedSearchCV, Optuna, bayesian]
tags: [sklearn, tuning, hiperparametros, optuna, machine-learning]
fase: 4
tema: Tuning y Validación de Modelos
libs: [sklearn, optuna, numpy]
---

# 05 — Tuning & Validación

← [[04_evaluacion]] | [[README|🤖 Fase 4]]

---

## El problema del tuning

> [!WARNING]
> Si optimizas hiperparámetros usando el test set (aunque sea indirectamente), ese set ya no es una estimación honesta del rendimiento real. El flujo correcto es: **tuning en train/val → evaluación final una sola vez en test**.

```python
# Flujo correcto
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Tuning: CV interna sobre X_train (nested CV o val split)
# ↓
# Selección del mejor modelo
# ↓
# Evaluación ÚNICA en X_test
```

---

## GridSearchCV — búsqueda exhaustiva

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    RandomForestClassifier(random_state=42))
])

# Prefijo del paso + __ + nombre del parámetro
param_grid = {
    "clf__n_estimators":  [100, 200, 300],
    "clf__max_depth":     [None, 5, 10],
    "clf__min_samples_leaf": [1, 5, 10],
}

gs = GridSearchCV(
    pipe, param_grid,
    cv=5,
    scoring="roc_auc",
    refit=True,       # re-entrena con los mejores params en todo el train
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)
gs.fit(X_train, y_train)

print(f"Mejor score CV: {gs.best_score_:.4f}")
print(f"Mejores params: {gs.best_params_}")
print(f"Score final test: {gs.score(X_test, y_test):.4f}")

# Explorar resultados
import pandas as pd
cv_df = pd.DataFrame(gs.cv_results_).sort_values("mean_test_score", ascending=False)
cv_df[["params","mean_test_score","std_test_score","mean_train_score"]].head(10)
```

> [!WARNING]
> GridSearch escala **exponencialmente** con el número de parámetros. 3 parámetros × 3 valores = 27 combinaciones × 5 folds = 135 entrenamientos. Con más parámetros usa `RandomizedSearchCV` u Optuna.

---

## RandomizedSearchCV — búsqueda eficiente

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform, loguniform

param_dist = {
    "clf__n_estimators":     randint(50, 500),
    "clf__max_depth":        [None, 3, 5, 7, 10, 15],
    "clf__min_samples_leaf": randint(1, 30),
    "clf__max_features":     uniform(0.1, 0.9),
    "clf__min_impurity_decrease": loguniform(1e-8, 1e-2),
}

rs = RandomizedSearchCV(
    pipe, param_dist,
    n_iter=50,       # solo 50 combinaciones aleatorias (vs 1000s en grid)
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    random_state=42,
    verbose=1
)
rs.fit(X_train, y_train)
print(f"Mejor score: {rs.best_score_:.4f}")
print(f"Score test:  {rs.score(X_test, y_test):.4f}")
```

> [!TIP]
> `loguniform` para parámetros de escala logarítmica como `learning_rate`, `C`, `alpha`. `randint` para enteros. Con 50-100 iteraciones, `RandomizedSearchCV` suele encontrar soluciones comparables al grid exhaustivo.

---

## Optuna — búsqueda bayesiana moderna

> [!NOTE]
> Optuna usa **TPE (Tree-structured Parzen Estimator)** para guiar la búsqueda hacia regiones prometedoras, siendo mucho más eficiente que la búsqueda aleatoria. Es el estándar actual en la industria.

```python
# pip install optuna
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

def objetivo(trial):
    """Función que Optuna minimizará/maximizará."""
    params = {
        "max_iter":          trial.suggest_int("max_iter", 50, 500),
        "learning_rate":     trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth":         trial.suggest_int("max_depth", 2, 8),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 5, 100),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        "max_bins":          trial.suggest_int("max_bins", 50, 255),
    }

    modelo = HistGradientBoostingClassifier(**params, random_state=42)
    scores = cross_val_score(modelo, X_train, y_train,
                              cv=5, scoring="roc_auc", n_jobs=-1)
    return scores.mean()   # maximizar

# Crear y lanzar el estudio
estudio = optuna.create_study(direction="maximize",
                               sampler=optuna.samplers.TPESampler(seed=42))
estudio.optimize(objetivo, n_trials=100, n_jobs=1)

print(f"Mejor score CV: {estudio.best_value:.4f}")
print(f"Mejores params: {estudio.best_params}")
```

```python
# Visualizaciones de Optuna
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_contour
)

plot_optimization_history(estudio).show()
plot_param_importances(estudio).show()
```

```python
# Integración Optuna + sklearn pipeline
def objetivo_pipe(trial):
    scaler_choice = trial.suggest_categorical("scaler", ["standard","robust","minmax"])
    scalers = {"standard": StandardScaler(), "robust": RobustScaler(), "minmax": MinMaxScaler()}

    clf_choice = trial.suggest_categorical("clf", ["rf", "hgb"])

    if clf_choice == "rf":
        clf = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_est", 50, 300),
            max_depth=trial.suggest_int("max_depth", 2, 15),
            random_state=42
        )
    else:
        clf = HistGradientBoostingClassifier(
            learning_rate=trial.suggest_float("lr", 0.01, 0.3, log=True),
            max_iter=trial.suggest_int("max_iter", 50, 300),
            random_state=42
        )

    pipe = Pipeline([("scaler", scalers[scaler_choice]), ("clf", clf)])
    return cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
```

---

## Nested Cross-Validation — estimación honesta

> [!NOTE]
> Cuando el tuning y la evaluación usan los mismos datos (aunque sean distintos splits), el score resultante tiene **optimistic bias**. El **nested CV** elimina completamente ese sesgo usando un loop externo de evaluación y uno interno de tuning.

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV

# Loop externo — estima el rendimiento del procedimiento completo
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Loop interno — selecciona hiperparámetros
inner_cv  = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

param_grid_sencillo = {"clf__n_estimators": [50, 100, 200],
                        "clf__max_depth": [3, 5, None]}

gs_inner = GridSearchCV(pipe, param_grid_sencillo, cv=inner_cv,
                         scoring="roc_auc", n_jobs=-1)

# cross_val_score sobre el GridSearchCV → nested CV
nested_scores = cross_val_score(gs_inner, X_train, y_train,
                                 cv=outer_cv, scoring="roc_auc", n_jobs=-1)
print(f"Nested CV score: {nested_scores.mean():.4f} ± {nested_scores.std():.4f}")
# Esta es la estimación más honesta del rendimiento real
```

---

## Regularización — combatir el overfitting

```python
# ── En modelos lineales ─────────────────────────────────────────
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV

# RidgeCV busca el mejor alpha automáticamente
ridge_cv = RidgeCV(alphas=np.logspace(-4, 4, 100), cv=5)
ridge_cv.fit(X_train, y_train)
print(f"Alpha óptimo: {ridge_cv.alpha_:.4f}")

# LassoCV (selección de features automática)
lasso_cv = LassoCV(cv=5, n_alphas=100, max_iter=10000)
lasso_cv.fit(X_train, y_train)
n_features_sel = (lasso_cv.coef_ != 0).sum()
print(f"Features seleccionadas: {n_features_sel}/{X_train.shape[1]}")

# ── Regularización en árboles ───────────────────────────────────
# Minimal cost-complexity pruning — poda óptima con CV
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(random_state=42)
path = dt.cost_complexity_pruning_path(X_train, y_train)
alphas, impurities = path.ccp_alphas, path.impurities

# Evaluar cada alpha con CV
scores_alpha = []
for alpha in alphas[::5]:   # submuestra para eficiencia
    dt_pruned = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42)
    s = cross_val_score(dt_pruned, X_train, y_train, cv=5, scoring="accuracy")
    scores_alpha.append((alpha, s.mean()))

mejor_alpha = max(scores_alpha, key=lambda t: t[1])[0]
print(f"Mejor ccp_alpha: {mejor_alpha:.6f}")
```

---

## Calibración de probabilidades

> [!NOTE]
> Un modelo con `roc_auc=0.95` puede tener probabilidades mal calibradas — `predict_proba(x)=0.8` no significa necesariamente que el 80% de los casos similares sean positivos. La calibración corrige esto.

```python
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

# Calibrar con Platt scaling (sigmoid) o isotonic regression
modelo_cal = CalibratedClassifierCV(
    RandomForestClassifier(n_estimators=100, random_state=42),
    method="isotonic",   # "sigmoid" para menos datos
    cv=5
)
modelo_cal.fit(X_train, y_train)

# Evaluar calibración
prob_true, prob_pred = calibration_curve(y_test,
                                          modelo_cal.predict_proba(X_test)[:,1],
                                          n_bins=10)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(prob_pred, prob_true, "o-", label="Calibrado")
ax.plot([0,1],[0,1], "k--", label="Perfectamente calibrado")
ax.set_xlabel("Probabilidad media predicha")
ax.set_ylabel("Fracción de positivos")
ax.set_title("Diagrama de calibración (reliability diagram)")
ax.legend()
plt.tight_layout()
plt.show()
```

---

## Checklist de un experimento de ML riguroso

```markdown
[ ] Separar test set y NO tocarlo hasta el final
[ ] Preprocesamiento DENTRO del pipeline (no antes)
[ ] Usar StratifiedKFold para clasificación desbalanceada
[ ] Métrica apropiada para el problema (no siempre accuracy)
[ ] Baseline simple (ej: DummyClassifier) como referencia
[ ] Comparar modelos con CV, no train/test split único
[ ] Nested CV si hay tuning intensivo
[ ] Inspeccionar errores cualitativamente (no solo métricas)
[ ] Reportar IC del score (media ± std de CV)
[ ] Evaluación final en test solo una vez
```

---

## Ver también

- [[01_preprocesamiento]] — el pipeline que se optimiza aquí
- [[02_supervisado]] — los modelos cuyos hiperparámetros se tunan
- [[04_evaluacion]] — las métricas que se usan como objetivo de tuning
- [[../05_deep_learning_ia/README|Fase 5]] — en deep learning el tuning se hace con schedulers y early stopping
