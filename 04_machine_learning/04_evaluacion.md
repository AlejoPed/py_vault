---
aliases: [evaluación, métricas, cross-validation, ROC, AUC, confusion matrix]
tags: [sklearn, evaluacion, metricas, cross-validation, machine-learning]
fase: 4
tema: Evaluación y Métricas
libs: [sklearn, numpy, matplotlib]
---

# 04 — Evaluación & Métricas

← [[03_no_supervisado]] | [[README|🤖 Fase 4]] | Siguiente: [[05_tuning]] →

---

## El error fundamental: evaluar en los datos de entrenamiento

> [!WARNING]
> Evaluar un modelo en sus propios datos de entrenamiento siempre da resultados optimistas — el modelo los memorizó. Toda métrica de rendimiento debe calcularse sobre datos que el modelo **nunca vio** durante el ajuste.

```python
from sklearn.model_selection import (
    train_test_split, cross_val_score, cross_validate,
    KFold, StratifiedKFold, RepeatedStratifiedKFold,
    learning_curve, validation_curve
)
```

---

## División train / test / validation

```python
from sklearn.model_selection import train_test_split

# División simple (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y   # IMPORTANTE para clasificación desbalanceada
)

# División en tres partes (train / val / test)
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.18, random_state=42, stratify=y_trainval)
# ~70% train, ~15% val, ~15% test

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
```

---

## Cross-Validation

> [!NOTE]
> CV divide el train en k folds, entrena en k-1 y evalúa en 1, rotando. El score final es el promedio de k evaluaciones. Más costoso pero mucho más confiable que una sola división.

```python
from sklearn.ensemble import RandomForestClassifier

modelo = RandomForestClassifier(n_estimators=100, random_state=42)

# cross_val_score — una métrica
scores = cross_val_score(modelo, X, y, cv=5, scoring="accuracy", n_jobs=-1)
print(f"CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

# cross_validate — múltiples métricas + tiempos
cv_results = cross_validate(
    modelo, X, y, cv=5,
    scoring=["accuracy", "roc_auc", "f1"],
    return_train_score=True,    # detectar overfitting
    n_jobs=-1
)
for metric in ["test_accuracy", "test_roc_auc", "train_accuracy"]:
    arr = cv_results[metric]
    print(f"{metric:20s}: {arr.mean():.4f} ± {arr.std():.4f}")
```

```python
# StratifiedKFold — preserva proporción de clases en cada fold (usar siempre para clasificación)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores_strat = cross_val_score(modelo, X, y, cv=skf, scoring="roc_auc")

# RepeatedStratifiedKFold — más estable, promedia sobre múltiples repeticiones
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
# (15 evaluaciones en total)
```

---

## Métricas de clasificación

```python
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)[:, 1]   # probabilidad de clase positiva

# Métricas básicas
print(f"Accuracy:          {accuracy_score(y_test, y_pred):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
print(f"Precision:         {precision_score(y_test, y_pred):.4f}")
print(f"Recall:            {recall_score(y_test, y_pred):.4f}")
print(f"F1:                {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:           {roc_auc_score(y_test, y_prob):.4f}")
print(f"Avg Precision:     {average_precision_score(y_test, y_prob):.4f}")

# Reporte completo
print(classification_report(y_test, y_pred, target_names=["neg","pos"]))
```

> [!NOTE]
> **¿Qué métrica usar?**
> - `accuracy`: solo cuando las clases están **balanceadas**
> - `balanced_accuracy`: clases desbalanceadas, umbral fijo
> - `roc_auc`: ranking general, independiente del umbral
> - `average_precision` (PR-AUC): clases muy desbalanceadas (fraude, enfermedad rara)
> - `f1`: cuando False Positives y False Negatives tienen igual costo
> - `recall`: cuando False Negatives son más costosos (detección de enfermedades)
> - `precision`: cuando False Positives son más costosos (spam)

```python
# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["neg","pos"])
disp.plot(cmap="Blues")
plt.title("Matriz de confusión")
plt.show()
```

---

## Curvas ROC y Precision-Recall

```python
from sklearn.metrics import roc_curve, precision_recall_curve, auc

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ── Curva ROC ──────────────────────────────────────────────────
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
axes[0].plot([0,1], [0,1], "k--", label="Aleatorio")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate (Recall)")
axes[0].set_title("Curva ROC")
axes[0].legend()

# ── Curva Precision-Recall ─────────────────────────────────────
precision, recall, thresholds_pr = precision_recall_curve(y_test, y_prob)
pr_auc = auc(recall, precision)
baseline = y_test.mean()

axes[1].plot(recall, precision, lw=2, label=f"PR-AUC = {pr_auc:.4f}")
axes[1].axhline(baseline, color="k", linestyle="--", label=f"Baseline = {baseline:.2f}")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Curva Precision-Recall")
axes[1].legend()

plt.tight_layout()
plt.show()
```

---

## Ajustar el umbral de decisión

```python
# El umbral por defecto es 0.5 — no siempre es el óptimo
thresholds_arr = np.linspace(0.1, 0.9, 81)
f1_scores   = [f1_score(y_test, y_prob >= t) for t in thresholds_arr]
prec_scores = [precision_score(y_test, y_prob >= t, zero_division=0) for t in thresholds_arr]
rec_scores  = [recall_score(y_test, y_prob >= t) for t in thresholds_arr]

mejor_t = thresholds_arr[np.argmax(f1_scores)]
print(f"Umbral óptimo para F1: {mejor_t:.2f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(thresholds_arr, f1_scores,   label="F1")
ax.plot(thresholds_arr, prec_scores, label="Precision")
ax.plot(thresholds_arr, rec_scores,  label="Recall")
ax.axvline(mejor_t, color="black", linestyle="--", label=f"Umbral óptimo ({mejor_t:.2f})")
ax.set_xlabel("Umbral de decisión")
ax.legend()
ax.set_title("Métricas vs Umbral")
plt.tight_layout()
plt.show()
```

---

## Métricas de regresión

```python
from sklearn.metrics import (
    mean_squared_error, root_mean_squared_error,
    mean_absolute_error, mean_absolute_percentage_error,
    r2_score, explained_variance_score
)

y_pred_reg = modelo_reg.predict(X_test_reg)

print(f"RMSE:  {root_mean_squared_error(y_test_reg, y_pred_reg):.4f}")
print(f"MAE:   {mean_absolute_error(y_test_reg, y_pred_reg):.4f}")
print(f"MAPE:  {mean_absolute_percentage_error(y_test_reg, y_pred_reg):.4f}")
print(f"R²:    {r2_score(y_test_reg, y_pred_reg):.4f}")

# Gráfico residuos — diagnóstico visual obligatorio
residuos = y_test_reg - y_pred_reg
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(y_pred_reg, residuos, alpha=0.4, s=15)
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_xlabel("Predicciones")
axes[0].set_ylabel("Residuos")
axes[0].set_title("Residuos vs Predicciones")

axes[1].scatter(y_test_reg, y_pred_reg, alpha=0.4, s=15)
min_val, max_val = y_test_reg.min(), y_test_reg.max()
axes[1].plot([min_val, max_val], [min_val, max_val], "r--")
axes[1].set_xlabel("Valores reales")
axes[1].set_ylabel("Predicciones")
axes[1].set_title(f"Real vs Predicción (R²={r2_score(y_test_reg, y_pred_reg):.3f})")
plt.tight_layout()
plt.show()
```

---

## Curvas de aprendizaje — diagnosticar bias/variance

```python
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    modelo, X, y,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="accuracy",
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
val_mean   = val_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_std    = val_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(train_sizes, train_mean, "o-", label="Train")
ax.plot(train_sizes, val_mean,   "o-", label="Validación")
ax.fill_between(train_sizes, train_mean-train_std, train_mean+train_std, alpha=0.15)
ax.fill_between(train_sizes, val_mean-val_std,   val_mean+val_std,   alpha=0.15)
ax.set_xlabel("Tamaño del conjunto de entrenamiento")
ax.set_ylabel("Score")
ax.set_title("Curva de aprendizaje")
ax.legend()

# Diagnóstico:
# Gap grande train-val + val bajo → alto bias (underfitting) → modelo más complejo
# Gap grande train-val + val alto → alta varianza (overfitting) → más datos o regularización
# Gap pequeño en ambos           → ideal
plt.tight_layout()
plt.show()
```

---

## Importancia de features y explicabilidad

```python
import matplotlib.pyplot as plt

# ── Importancia por impureza (trees) ──────────────────────────
importancias = pd.Series(rf.feature_importances_,
                          index=feature_names).sort_values(ascending=True)
importancias.tail(15).plot.barh(figsize=(8,5))
plt.title("Feature importance (Mean Decrease in Impurity)")
plt.tight_layout()
plt.show()

# ── Permutation Importance (modelo-agnóstica, más confiable) ───
from sklearn.inspection import permutation_importance

perm = permutation_importance(modelo, X_test, y_test,
                               n_repeats=20, scoring="roc_auc",
                               n_jobs=-1, random_state=42)
perm_series = pd.Series(perm.importances_mean, index=feature_names).sort_values()
perm_series.tail(15).plot.barh(figsize=(8, 5))
plt.title("Permutation Importance (ROC-AUC)")
plt.tight_layout()
plt.show()
```

```python
# ── SHAP — explicaciones locales y globales ─────────────────────
# pip install shap
import shap

explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test)

# Resumen global
shap.summary_plot(shap_values[:, :, 1], X_test, feature_names=feature_names)

# Explicación de una predicción individual
shap.waterfall_plot(shap.Explanation(
    values=shap_values[0, :, 1],
    base_values=explainer.expected_value[1],
    feature_names=feature_names
))
```

---

## Ver también

- [[02_supervisado]] — modelos que se evalúan con estas métricas
- [[05_tuning]] — optimizar hiperparámetros usando estas métricas como objetivo
- [[../03_computo_cientifico/04_simulaciones|Bootstrapping]] — IC para métricas de evaluación
