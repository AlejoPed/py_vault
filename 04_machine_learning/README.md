---
aliases: [Fase 4, Machine Learning, ML]
tags: [fase, sklearn, machine-learning]
fase: 4
---

# 🤖 Fase 4 — Machine Learning

← [[../INDEX|🏠 Home]] | Anterior: [[../03_computo_cientifico/README|🔬 Fase 3]] | Siguiente: [[../05_deep_learning_ia/README|🧠 Fase 5]] →

> Scikit-learn como eje central del ML clásico. Desde preprocesamiento hasta evaluación rigurosa, con mini-proyectos completos en cada módulo.

---

## Módulos planificados

| #   | Tema                               | Archivo                 | Libs principales                               |
| --- | ---------------------------------- | ----------------------- | ---------------------------------------------- |
| 01  | Preprocesamiento & Pipelines       | [[01_preprocesamiento]] | `sklearn.preprocessing`, `Pipeline`            |
| 02  | Modelos Supervisados               | [[02_supervisado]]      | `sklearn.linear_model`, `ensemble`, `svm`      |
| 03  | Clustering & Reducción Dimensional | [[03_no_supervisado]]   | `sklearn.cluster`, `decomposition`             |
| 04  | Evaluación & Métricas              | [[04_evaluacion]]       | `sklearn.metrics`, `model_selection`           |
| 05  | Tuning & Validación                | [[05_tuning]]           | `GridSearchCV`, `RandomizedSearchCV`, `optuna` |

---

## Stack de instalación

```bash
pip install scikit-learn optuna imbalanced-learn
```

---

## El workflow estándar de ML

```mermaid
graph LR
    D[Datos crudos] --> P[Preprocesamiento]
    P --> PP[Pipeline]
    PP --> M[Modelo]
    M --> E[Evaluación]
    E --> T[Tuning]
    T --> M
    E --> DEP[Deployment]
```

---

## Conceptos clave a dominar

- **Pipelines**: encadenar preprocesamiento + modelo, evitar data leakage
- **Supervisado**: regresión, clasificación, ensembles (RF, GBM), SVM
- **No supervisado**: K-Means, DBSCAN, PCA, t-SNE, UMAP
- **Evaluación**: cross-validation, métricas según tarea, curvas ROC/PR
- **Tuning**: búsqueda de hiperparámetros, regularización, early stopping

---

## Checklist de fase

- [ ] [[01_preprocesamiento|01 Preprocesamiento & Pipelines]]
- [ ] [[02_supervisado|02 Modelos Supervisados]]
- [ ] [[03_no_supervisado|03 Clustering & Reducción Dimensional]]
- [ ] [[04_evaluacion|04 Evaluación & Métricas]]
- [ ] [[05_tuning|05 Tuning & Validación]]
- [ ] Proyecto integrador completo
