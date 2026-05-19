---
aliases: [Fase 3, Cómputo Científico]
tags: [fase, scipy, sympy, simulaciones]
fase: 3
---

# 🔬 Fase 3 — Cómputo Científico

← [[../INDEX|🏠 Home]] | Anterior: [[../02_datos_visualizacion/README|📊 Fase 2]] | Siguiente: [[../04_machine_learning/README|🤖 Fase 4]] →

> SciPy y SymPy como extensión de NumPy para resolver problemas matemáticos reales: álgebra lineal, estadística inferencial, optimización y cálculo simbólico.

---

## Módulos planificados

| # | Tema | Archivo | Libs principales |
|---|------|---------|-----------------|
| 01 | SciPy — Estadística y Álgebra Lineal | [[01_scipy_stats_linalg]] | `scipy.stats`, `scipy.linalg` |
| 02 | SciPy — Optimización e Integración | [[02_scipy_optimize]] | `scipy.optimize`, `scipy.integrate` |
| 03 | SymPy — Matemática Simbólica | [[03_sympy]] | `sympy` |
| 04 | Simulaciones Numéricas | [[04_simulaciones]] | `numpy`, `scipy` |

---

## Stack de instalación

```bash
pip install scipy sympy
```

---

## Conceptos clave a dominar

- **scipy.stats**: distribuciones de probabilidad, tests de hipótesis, regresión estadística
- **scipy.linalg**: descomposiciones (SVD, QR, eigenvalues), sistemas de ecuaciones
- **scipy.optimize**: minimización, búsqueda de raíces, ajuste de curvas
- **scipy.integrate**: integración numérica, ODEs
- **SymPy**: derivadas, integrales simbólicas, simplificación, LaTeX output

---

## ¿Por qué antes de ML?

```mermaid
graph LR
    SC["scipy\n(optimización)"] --> SK["scikit-learn\n(optimización interna)"]
    SC --> PT["PyTorch\n(backprop = diferenciación)"]
    SY["sympy\n(cálculo simbólico)"] --> SC
```

Los algoritmos de ML son aplicaciones de optimización y álgebra lineal. Entender SciPy hace que el "por qué" de ML sea más claro.

---

## Checklist de fase

- [ ] [[01_scipy_stats_linalg|01 Stats y Álgebra Lineal]]
- [ ] [[02_scipy_optimize|02 Optimización e Integración]]
- [ ] [[03_sympy|03 SymPy]]
- [ ] [[04_simulaciones|04 Simulaciones]]
- [ ] Notebook de práctica completo
