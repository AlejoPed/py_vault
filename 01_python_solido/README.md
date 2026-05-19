---
aliases: [Fase 1, Python Sólido]
tags: [fase, python/fundamentos]
fase: 1
---

# 📘 Fase 1 — Python Sólido

← [[../INDEX|🏠 Home]]

> Consolidar las bases del lenguaje con foco en los patrones que más aparecen en ciencia de datos. No es una intro desde cero — es un repaso orientado a escribir código limpio y eficiente.

---

## Módulos

| # | Tema | Archivo | Práctica |
|---|------|---------|---------|
| 01 | Tipos y estructuras de datos | [[01_tipos_estructuras]] | `practica/01_practica.ipynb` |
| 02 | Funciones, lambdas y closures | [[02_funciones_lambdas]] | `practica/01_practica.ipynb` |
| 03 | OOP práctica | [[03_oop]] | `practica/01_practica.ipynb` |
| 04 | Comprehensions y generators | [[04_comprehensions_generators]] | `practica/01_practica.ipynb` |
| 05 | Manejo de errores y módulos | [[05_errores_modulos]] | `practica/01_practica.ipynb` |

---

## ¿Por qué importa esta fase?

```mermaid
graph LR
    F1["Python Sólido"] --> NP["numpy\n(arrays, ops)"]
    F1 --> PD["pandas\n(DataFrames)"]
    F1 --> SK["scikit-learn\n(pipelines)"]
    F1 --> PT["PyTorch\n(módulos OOP)"]
```

Numpy, pandas y PyTorch usan OOP intensamente. Los generators son clave para manejar datasets grandes. Las comprehensions están en todos lados.

---

## Resumen del stack

- Sin librerías externas — todo Python estándar (`builtins`, `itertools`, `functools`, `pathlib`, `collections`)

---

## Checklist de fase

- [ ] 01 Tipos y estructuras
- [ ] 02 Funciones y lambdas
- [ ] 03 OOP
- [ ] 04 Comprehensions y generators
- [ ] 05 Errores y módulos
- [ ] Notebook de práctica completo
