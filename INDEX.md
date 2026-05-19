---
aliases: [Home, Wiki Python, Inicio]
tags: [index, navegacion]
---

# 🐍 Wiki Python — Conocimiento Progresivo

> Vault de referencia personal para aprender, repasar y aplicar Python en ciencia de datos, machine learning y cómputo científico.

---

## Mapa del proyecto

```mermaid
graph LR
    INDEX([🏠 Home]) --> F1
    INDEX --> F2
    INDEX --> F3
    INDEX --> F4
    INDEX --> F5
    INDEX --> PR

    F1["📘 Fase 1\nPython Sólido"]
    F2["📊 Fase 2\nDatos & Viz"]
    F3["🔬 Fase 3\nCómputo Científico"]
    F4["🤖 Fase 4\nMachine Learning"]
    F5["🧠 Fase 5\nDeep Learning & IA"]
    PR["🛠️ Proyectos"]

    F1 --> F2
    F2 --> F3
    F2 --> F4
    F3 --> F4
    F4 --> F5
```

---

## Fases

| Fase                                         | Tema                  | Estado         | Módulos |
| -------------------------------------------- | --------------------- | -------------- | ------- |
| [[01_python_solido/README\|📘 Fase 1]]       | Python Sólido         | 🟢 En progreso | 5       |
| [[02_datos_visualizacion/README\|📊 Fase 2]] | Datos & Visualización | 🔵 Planificado | 6       |
| [[03_computo_cientifico/README\|🔬 Fase 3]]  | Cómputo Científico    | 🔵 Planificado | 4       |
| [[04_machine_learning/README\|🤖 Fase 4]]    | Machine Learning      | 🔵 Planificado | 5       |
| [[05_deep_learning_ia/README\|🧠 Fase 5]]    | Deep Learning & IA    | 🔵 Planificado | 5       |

---

## Stack de librerías

```mermaid
graph TD
    PY[Python] --> NP[numpy]
    PY --> PD[pandas]
    NP --> SC[scipy]
    NP --> SK[scikit-learn]
    NP --> PT[PyTorch]
    PD --> PL[plotly]
    PD --> MT[matplotlib]
    MT --> SB[seaborn]
    PL --> DA[dash]
    SC --> SY[sympy]
    SK --> PT
    PT --> HF[HuggingFace]
```

---

## Convenciones del vault

- **Wikilinks** `[[Fase/Archivo]]` para navegar entre notas
- **Frontmatter YAML** en cada nota: `fase`, `tema`, `tags`, `libs`
- **Callouts** para destacar información clave:
  - `> [!NOTE]` — definición o concepto importante
  - `> [!TIP]` — buena práctica o patrón útil
  - `> [!WARNING]` — error común o gotcha
  - `> [!EXAMPLE]` — ejemplo ejecutable

- **Tags** por área: `#python/fundamentos`, `#numpy`, `#pandas`, `#scipy`, `#sklearn`, `#pytorch`
- **Notebooks** `.ipynb` en carpeta `practica/` de cada fase para ejecutar ejemplos

---

## Referencias rápidas

- [[_templates/template_concepto|📋 Plantilla: Concepto]]
- [[_templates/template_modulo|📋 Plantilla: Módulo]]
- [[proyectos/README|🛠️ Proyectos aplicados]]
