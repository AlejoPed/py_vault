---
aliases: [sympy, matemática simbólica, cálculo simbólico, derivadas, integrales]
tags: [sympy, calculo, algebra, matematica-simbolica]
fase: 3
tema: SymPy — Matemática Simbólica
libs: [sympy]
---

# 03 — SymPy: Matemática Simbólica

← [[02_scipy_optimize]] | [[README|🔬 Fase 3]] | Siguiente: [[04_simulaciones]] →

---

## ¿Qué es el cálculo simbólico?

> [!NOTE]
> NumPy y SciPy trabajan con **números flotantes** (aproximaciones). SymPy trabaja con **expresiones matemáticas exactas** — manipula símbolos como lo haría un matemático en papel. Útil para derivar gradientes, verificar fórmulas, y entender modelos antes de implementarlos numéricamente.

```python
import sympy as sp

# Siempre usar esto en Jupyter para mostrar matemática renderizada
sp.init_printing(use_unicode=True)
```

---

## Símbolos y expresiones

```python
# Declarar símbolos (con suposiciones opcionales)
x, y, z = sp.symbols("x y z")
n        = sp.Symbol("n", integer=True, positive=True)
t        = sp.Symbol("t", real=True, positive=True)
alpha    = sp.Symbol("alpha", real=True)

# Constantes simbólicas (exactas)
sp.pi          # π exacto
sp.E           # e exacto
sp.I           # i (imaginario)
sp.oo          # ∞
sp.sqrt(2)     # √2 exacto — no 1.41421...

# Construir expresiones
expr = x**2 + 2*x + 1
expr2 = sp.sin(x)**2 + sp.cos(x)**2
sp.simplify(expr2)     # → 1  (identidad trigonométrica exacta)
```

---

## Álgebra y simplificación

```python
expr = x**2 + 2*x + 1

# Factorizar
sp.factor(expr)               # (x + 1)²

# Expandir
sp.expand((x + 1)**3)         # x³ + 3x² + 3x + 1

# Simplificar
sp.simplify(sp.sin(x)**2 + sp.cos(x)**2)   # 1
sp.simplify((x**2 - 1) / (x - 1))          # x + 1

# Sustituir
expr.subs(x, 2)               # evaluar en x=2 → 9
expr.subs(x, sp.pi)           # sustituir simbólico
expr.subs([(x, 1), (y, 2)])   # múltiples sustituciones

# Evaluar numéricamente
sp.N(sp.pi, 50)               # π con 50 decimales
sp.N(sp.sqrt(2))              # 1.41421356...
float(sp.sqrt(2))             # convertir a float de Python

# Resolver ecuaciones
sp.solve(x**2 - 4, x)          # [−2, 2]
sp.solve([x + y - 3, x - y - 1], [x, y])   # sistema: {x:2, y:1}
```

---

## Cálculo diferencial

```python
# ── Derivadas ───────────────────────────────────────────────────
f = sp.sin(x) * sp.exp(x)

sp.diff(f, x)            # primera derivada respecto a x
sp.diff(f, x, 2)         # segunda derivada
sp.diff(f, x, x, x)      # tercera derivada

# Derivadas parciales
g = x**2 * y + sp.sin(x*y)
sp.diff(g, x)            # ∂g/∂x
sp.diff(g, y)            # ∂g/∂y
sp.diff(g, x, y)         # ∂²g/∂x∂y (derivada mixta)

# Gradiente de una función escalar
def gradiente(f, vars):
    return sp.Matrix([sp.diff(f, v) for v in vars])

h = x**2 + 2*x*y + y**2
grad_h = gradiente(h, [x, y])
# Matrix([[2x + 2y], [2x + 2y]])

# Hessiana (matriz de segundas derivadas)
def hessiana(f, vars):
    n = len(vars)
    return sp.Matrix([[sp.diff(f, v1, v2) for v2 in vars] for v1 in vars])

H = hessiana(h, [x, y])
# Matrix([[2, 2], [2, 2]])
```

> [!TIP]
> Derivar el gradiente con SymPy y luego convertirlo a código NumPy con `lambdify` es el flujo ideal: verificas la matemática primero y después tienes una implementación numérica eficiente.

```python
# lambdify — convertir expresión simbólica a función numérica
import numpy as np

f = x**3 - 2*x**2 + x - 1
f_num = sp.lambdify(x, f, modules="numpy")

x_vals = np.linspace(-2, 3, 200)
y_vals = f_num(x_vals)   # evaluación vectorizada rápida

# Con múltiples variables
g = x**2 + y**2
g_num = sp.lambdify([x, y], g, modules="numpy")
g_num(3, 4)   # 25.0
```

---

## Cálculo integral

```python
# ── Integrales indefinidas ──────────────────────────────────────
sp.integrate(x**2, x)                  # x³/3
sp.integrate(sp.sin(x), x)             # -cos(x)
sp.integrate(sp.exp(-x**2), x)         # √π/2 * erf(x) — no elemental

# ── Integrales definidas ────────────────────────────────────────
sp.integrate(x**2, (x, 0, 1))          # 1/3
sp.integrate(sp.sin(x), (x, 0, sp.pi)) # 2
sp.integrate(sp.exp(-x**2), (x, -sp.oo, sp.oo))  # √π

# ── Integral múltiple ───────────────────────────────────────────
sp.integrate(x*y, (x, 0, 1), (y, 0, 1))   # 1/4
```

---

## Series de Taylor

```python
f = sp.cos(x)

# Serie de Taylor alrededor de x=0 hasta orden n
sp.series(f, x, x0=0, n=8)
# 1 - x²/2 + x⁴/24 - x⁶/720 + O(x⁸)

# Eliminar el término O(...)
sp.series(sp.exp(x), x, 0, 6).removeO()
# x⁵/120 + x⁴/24 + x³/6 + x²/2 + x + 1

# Alrededor de otro punto
sp.series(sp.log(x), x, x0=1, n=5)
# (x−1) − (x−1)²/2 + (x−1)³/3 − ...
```

---

## Límites

```python
# lim_{x→0} sin(x)/x
sp.limit(sp.sin(x)/x, x, 0)            # 1

# lim_{x→∞} (1 + 1/x)^x
sp.limit((1 + 1/x)**x, x, sp.oo)       # e

# lim_{x→0+} x * log(x)
sp.limit(x * sp.log(x), x, 0, "+")     # 0

# Límite que no existe (L'Hôpital automático)
sp.limit(sp.sin(x)/x**2, x, 0)         # oo
```

---

## Álgebra lineal simbólica

```python
# Matriz simbólica
a, b, c, d = sp.symbols("a b c d")
M = sp.Matrix([[a, b], [c, d]])

M.det()          # ad - bc
M.inv()          # inversa simbólica
M.eigenvals()    # {eigenvalor: multiplicidad}
M.eigenvects()   # [(val, mult, [vec]), ...]
M.T              # transpuesta

# Resolver sistema simbólico Mx = b
b_vec = sp.Matrix([1, 0])
M.solve(b_vec)   # solución exacta

# Matrices con parámetros — útil para estudiar sensibilidad
epsilon = sp.Symbol("epsilon", positive=True)
A = sp.Matrix([[1 + epsilon, 0], [0, 1 - epsilon]])
A.eigenvals()    # {1 + ε: 1, 1 − ε: 1}
```

---

## Ecuaciones diferenciales (ODEs)

```python
# Función desconocida
f = sp.Function("f")

# ODE: f''(x) + f(x) = 0  (oscilador armónico)
ode = sp.Eq(f(x).diff(x, 2) + f(x), 0)
sp.dsolve(ode, f(x))
# f(x) = C₁·sin(x) + C₂·cos(x)

# Con condiciones iniciales
# f(0) = 1, f'(0) = 0
ode_ci = sp.dsolve(ode, f(x), ics={f(0): 1, f(x).diff(x).subs(x, 0): 0})
# f(x) = cos(x)

# Ecuación logística: df/dt = r·f·(1 - f/K)
t, r, K = sp.symbols("t r K", positive=True)
g = sp.Function("g")
logistica = sp.Eq(g(t).diff(t), r * g(t) * (1 - g(t)/K))
sp.dsolve(logistica, g(t))
```

---

## Flujo de trabajo: simbólico → numérico

> [!TIP]
> El patrón más potente: derivar analíticamente con SymPy, verificar la matemática, luego convertir a código NumPy eficiente con `lambdify`.

```python
# Ejemplo: derivar el gradiente de la función de pérdida MSE
# L(w) = (1/n) Σ (y_i - wᵀx_i)²

w, y_sym = sp.symbols("w y")
x_sym = sp.symbols("x")

# Pérdida para un punto
L = (y_sym - w * x_sym)**2

# Gradiente respecto a w
dL_dw = sp.diff(L, w)
print(f"∂L/∂w = {dL_dw}")    # -2x(y - wx)

# Convertir a función numérica
dL_num = sp.lambdify([w, x_sym, y_sym], dL_dw, modules="numpy")

# Verificar con datos
import numpy as np
w_val = 0.5
x_val = np.array([1., 2., 3.])
y_val = np.array([2., 4., 6.])
grad = dL_num(w_val, x_val, y_val).mean()
print(f"Gradiente numérico: {grad:.4f}")
```

---

## Ver también

- [[02_scipy_optimize]] — usar gradientes derivados con SymPy en optimización numérica
- [[../05_deep_learning_ia/01_pytorch_tensores|PyTorch autograd]] — diferenciación automática (alternativa a SymPy para redes)
- [[../04_machine_learning/README|Fase 4]] — los modelos de ML son aplicaciones de estas matemáticas
