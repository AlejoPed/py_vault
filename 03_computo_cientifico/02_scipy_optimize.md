---
aliases: [scipy optimize, minimización, ajuste de curvas, raíces, integración]
tags: [scipy, optimizacion, integracion, ciencia-de-datos]
fase: 3
tema: SciPy — Optimización e Integración
libs: [scipy, numpy]
---

# 02 — SciPy: Optimización e Integración

← [[01_scipy_stats_linalg]] | [[README|🔬 Fase 3]] | Siguiente: [[03_sympy]] →

---

## ¿Por qué importa la optimización en ML?

> [!NOTE]
> Entrenar un modelo = minimizar una función de pérdida. Gradient descent, LBFGS, Adam — todos son algoritmos de optimización. Entender `scipy.optimize` te da una visión clara de lo que scikit-learn y PyTorch hacen internamente.

```python
import numpy as np
from scipy import optimize, integrate
import matplotlib.pyplot as plt
```

---

## `scipy.optimize.minimize` — minimización escalar y multivariada

```python
from scipy.optimize import minimize

# ── Función de una variable ─────────────────────────────────────
def f(x):
    return x**4 - 3*x**3 + 2*x**2 - x + 1

# Minimizar (método automático)
resultado = minimize(f, x0=0.0)
print(f"Mínimo en x = {resultado.x[0]:.4f}, f(x) = {resultado.fun:.4f}")
print(resultado.message)
```

```python
# ── Función multivariada — Rosenbrock (benchmark clásico) ───────
def rosenbrock(xy):
    x, y = xy
    return (1 - x)**2 + 100*(y - x**2)**2

# Con gradiente analítico (más rápido y estable)
def grad_rosenbrock(xy):
    x, y = xy
    dfdx = -2*(1-x) - 400*x*(y - x**2)
    dfdy = 200*(y - x**2)
    return np.array([dfdx, dfdy])

resultado = minimize(rosenbrock, x0=[0., 0.],
                     jac=grad_rosenbrock,
                     method="BFGS",
                     options={"gtol": 1e-8, "maxiter": 1000})
print(f"Mínimo: {resultado.x}  (esperado: [1, 1])")
print(f"Iteraciones: {resultado.nit}")
```

```python
# ── Métodos disponibles ─────────────────────────────────────────
# "Nelder-Mead"  — sin gradiente, robusto, lento
# "BFGS"         — cuasi-Newton, con/sin gradiente, rápido para suaves
# "L-BFGS-B"     — BFGS con límites, eficiente en memoria para alta dimensión
# "CG"           — gradiente conjugado
# "TNC"          — Newton truncado con límites
# "SLSQP"        — con restricciones de igualdad/desigualdad

# Con límites (bounds)
from scipy.optimize import Bounds
bounds = Bounds(lb=[-2., -2.], ub=[2., 2.])
resultado = minimize(rosenbrock, x0=[0., 0.], method="L-BFGS-B", bounds=bounds)

# Con restricciones
from scipy.optimize import LinearConstraint, NonlinearConstraint
# x + y = 1  (igualdad lineal)
lc = LinearConstraint([[1, 1]], lb=1.0, ub=1.0)
resultado = minimize(rosenbrock, x0=[0.5, 0.5], method="SLSQP",
                     constraints=lc)
```

---

## Mínimos cuadrados no lineales — `curve_fit`

> [!NOTE]
> `curve_fit` ajusta una función paramétrica a datos experimentales minimizando la suma de cuadrados de residuos. Es la herramienta para **regresión no lineal**.

```python
from scipy.optimize import curve_fit

# ── Ajuste de curva gaussiana ───────────────────────────────────
def gaussiana(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2)

# Datos con ruido
rng = np.random.default_rng(42)
x_data = np.linspace(-5, 5, 100)
y_true = gaussiana(x_data, A=3.0, mu=1.0, sigma=1.5)
y_data = y_true + rng.normal(0, 0.2, len(x_data))

# Ajuste (p0 = valores iniciales)
popt, pcov = curve_fit(gaussiana, x_data, y_data, p0=[2.5, 0.5, 1.0])
A_est, mu_est, sigma_est = popt
perr = np.sqrt(np.diag(pcov))   # incertidumbre (1 sigma)

print(f"A = {A_est:.3f} ± {perr[0]:.3f}  (real: 3.0)")
print(f"μ = {mu_est:.3f} ± {perr[1]:.3f}  (real: 1.0)")
print(f"σ = {sigma_est:.3f} ± {perr[2]:.3f}  (real: 1.5)")

# Visualizar
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(x_data, y_data, s=10, alpha=0.6, label="Datos")
ax.plot(x_data, gaussiana(x_data, *popt), "r-", lw=2, label="Ajuste")
ax.fill_between(x_data,
    gaussiana(x_data, *(popt - perr)),
    gaussiana(x_data, *(popt + perr)),
    alpha=0.2, color="red", label="±1σ")
ax.legend()
ax.set_title("Ajuste gaussiano con curve_fit")
plt.tight_layout()
plt.show()
```

```python
# ── Decaimiento exponencial (muy común en física/biología) ──────
def decaimiento(t, A, tau, C):
    return A * np.exp(-t / tau) + C

t = np.linspace(0, 10, 80)
y = decaimiento(t, A=5.0, tau=2.0, C=0.5) + rng.normal(0, 0.15, 80)

popt, _ = curve_fit(decaimiento, t, y,
                    p0=[4., 1., 0.],
                    bounds=([0, 0.1, -1], [10, 10, 2]))  # limitar parámetros
print(f"A={popt[0]:.3f}, τ={popt[1]:.3f}, C={popt[2]:.3f}")
```

---

## Búsqueda de raíces

```python
from scipy.optimize import brentq, fsolve, root

# ── Raíz de función de una variable (brentq — robusto) ─────────
def f(x):
    return x**3 - 2*x - 5

raiz = brentq(f, a=2.0, b=3.0)   # requiere f(a) y f(b) de signo opuesto
print(f"Raíz: {raiz:.6f}")  # f(raíz) ≈ 0

# ── Sistema de ecuaciones no lineales ──────────────────────────
# Resolver:  x² + y² = 1
#            x - y   = 0
def sistema(vars):
    x, y = vars
    return [x**2 + y**2 - 1,
            x - y]

sol = fsolve(sistema, x0=[0.5, 0.5])
print(f"Solución: {sol}")   # ≈ [0.707, 0.707]

# root — más opciones de métodos (equivalente a fsolve pero más flexible)
sol = root(sistema, x0=[0.5, 0.5], method="hybr")
print(sol.x)
```

---

## Optimización global — escapar mínimos locales

```python
from scipy.optimize import differential_evolution, dual_annealing, shgo

# Función multimodal (muchos mínimos locales)
def rastrigin(x):
    n = len(x)
    return 10*n + sum(xi**2 - 10*np.cos(2*np.pi*xi) for xi in x)

bounds = [(-5.12, 5.12)] * 2   # 2D

# Evolución diferencial — stochastic, global
resultado = differential_evolution(rastrigin, bounds, seed=42,
                                   maxiter=1000, tol=1e-8)
print(f"DE: x={resultado.x}, f={resultado.fun:.6f}")

# Dual annealing — simulated annealing mejorado
resultado = dual_annealing(rastrigin, bounds, seed=42)
print(f"DA: x={resultado.x}, f={resultado.fun:.6f}")
```

> [!TIP]
> Los optimizadores globales son más lentos pero necesarios cuando la función tiene muchos mínimos locales. En ML se usan para búsqueda de hiperparámetros (aunque Optuna/Bayesian optimization es más eficiente).

---

## `scipy.integrate` — integración numérica

```python
from scipy import integrate

# ── Integral definida ───────────────────────────────────────────
def f(x):
    return np.exp(-x**2)   # gaussiana sin normalizar

resultado, error = integrate.quad(f, a=0, b=np.inf)
print(f"∫₀^∞ e^(-x²) dx = {resultado:.6f} ± {error:.2e}")
print(f"Valor exacto = {np.sqrt(np.pi)/2:.6f}")

# Integral múltiple
def f2d(y, x):
    return np.exp(-(x**2 + y**2))

resultado, error = integrate.dblquad(
    f2d,
    a=-np.inf, b=np.inf,           # límites de x
    gfun=-np.inf, hfun=np.inf      # límites de y (pueden depender de x)
)
print(f"∫∫ e^(-(x²+y²)) dxdy = {resultado:.4f}")
print(f"Valor exacto = {np.pi:.4f}")
```

```python
# ── Integración de ODEs (ecuaciones diferenciales ordinarias) ───
from scipy.integrate import solve_ivp

# Oscilador amortiguado: d²x/dt² + 2ζω₀ dx/dt + ω₀²x = 0
# Sistema de 1er orden: [dx/dt, dv/dt] = [v, -2ζω₀v - ω₀²x]
def oscilador(t, y, zeta=0.2, omega0=2.0):
    x, v = y
    dxdt = v
    dvdt = -2*zeta*omega0*v - omega0**2 * x
    return [dxdt, dvdt]

sol = solve_ivp(
    oscilador,
    t_span=(0, 20),
    y0=[1.0, 0.0],       # posición inicial=1, velocidad inicial=0
    t_eval=np.linspace(0, 20, 500),
    method="RK45",       # Runge-Kutta de orden 4-5 (default)
    dense_output=True    # interpolación continua
)

fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(sol.t, sol.y[0], label="posición x(t)")
ax.plot(sol.t, sol.y[1], label="velocidad v(t)", linestyle="--")
ax.axhline(0, color="black", linewidth=0.5)
ax.set_xlabel("Tiempo")
ax.legend()
ax.set_title("Oscilador amortiguado")
plt.tight_layout()
plt.show()
```

```python
# ── Integración de datos discretos (cuadratura) ────────────────
t = np.linspace(0, 2*np.pi, 100)
y = np.sin(t)**2

area = integrate.trapezoid(y, t)     # regla del trapecio
area_s = integrate.simpson(y, x=t)   # regla de Simpson (más precisa)
print(f"Trapecio: {area:.4f}, Simpson: {area_s:.4f}")
print(f"Valor exacto: {np.pi:.4f}")
```

---

## Aplicación: regresión como optimización

```python
# Implementar regresión logística desde cero con scipy.optimize
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def log_loss(params, X, y):
    """Binary cross-entropy (negativa para minimizar)."""
    z = X @ params
    p = sigmoid(z)
    return -np.mean(y * np.log(p + 1e-15) + (1-y) * np.log(1-p + 1e-15))

def grad_log_loss(params, X, y):
    """Gradiente analítico."""
    p = sigmoid(X @ params)
    return X.T @ (p - y) / len(y)

# Datos sintéticos
rng = np.random.default_rng(42)
X = rng.normal(0, 1, (200, 3))
y = (X[:, 0] + 0.5*X[:, 1] > 0).astype(float)
X_bias = np.column_stack([np.ones(len(X)), X])

resultado = minimize(log_loss, x0=np.zeros(4),
                     jac=grad_log_loss,
                     args=(X_bias, y),
                     method="BFGS")

print(f"Parámetros: {resultado.x.round(3)}")
y_pred = (sigmoid(X_bias @ resultado.x) > 0.5).astype(float)
print(f"Accuracy: {(y_pred == y).mean():.3f}")
```

---

## Ver también

- [[01_scipy_stats_linalg]] — los fundamentos matemáticos que optimización usa
- [[03_sympy]] — derivar gradientes simbólicamente antes de codificarlos
- [[../04_machine_learning/README|Fase 4]] — todos los modelos de sklearn usan optimización internamente
- [[../05_deep_learning_ia/01_pytorch_tensores|PyTorch autograd]] — diferenciación automática como alternativa a gradientes manuales
