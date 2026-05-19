---
aliases: [simulaciones, Monte Carlo, procesos estocásticos, random walk, Markov]
tags: [numpy, scipy, simulaciones, monte-carlo, estocastico]
fase: 3
tema: Simulaciones Numéricas
libs: [numpy, scipy, matplotlib]
---

# 04 — Simulaciones Numéricas

← [[03_sympy]] | [[README|🔬 Fase 3]]

---

## ¿Por qué simular?

> [!NOTE]
> Cuando la solución analítica es imposible o demasiado compleja, la simulación es la alternativa: generar realizaciones del sistema y estimar propiedades estadísticas a partir de muchas repeticiones. Es la base de Monte Carlo, bootstrapping, y pruebas de hipótesis por permutación.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, integrate

rng = np.random.default_rng(seed=42)
```

---

## Monte Carlo — integración por muestreo

> [!NOTE]
> Idea central: si X ~ Uniform(a, b), entonces E[f(X)] ≈ (1/n) Σ f(xᵢ). Usado para integrar funciones de alta dimensión donde la cuadratura es intratable.

```python
# ── Estimar π con Monte Carlo ───────────────────────────────────
def estimar_pi(n: int, seed=42) -> float:
    rng = np.random.default_rng(seed)
    puntos = rng.uniform(-1, 1, (n, 2))           # puntos en cuadrado [-1,1]²
    dentro = (puntos**2).sum(axis=1) <= 1.0        # ¿dentro del círculo?
    return 4 * dentro.mean()

for n in [100, 1_000, 10_000, 100_000, 1_000_000]:
    est = estimar_pi(n)
    print(f"n={n:>8,}: π ≈ {est:.5f}  (error: {abs(est - np.pi):.5f})")
```

```python
# ── Integración Monte Carlo en alta dimensión ───────────────────
# ∫₀¹ ... ∫₀¹ sin(x₁·x₂·...·xd) dx₁...dxd  con d=10
d = 10
n = 1_000_000

muestras = rng.uniform(0, 1, (n, d))            # d-dimensional
f_vals = np.sin(muestras.prod(axis=1))          # producto de coordenadas
integral_mc = f_vals.mean()
error_est = f_vals.std() / np.sqrt(n)
print(f"Integral {d}D: {integral_mc:.6f} ± {error_est:.6f}")
```

```python
# ── Convergencia: error ~ 1/√n (independiente de dimensión) ────
n_vals = np.logspace(2, 6, 50, dtype=int)
errores = []
for n in n_vals:
    est = estimar_pi(n, seed=0)
    errores.append(abs(est - np.pi))

fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(n_vals, errores, "o-", ms=4, label="Error MC")
ax.loglog(n_vals, 2/np.sqrt(n_vals), "--", label="2/√n teórico")
ax.set_xlabel("n muestras")
ax.set_ylabel("Error absoluto")
ax.set_title("Convergencia Monte Carlo")
ax.legend()
plt.tight_layout()
plt.show()
```

---

## Bootstrapping — inferencia sin distribuciones

> [!NOTE]
> Bootstrapping remuestrea el dataset con reemplazo para estimar la distribución de un estadístico. No asume ninguna distribución paramétrica.

```python
def bootstrap(datos, estadistico, n_iter=10_000, ci=0.95, seed=42):
    """
    Calcula el intervalo de confianza bootstrap de un estadístico.
    
    Returns:
        (estimado, (ci_lower, ci_upper), distribución)
    """
    rng = np.random.default_rng(seed)
    n = len(datos)
    boot_stats = np.array([
        estadistico(rng.choice(datos, size=n, replace=True))
        for _ in range(n_iter)
    ])
    alpha = 1 - ci
    ci_bounds = np.percentile(boot_stats, [alpha/2*100, (1-alpha/2)*100])
    return estadistico(datos), ci_bounds, boot_stats


# Ejemplo: IC bootstrap de la media
datos = rng.lognormal(mean=3.0, sigma=0.5, size=50)   # distribución asimétrica

media_obs, (ci_lo, ci_hi), dist_boot = bootstrap(datos, np.mean)
print(f"Media: {media_obs:.3f}")
print(f"IC 95% bootstrap: [{ci_lo:.3f}, {ci_hi:.3f}]")

# Comparar con IC paramétrico (t-distribution)
n = len(datos)
ci_param = stats.t.interval(0.95, df=n-1, loc=datos.mean(), scale=stats.sem(datos))
print(f"IC 95% paramétrico: [{ci_param[0]:.3f}, {ci_param[1]:.3f}]")
```

```python
# Bootstrap para estadísticos complejos (correlación)
x_data = rng.normal(0, 1, 100)
y_data = 0.7 * x_data + rng.normal(0, 0.7, 100)

def correlacion(idx_datos):
    x, y = idx_datos
    return np.corrcoef(x, y)[0, 1]

# Bootstrap pareado
rng2 = np.random.default_rng(42)
corr_boot = []
for _ in range(10_000):
    idx = rng2.integers(0, len(x_data), size=len(x_data))
    corr_boot.append(np.corrcoef(x_data[idx], y_data[idx])[0, 1])

ci = np.percentile(corr_boot, [2.5, 97.5])
print(f"r = {np.corrcoef(x_data, y_data)[0,1]:.3f}, IC 95%: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

---

## Procesos estocásticos — Random Walk

```python
# ── Random Walk 1D ─────────────────────────────────────────────
def random_walk(n_pasos, n_trayectorias=10, seed=42):
    rng = np.random.default_rng(seed)
    pasos = rng.choice([-1, 1], size=(n_trayectorias, n_pasos))
    return np.concatenate([np.zeros((n_trayectorias, 1)), pasos.cumsum(axis=1)], axis=1)

trayectorias = random_walk(1000, n_trayectorias=50)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for tray in trayectorias:
    axes[0].plot(tray, alpha=0.2, linewidth=0.8, color="#2563eb")
axes[0].set_title("50 Random Walks")
axes[0].set_xlabel("Paso")

# Distribución de posición final ~ Normal(0, √n)
posiciones_finales = trayectorias[:, -1]
axes[1].hist(posiciones_finales, bins=20, density=True, edgecolor="white")
x_teor = np.linspace(-80, 80, 200)
axes[1].plot(x_teor, stats.norm.pdf(x_teor, 0, np.sqrt(1000)), "r-", lw=2)
axes[1].set_title("Distribución de posición final (n=1000)")
plt.tight_layout()
plt.show()
```

```python
# ── Movimiento Browniano (random walk continuo) ─────────────────
def browniano(T, dt, n_trayectorias=5, seed=42):
    """
    Simula trayectorias de Movimiento Browniano estándar W(t).
    dW ~ N(0, dt)
    """
    rng = np.random.default_rng(seed)
    n_pasos = int(T / dt)
    dW = rng.normal(0, np.sqrt(dt), (n_trayectorias, n_pasos))
    W = np.concatenate([np.zeros((n_trayectorias, 1)), dW.cumsum(axis=1)], axis=1)
    t = np.linspace(0, T, n_pasos + 1)
    return t, W

t, W = browniano(T=1, dt=0.001, n_trayectorias=20)

fig, ax = plt.subplots(figsize=(9, 4))
for w in W:
    ax.plot(t, w, alpha=0.4, linewidth=0.8)
# Banda de confianza: ±2σ donde σ = √t
ax.fill_between(t, -2*np.sqrt(t), 2*np.sqrt(t), alpha=0.15, color="red", label="±2σ = ±2√t")
ax.set_title("Movimiento Browniano estándar")
ax.set_xlabel("t")
ax.legend()
plt.tight_layout()
plt.show()
```

---

## Ecuación de Black-Scholes — Movimiento Geométrico Browniano

```python
def simular_gbm(S0, mu, sigma, T, dt, n_trayectorias=1000, seed=42):
    """
    Simula trayectorias de Movimiento Geométrico Browniano.
    dS = μS dt + σS dW
    Solución exacta: S(t) = S₀ exp((μ - σ²/2)t + σW(t))
    """
    rng = np.random.default_rng(seed)
    n_pasos = int(T / dt)
    t = np.linspace(0, T, n_pasos + 1)

    # Simulación con solución exacta (sin error de discretización)
    dW = rng.normal(0, np.sqrt(dt), (n_trayectorias, n_pasos))
    W = np.concatenate([np.zeros((n_trayectorias, 1)), dW.cumsum(axis=1)], axis=1)
    S = S0 * np.exp((mu - 0.5*sigma**2) * t + sigma * W)
    return t, S

# Parámetros de ejemplo
t, S = simular_gbm(S0=100, mu=0.05, sigma=0.2, T=1.0, dt=1/252)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i in range(min(50, len(S))):
    axes[0].plot(t, S[i], alpha=0.15, linewidth=0.6, color="#2563eb")
axes[0].set_title("1000 trayectorias GBM")
axes[0].set_xlabel("Tiempo (años)")
axes[0].set_ylabel("Precio")

# Distribución del precio final vs lognormal teórico
S_final = S[:, -1]
axes[1].hist(S_final, bins=50, density=True, edgecolor="white", alpha=0.7)
mu_ln = np.log(100) + (0.05 - 0.5*0.2**2)*1.0
sigma_ln = 0.2 * np.sqrt(1.0)
x_range = np.linspace(S_final.min(), S_final.max(), 200)
axes[1].plot(x_range, stats.lognorm.pdf(x_range, s=sigma_ln, scale=np.exp(mu_ln)),
             "r-", lw=2, label="Log-normal teórica")
axes[1].set_title("Distribución del precio final")
axes[1].legend()
plt.tight_layout()
plt.show()
```

---

## Cadenas de Markov — MCMC básico

```python
# ── Metropolis-Hastings para muestrear una distribución ────────
def metropolis_hastings(log_target, x0, n_iter=50_000, step=0.5, seed=42):
    """
    Muestrea de una distribución proporcional a exp(log_target(x)).
    """
    rng = np.random.default_rng(seed)
    samples = np.zeros(n_iter)
    x = x0
    n_aceptado = 0

    for i in range(n_iter):
        x_prop = x + rng.normal(0, step)             # propuesta
        log_ratio = log_target(x_prop) - log_target(x)
        if np.log(rng.uniform()) < log_ratio:        # aceptar/rechazar
            x = x_prop
            n_aceptado += 1
        samples[i] = x

    print(f"Tasa de aceptación: {n_aceptado/n_iter:.2%}")
    return samples

# Target: mezcla de dos gaussianas
def log_mezcla(x):
    p1 = stats.norm.pdf(x, loc=-2, scale=0.8)
    p2 = stats.norm.pdf(x, loc=2, scale=0.8)
    return np.log(0.4*p1 + 0.6*p2 + 1e-300)

muestras = metropolis_hastings(log_mezcla, x0=0.0, n_iter=100_000)
burn_in = 10_000
muestras_validas = muestras[burn_in:]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(muestras[:5000], lw=0.4)
axes[0].set_title("Traza de la cadena (primeros 5000 pasos)")
axes[0].axvline(burn_in, color="red", linestyle="--", label="Burn-in")

x_range = np.linspace(-5, 5, 200)
axes[1].hist(muestras_validas, bins=80, density=True, edgecolor="white", alpha=0.7)
axes[1].plot(x_range, np.exp([log_mezcla(xi) for xi in x_range]),
             "r-", lw=2, label="Distribución objetivo")
axes[1].set_title("Distribución muestreada vs objetivo")
axes[1].legend()
plt.tight_layout()
plt.show()
```

---

## Permutation tests — alternativa no paramétrica

```python
def permutation_test(grupo_a, grupo_b, estadistico=np.mean,
                     n_iter=10_000, seed=42):
    """
    Test de permutación para comparar dos grupos.
    H₀: los dos grupos provienen de la misma distribución.
    """
    rng = np.random.default_rng(seed)
    obs_diff = estadistico(grupo_a) - estadistico(grupo_b)
    combinado = np.concatenate([grupo_a, grupo_b])
    na = len(grupo_a)

    diffs = np.array([
        estadistico(combinado[perm := rng.permutation(len(combinado))][:na]) -
        estadistico(combinado[perm][na:])
        for _ in range(n_iter)
    ])

    p_val = np.mean(np.abs(diffs) >= np.abs(obs_diff))
    return obs_diff, p_val, diffs

a = rng.normal(10, 2, 40)
b = rng.normal(11.5, 2, 40)

diff_obs, p, dist_nula = permutation_test(a, b)
print(f"Diferencia observada: {diff_obs:.3f}")
print(f"p-valor permutación: {p:.4f}")
```

---

## Ver también

- [[01_scipy_stats_linalg]] — distribuciones y tests que se usan en simulación
- [[02_scipy_optimize]] — Monte Carlo para optimización estocástica
- [[../02_datos_visualizacion/01_numpy|NumPy]] — generación de números aleatorios con `np.random.default_rng`
- [[../04_machine_learning/04_evaluacion|Evaluación ML]] — bootstrapping y permutation tests para evaluar modelos
