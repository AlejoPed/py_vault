---
aliases: [scipy stats, scipy linalg, estadística, álgebra lineal, tests hipótesis]
tags: [scipy, estadistica, algebra-lineal, ciencia-de-datos]
fase: 3
tema: SciPy — Estadística y Álgebra Lineal
libs: [scipy, numpy]
---

# 01 — SciPy: Estadística y Álgebra Lineal

← [[../INDEX|🏠 Home]] | [[README|🔬 Fase 3]] | Siguiente: [[02_scipy_optimize]] →

---

## ¿Por qué SciPy sobre NumPy?

> [!NOTE]
> NumPy da los bloques de construcción (arrays, operaciones). SciPy construye encima: distribuciones de probabilidad, tests estadísticos, descomposiciones matriciales avanzadas y algoritmos numéricos. En ML, la mayoría de los "algoritmos" son aplicaciones de estas herramientas.

```python
import numpy as np
from scipy import stats, linalg, special
```

---

## `scipy.stats` — Distribuciones de probabilidad

> [!NOTE]
> Cada distribución en `scipy.stats` es un objeto con métodos uniformes: `pdf`, `cdf`, `ppf`, `rvs`, `mean`, `std`, `interval`.

```python
from scipy import stats

# Distribución normal
dist = stats.norm(loc=100, scale=15)   # μ=100, σ=15

dist.pdf(115)          # densidad en x=115
dist.cdf(115)          # P(X ≤ 115) → 0.8413
dist.sf(115)           # P(X > 115) = 1 - cdf → 0.1587
dist.ppf(0.95)         # percentil 95 → 124.67
dist.interval(0.95)    # intervalo central al 95% → (70.6, 129.4)
dist.rvs(size=1000, random_state=42)   # muestras aleatorias

# Otras distribuciones comunes
stats.t(df=10)                         # t de Student
stats.chi2(df=5)                       # chi-cuadrado
stats.f(dfn=3, dfd=20)                 # F de Fisher
stats.binom(n=10, p=0.3)               # binomial
stats.poisson(mu=4.5)                  # Poisson
stats.expon(scale=2.0)                 # exponencial (scale = 1/λ)
stats.lognorm(s=0.5, scale=np.exp(2))  # log-normal
```

```python
# Ajustar una distribución a datos observados
datos = stats.norm.rvs(loc=50, scale=10, size=500, random_state=42)

# Ajuste automático (MLE)
mu, sigma = stats.norm.fit(datos)
print(f"μ estimado: {mu:.2f}, σ estimado: {sigma:.2f}")

# Comparar varias distribuciones
for nombre in ["norm", "t", "lognorm", "expon"]:
    dist_cls = getattr(stats, nombre)
    params = dist_cls.fit(datos)
    # Estadístico KS — qué tan bien ajusta
    ks_stat, p_val = stats.kstest(datos, nombre, args=params)
    print(f"{nombre:10s}: KS={ks_stat:.4f}, p={p_val:.4f}")
```

---

## Tests de hipótesis

> [!NOTE]
> Un test de hipótesis responde: "¿son estos datos consistentes con la hipótesis nula H₀, o hay evidencia suficiente para rechazarla?" El **p-valor** es la probabilidad de obtener datos tan extremos como los observados **si H₀ fuera cierta**.

```python
rng = np.random.default_rng(42)

# ── Tests de una muestra ────────────────────────────────────────
datos = rng.normal(100, 15, 50)

# ¿La media es igual a 100? (t-test una muestra)
stat, p = stats.ttest_1samp(datos, popmean=100)
print(f"t={stat:.3f}, p={p:.4f}")

# ¿Los datos son normales? (Shapiro-Wilk, recomendado n < 5000)
stat, p = stats.shapiro(datos)
print(f"Shapiro-Wilk: W={stat:.4f}, p={p:.4f}")

# ── Tests de dos muestras ───────────────────────────────────────
grupo_a = rng.normal(100, 15, 40)
grupo_b = rng.normal(108, 15, 40)

# t-test independiente (asume varianzas iguales o no)
stat, p = stats.ttest_ind(grupo_a, grupo_b, equal_var=False)  # Welch
print(f"t-test ind: t={stat:.3f}, p={p:.4f}")

# Mann-Whitney U (no paramétrico — no asume normalidad)
stat, p = stats.mannwhitneyu(grupo_a, grupo_b, alternative="two-sided")
print(f"Mann-Whitney: U={stat:.1f}, p={p:.4f}")

# t-test pareado (mediciones antes/después del mismo sujeto)
antes  = rng.normal(70, 10, 30)
despues = antes + rng.normal(5, 3, 30)   # mejora real de ~5
stat, p = stats.ttest_rel(antes, despues)
print(f"t-test pareado: t={stat:.3f}, p={p:.4f}")
```

```python
# ── Tests de más de dos grupos ──────────────────────────────────
g1 = rng.normal(10, 2, 30)
g2 = rng.normal(12, 2, 30)
g3 = rng.normal(11, 2, 30)

# ANOVA de un factor (asume normalidad y homocedasticidad)
stat, p = stats.f_oneway(g1, g2, g3)
print(f"ANOVA: F={stat:.3f}, p={p:.4f}")

# Kruskal-Wallis (alternativa no paramétrica a ANOVA)
stat, p = stats.kruskal(g1, g2, g3)
print(f"Kruskal-Wallis: H={stat:.3f}, p={p:.4f}")

# ── Tests de asociación (tablas de contingencia) ────────────────
tabla = np.array([[50, 30], [20, 60]])
chi2, p, dof, expected = stats.chi2_contingency(tabla)
print(f"χ²={chi2:.3f}, p={p:.4f}, gl={dof}")
```

> [!WARNING]
> **p < 0.05 no es magia.** Significa que, si H₀ fuera cierta, veríamos datos así solo el 5% de las veces. No dice nada sobre el tamaño del efecto ni la importancia práctica. Siempre reporta también el **effect size** (Cohen's d, η², etc.).

```python
# Effect size: Cohen's d para dos muestras
def cohen_d(a, b):
    n1, n2 = len(a), len(b)
    var_pooled = ((n1-1)*a.std()**2 + (n2-1)*b.std()**2) / (n1+n2-2)
    return (a.mean() - b.mean()) / np.sqrt(var_pooled)

d = cohen_d(grupo_a, grupo_b)
print(f"Cohen's d = {d:.3f}")  # |d| < 0.2 pequeño, ~0.5 medio, > 0.8 grande
```

---

## Estadísticos descriptivos

```python
datos = rng.normal(50, 10, 1000)

stats.describe(datos)
# → nobs, minmax, mean, variance, skewness, kurtosis

stats.skew(datos)           # asimetría
stats.kurtosis(datos)       # curtosis (exceso)
stats.sem(datos)            # error estándar de la media
stats.iqr(datos)            # rango intercuartílico
stats.trim_mean(datos, 0.1) # media recortada al 10%

# Percentiles y cuantiles
np.percentile(datos, [25, 50, 75])
stats.scoreatpercentile(datos, 90)

# Correlación con p-valor
x = rng.normal(0, 1, 100)
y = 0.6 * x + rng.normal(0, 0.8, 100)
r, p = stats.pearsonr(x, y)
rho, p = stats.spearmanr(x, y)   # no paramétrica
tau, p = stats.kendalltau(x, y)  # para rangos
print(f"Pearson r={r:.3f}, Spearman ρ={rho:.3f}")
```

---

## `scipy.linalg` — Álgebra lineal avanzada

> [!NOTE]
> `scipy.linalg` es más completa que `numpy.linalg`: soporta matrices sparse, tiene más descomposiciones y es generalmente más rápida para matrices grandes.

```python
from scipy import linalg

A = np.array([[4., 3.], [6., 3.]])
b = np.array([10., 12.])

# Resolver sistema Ax = b
x = linalg.solve(A, b)
# Verificar: A @ x ≈ b

# Mínimos cuadrados (sistema sobredeterminado)
A_rect = rng.normal(0, 1, (10, 3))
b_rect = rng.normal(0, 1, 10)
x_ls, residuals, rank, sv = linalg.lstsq(A_rect, b_rect)
```

```python
# ── Descomposiciones matriciales ────────────────────────────────

# LU — para sistemas de ecuaciones
P, L, U = linalg.lu(A)          # A = P @ L @ U
lu, piv = linalg.lu_factor(A)   # forma compacta
x = linalg.lu_solve((lu, piv), b)

# QR — para mínimos cuadrados y factorización ortogonal
Q, R = linalg.qr(A)             # A = Q @ R

# Cholesky — para matrices simétricas definidas positivas (covarianzas)
Sigma = np.array([[4., 2.], [2., 3.]])   # matriz de covarianza
L = linalg.cholesky(Sigma, lower=True)  # Σ = L @ L.T

# SVD — la más importante en ciencia de datos
U, s, Vt = linalg.svd(A)
# A = U @ diag(s) @ Vt
# s son los valores singulares (raíz de eigenvalores de AᵀA)

# Eigendescomposición
vals, vecs = linalg.eig(A)
vals_sym, vecs_sym = linalg.eigh(Sigma)   # para matrices simétricas (más estable)
```

```python
# ── SVD para compresión de rango k ─────────────────────────────
def comprimir_svd(A, k):
    """Aproximación de rango k usando SVD truncado."""
    U, s, Vt = linalg.svd(A, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

# Energía explicada por k componentes
def energia_acumulada(A):
    _, s, _ = linalg.svd(A, full_matrices=False)
    return np.cumsum(s**2) / np.sum(s**2)

# Ejemplo: imagen como matriz, comprimir con SVD
imagen = rng.random((100, 100))
for k in [5, 10, 20, 50]:
    reconstruida = comprimir_svd(imagen, k)
    error = np.linalg.norm(imagen - reconstruida, 'fro') / np.linalg.norm(imagen, 'fro')
    print(f"k={k:3d}: error relativo = {error:.4f}")
```

> [!TIP]
> SVD es la base matemática de PCA. Cuando sklearn hace `PCA(n_components=k)`, internamente calcula el SVD de la matriz de datos centrada y se queda con los k vectores singulares dominantes.

---

## Distribución Normal Multivariada

```python
# Media y covarianza
mu = np.array([0., 0.])
Sigma = np.array([[1., 0.8], [0.8, 1.]])

dist_mv = stats.multivariate_normal(mean=mu, cov=Sigma)

# Muestras
muestras = dist_mv.rvs(size=500, random_state=42)

# Densidad en un punto
dist_mv.pdf([0.5, 0.3])

# Log-verosimilitud (para estimación de parámetros)
log_lv = dist_mv.logpdf(muestras).sum()
```

---

## Ver también

- [[../02_datos_visualizacion/01_numpy|NumPy]] — base de todas estas operaciones
- [[02_scipy_optimize]] — optimización numérica (minimización, ajuste de curvas)
- [[../04_machine_learning/03_no_supervisado|PCA]] — SVD aplicado en reducción dimensional
