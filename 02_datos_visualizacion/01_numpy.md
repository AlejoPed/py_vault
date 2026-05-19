---
aliases: [numpy, arrays, broadcasting, vectorización]
tags: [numpy, arrays, vectorizacion, ciencia-de-datos]
fase: 2
tema: NumPy — arrays y operaciones
libs: [numpy]
---

# 01 — NumPy: Arrays y Operaciones

← [[../INDEX|🏠 Home]] | [[README|📊 Fase 2]] | Siguiente: [[02_pandas]] →

---

## ¿Por qué NumPy?

> [!NOTE]
> Python nativo es lento para cómputo numérico porque las listas son genéricas (cada elemento es un objeto Python con overhead). NumPy almacena datos en bloques de memoria contigua con tipo fijo → operaciones hasta 100× más rápidas gracias a SIMD y código C/Fortran subyacente.

```python
import numpy as np

# Comparación de velocidad
lista = list(range(1_000_000))
array = np.arange(1_000_000)

# %timeit sum(lista)        → ~17 ms
# %timeit np.sum(array)     → ~0.5 ms  (34× más rápido)
```

---

## Crear arrays

```python
# Desde listas de Python
a = np.array([1, 2, 3, 4, 5])
m = np.array([[1, 2, 3],
              [4, 5, 6]])

# Dtype explícito
f = np.array([1, 2, 3], dtype=np.float32)    # 32-bit float
i = np.array([1, 2, 3], dtype=np.int64)      # 64-bit int

# Constructores de arrays especiales
np.zeros((3, 4))          # matriz 3×4 de ceros
np.ones((2, 3))           # matriz 2×3 de unos
np.eye(4)                 # identidad 4×4
np.full((3, 3), 7.0)      # matriz 3×3 de 7.0

# Rangos
np.arange(0, 10, 2)       # [0, 2, 4, 6, 8]  — como range()
np.linspace(0, 1, 5)      # [0., 0.25, 0.5, 0.75, 1.]  — N puntos equiespaciados
np.logspace(0, 3, 4)      # [1., 10., 100., 1000.]

# Aleatorios (siempre fijar semilla para reproducibilidad)
rng = np.random.default_rng(seed=42)
rng.random((3, 3))        # uniforme [0, 1)
rng.normal(0, 1, (3, 3))  # normal estándar
rng.integers(0, 10, 5)    # enteros [0, 10)
```

> [!TIP]
> Usa `np.random.default_rng(seed)` en lugar del antiguo `np.random.seed()`. Es más moderno, thread-safe y genera mejor calidad de aleatoriedad.

---

## Atributos esenciales

```python
a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)

a.shape      # (2, 3)    — dimensiones
a.ndim       # 2         — número de dimensiones
a.size       # 6         — total de elementos
a.dtype      # float64   — tipo de dato
a.itemsize   # 8         — bytes por elemento
a.nbytes     # 48        — bytes totales
```

---

## Indexing y Slicing

```python
a = np.array([[10, 20, 30],
              [40, 50, 60],
              [70, 80, 90]])

# Indexing básico
a[0, 1]      # 20  — fila 0, columna 1
a[2, -1]     # 90  — última columna

# Slicing [fila_ini:fila_fin, col_ini:col_fin]
a[0:2, 1:]   # [[20,30],[50,60]] — filas 0-1, columnas 1-2
a[:, 1]      # [20, 50, 80]     — toda la columna 1
a[1:, :]     # filas 1 y 2 completas

# Fancy indexing — índices arbitrarios
indices = [0, 2]
a[indices]               # [[10,20,30],[70,80,90]]
a[[0,1],[1,2]]           # [20, 60] — pares (0,1) y (1,2)

# Boolean indexing — esencial en análisis de datos
mask = a > 30
a[mask]                  # [40, 50, 60, 70, 80, 90]
a[a % 20 == 0]           # [20, 40, 60, 80]
```

> [!WARNING]
> El slicing de NumPy NO crea copias — retorna una **vista** del mismo buffer de memoria. Modificar la vista modifica el original.
> ```python
> original = np.array([1, 2, 3, 4, 5])
> vista = original[1:4]
> vista[0] = 99
> original   # array([ 1, 99,  3,  4,  5])  ← modificado!
>
> # Para copiar explícitamente:
> copia = original[1:4].copy()
> ```

---

## Reshape y manipulación de forma

```python
a = np.arange(12)

a.reshape(3, 4)         # 3 filas × 4 columnas (no copia)
a.reshape(2, 2, 3)      # tensor 3D
a.reshape(-1, 3)        # -1 = inferir esa dimensión (4×3)
a.reshape(3, -1)        # (3×4)

# Transponer
m = np.array([[1, 2, 3], [4, 5, 6]])
m.T                     # transpuesta (3×2)
np.transpose(m, (1, 0)) # equivalente

# Aplanar
m.flatten()             # copia 1D
m.ravel()               # vista 1D (más eficiente)

# Agregar/quitar dimensiones
v = np.array([1, 2, 3])          # shape (3,)
v[np.newaxis, :]                 # shape (1, 3)  — agregar eje fila
v[:, np.newaxis]                 # shape (3, 1)  — agregar eje columna
np.expand_dims(v, axis=0)        # igual que newaxis
v.squeeze()                      # eliminar dimensiones de tamaño 1
```

---

## Broadcasting

> [!NOTE]
> Broadcasting permite operar arrays de formas distintas sin copiar datos. NumPy expande automáticamente las dimensiones que tienen tamaño 1.

```python
# Regla: dimensiones compatibles si son iguales o una de ellas es 1
# (se comparan de derecha a izquierda)

# Escalar + array
a = np.array([1, 2, 3])
a + 10              # [11, 12, 13]  — 10 se "expande" a [10, 10, 10]

# Vector columna + vector fila → matriz
col = np.array([[1], [2], [3]])    # shape (3, 1)
fila = np.array([10, 20, 30])      # shape (3,) → (1, 3)
col + fila
# [[11, 21, 31],
#  [12, 22, 32],
#  [13, 23, 33]]

# Caso práctico: normalizar cada columna de una matriz
datos = rng.normal(0, 1, (100, 5))   # 100 muestras, 5 features
media = datos.mean(axis=0)           # (5,)  — media de cada columna
std = datos.std(axis=0)              # (5,)
normalizado = (datos - media) / std  # broadcasting: (100,5) - (5,) → OK
```

---

## Operaciones vectorizadas (ufuncs)

```python
a = np.array([1.0, 4.0, 9.0, 16.0])

# Matemáticas elementales
np.sqrt(a)          # [1., 2., 3., 4.]
np.exp(a)           # e^x
np.log(a)           # ln(x)
np.log2(a)          # log base 2
np.abs(a)           # valor absoluto
np.power(a, 2)      # a^2, equivalente a a**2

# Trigonométricas
np.sin(np.pi / 2)   # 1.0
np.cos(0)           # 1.0

# Comparaciones → booleanos
a > 5               # [False, False, True, True]
np.where(a > 5, a, 0)  # [0., 0., 9., 16.]
```

---

## Operaciones de reducción

```python
m = np.array([[1, 2, 3],
              [4, 5, 6]])

# Sin axis → aplica sobre todos los elementos
m.sum()             # 21
m.mean()            # 3.5
m.std()             # 1.7078...
m.min(), m.max()    # 1, 6

# Con axis=0 → reduce a lo largo de filas (resultado por columna)
m.sum(axis=0)       # [5, 7, 9]
m.mean(axis=0)      # [2.5, 3.5, 4.5]

# Con axis=1 → reduce a lo largo de columnas (resultado por fila)
m.sum(axis=1)       # [6, 15]
m.mean(axis=1)      # [2., 5.]

# keepdims → mantiene la dimensionalidad (útil para broadcasting posterior)
m.mean(axis=0, keepdims=True)    # shape (1, 3) en lugar de (3,)
```

---

## Álgebra lineal

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

# Producto matricial
A @ B               # o np.matmul(A, B)
np.dot(A, B)        # equivalente para 2D

# Producto elemento a elemento
A * B               # [[5,12],[21,32]]

# Operaciones de linalg
np.linalg.det(A)                      # determinante
np.linalg.inv(A)                      # inversa
np.linalg.eig(A)                      # eigenvalores y eigenvectores
vals, vecs = np.linalg.eigh(A)        # versión estable para matrices simétricas
U, S, Vt = np.linalg.svd(A)          # descomposición SVD
np.linalg.norm(A)                     # norma de Frobenius
np.linalg.solve(A, np.array([1, 2]))  # sistema Ax = b
```

---

## Apilado y concatenación

```python
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])

np.vstack([a, b])       # apilar verticalmente → (4,2)
np.hstack([a, b])       # apilar horizontalmente → (2,4)
np.concatenate([a, b], axis=0)   # equivalente a vstack
np.concatenate([a, b], axis=1)   # equivalente a hstack

# Para múltiples arrays
arrays = [np.random.randn(10) for _ in range(5)]
np.stack(arrays, axis=0)    # (5, 10) — nueva dimensión
np.concatenate(arrays)      # (50,)  — en la dimensión existente
```

---

## Manejo de valores especiales

```python
a = np.array([1.0, np.nan, np.inf, -np.inf, 2.0])

np.isnan(a)          # [F, T, F, F, F]
np.isinf(a)          # [F, F, T, T, F]
np.isfinite(a)       # [T, F, F, F, T]

np.nanmean(a)        # ignora NaN → 1.5
np.nansum(a)         # ignora NaN
np.nanmax(a)         # ignora NaN y ±inf
```

> [!TIP]
> `np.nan` es un float, así que solo aparece en arrays de tipo float. En enteros no existe NaN nativo — pandas usa sus propios tipos nullable para esto.

---

## Guardado y carga

```python
# Formato numpy (binario, rápido)
np.save("array.npy", a)
a_cargado = np.load("array.npy")

# Múltiples arrays
np.savez("datos.npz", X=X_train, y=y_train)
datos = np.load("datos.npz")
X = datos["X"]

# CSV (para interoperabilidad)
np.savetxt("datos.csv", m, delimiter=",", fmt="%.4f")
m_cargado = np.loadtxt("datos.csv", delimiter=",")
```

---

## Patrones comunes en ciencia de datos

```python
# 1. One-hot encoding manual
clases = np.array([0, 2, 1, 0, 2])
n_clases = 3
one_hot = np.eye(n_clases)[clases]
# [[1,0,0],[0,0,1],[0,1,0],[1,0,0],[0,0,1]]

# 2. Normalización de un dataset completo
def normalizar_zscore(X):
    media = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    return (X - media) / (std + 1e-8)   # +1e-8 evita división por cero

# 3. División train/test manual
def train_test_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    n = len(X)
    indices = rng.permutation(n)
    n_test = int(n * test_size)
    return X[indices[n_test:]], X[indices[:n_test]], y[indices[n_test:]], y[indices[:n_test]]

# 4. Distancia euclidiana entre dos matrices (vectorizada)
def distancias_euclidianas(A, B):
    # A: (n, d), B: (m, d) → resultado: (n, m)
    diff = A[:, np.newaxis, :] - B[np.newaxis, :, :]   # (n, m, d)
    return np.sqrt((diff**2).sum(axis=2))
```

---

## Ver también

- [[02_pandas]] — pandas usa arrays NumPy internamente
- [[../01_python_solido/04_comprehensions_generators|Generators]] — numpy reemplaza loops con operaciones vectorizadas
- [[../03_computo_cientifico/README|Fase 3]] — scipy extiende numpy para cómputo científico
