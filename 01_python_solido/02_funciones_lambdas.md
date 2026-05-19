---
aliases: [funciones, lambdas, closures, decoradores, args kwargs]
tags: [python/fundamentos, funciones, functional]
fase: 1
tema: funciones, lambdas y closures
libs: [functools]
---

# 02 — Funciones, Lambdas y Closures

← [[01_tipos_estructuras]] | [[README|📘 Fase 1]] | Siguiente: [[03_oop]] →

---

## Funciones: anatomía completa

```python
def calcular_media(valores: list[float], pesos: list[float] | None = None) -> float:
    """
    Calcula la media (ponderada o simple).

    Args:
        valores: Lista de valores numéricos.
        pesos: Pesos opcionales. Si None, media simple.

    Returns:
        Media calculada.
    """
    if pesos is None:
        return sum(valores) / len(valores)
    return sum(v * p for v, p in zip(valores, pesos)) / sum(pesos)
```

> [!TIP]
> Usa **type hints** siempre. No son obligatorios, pero hacen el código más legible y activan el autocompletado en editores. Son especialmente útiles cuando compartes código o lo revisas meses después.

---

## `*args` y `**kwargs`

> [!NOTE]
> `*args` captura argumentos posicionales extras como tupla. `**kwargs` captura argumentos por nombre extras como dict.

```python
def info(*args, **kwargs):
    print(args)    # tupla
    print(kwargs)  # dict

info(1, 2, 3, nombre="Ana", edad=30)
# (1, 2, 3)
# {'nombre': 'Ana', 'edad': 30}

# Desempacar en llamada a función
def suma(a, b, c):
    return a + b + c

nums = [1, 2, 3]
suma(*nums)        # desempaca lista como posicionales

config = {"a": 1, "b": 2, "c": 3}
suma(**config)     # desempaca dict como kwargs
```

> [!TIP]
> Patrón muy común en scikit-learn y PyTorch para pasar hiperparámetros de forma flexible:
> ```python
> def entrenar_modelo(X, y, **hparams):
>     lr = hparams.get("lr", 0.01)
>     epochs = hparams.get("epochs", 100)
>     ...
> ```

---

## Funciones de orden superior

> [!NOTE]
> Funciones que reciben o retornan otras funciones. Son la base de `map`, `filter`, `sorted` y del estilo funcional en Python.

```python
# map — aplicar función a cada elemento
nums = [1, 2, 3, 4, 5]
cuadrados = list(map(lambda x: x**2, nums))

# filter — conservar elementos que cumplen condición
pares = list(filter(lambda x: x % 2 == 0, nums))

# sorted con key personalizada
personas = [{"nombre": "Ana", "edad": 30}, {"nombre": "Luis", "edad": 25}]
por_edad = sorted(personas, key=lambda p: p["edad"])
por_nombre = sorted(personas, key=lambda p: p["nombre"], reverse=True)
```

> [!TIP]
> En pandas, `.apply()` y `.map()` son la versión vectorizada de estas ideas:
> ```python
> df["edad_doble"] = df["edad"].apply(lambda x: x * 2)
> ```

---

## Lambdas

> [!NOTE]
> Funciones anónimas de una expresión. Úsalas para operaciones simples en línea — si necesitas más de una línea, define una función normal.

```python
# Sintaxis: lambda argumentos: expresión
doble = lambda x: x * 2
doble(5)   # 10

# Lambdas con múltiples argumentos
producto = lambda x, y: x * y

# Usos típicos
nums = [3, 1, 4, 1, 5, 9, 2, 6]
sorted(nums, key=lambda x: -x)           # orden descendente
min(personas, key=lambda p: p["edad"])   # persona más joven
```

> [!WARNING]
> No asignes lambdas a variables con nombres descriptivos — eso es exactamente para lo que sirven las funciones con `def`. Las lambdas brillan como argumentos inline, no como funciones reutilizables.

---

## Closures

> [!NOTE]
> Una función que "recuerda" el entorno donde fue creada, incluso después de que ese entorno ya no existe.

```python
def crear_multiplicador(factor):
    def multiplicar(x):
        return x * factor   # 'factor' está en el closure
    return multiplicar

doble = crear_multiplicador(2)
triple = crear_multiplicador(3)

doble(5)    # 10
triple(5)   # 15

# Patrón útil: fábricas de funciones de preprocesamiento
def normalizar_con(media, std):
    def normalizar(x):
        return (x - media) / std
    return normalizar

norm = normalizar_con(media=100, std=15)
norm(115)   # 1.0
```

---

## Decoradores

> [!NOTE]
> Un decorador es una función que envuelve a otra función para extender su comportamiento. Sintaxis `@decorador` es azúcar sintáctica.

```python
import time
import functools

def cronometrar(func):
    @functools.wraps(func)   # preserva nombre y docstring
    def wrapper(*args, **kwargs):
        inicio = time.time()
        resultado = func(*args, **kwargs)
        fin = time.time()
        print(f"{func.__name__} tardó {fin-inicio:.4f}s")
        return resultado
    return wrapper

@cronometrar
def calcular_algo(n):
    return sum(range(n))

calcular_algo(1_000_000)
# calcular_algo tardó 0.0421s
```

```python
# Decorador con argumentos
def repetir(n_veces):
    def decorador(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for _ in range(n_veces):
                resultado = func(*args, **kwargs)
            return resultado
        return wrapper
    return decorador

@repetir(3)
def saludar(nombre):
    print(f"Hola {nombre}")

saludar("Ana")
# Hola Ana
# Hola Ana
# Hola Ana
```

> [!TIP]
> PyTorch usa `@torch.no_grad()` como decorador para deshabilitar el cálculo de gradientes durante inferencia. Scikit-learn usa `@property` en sus estimadores. Entender decoradores te ayuda a leer esas APIs.

---

## `functools` — herramientas funcionales

```python
from functools import partial, reduce, lru_cache

# partial — fijar algunos argumentos de una función
from functools import partial
potencia = lambda base, exp: base ** exp
cuadrado = partial(potencia, exp=2)
cubo = partial(potencia, exp=3)
cuadrado(4)   # 16

# reduce — acumular sobre iterable
from functools import reduce
from operator import mul
factorial = lambda n: reduce(mul, range(1, n+1))
factorial(5)   # 120

# lru_cache — memoización automática
from functools import lru_cache

@lru_cache(maxsize=None)
def fibonacci(n):
    if n < 2:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

fibonacci(100)   # instantáneo por caché
```

---

## Funciones puras vs. con efectos

> [!TIP]
> En ciencia de datos, preferir **funciones puras** (sin efectos secundarios, mismo input → mismo output) hace el código más fácil de testear y paralelizar.

```python
# ❌ Impura — modifica estado externo
resultados = []
def agregar_cuadrado(x):
    resultados.append(x**2)   # efecto secundario

# ✅ Pura — retorna nuevo valor, no modifica nada
def cuadrado(x):
    return x**2

resultados = [cuadrado(x) for x in [1,2,3]]
```

---

## Ver también

- [[01_tipos_estructuras]] — estructuras sobre las que operan estas funciones
- [[04_comprehensions_generators]] — alternativa funcional más pythónica a `map`/`filter`
- [[03_oop]] — métodos como funciones dentro de clases
