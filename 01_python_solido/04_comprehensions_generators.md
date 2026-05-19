---
aliases: [comprehensions, generators, iteradores, yield, itertools]
tags: [python/fundamentos, comprehensions, generators, itertools]
fase: 1
tema: comprehensions y generators
libs: [itertools, functools]
---

# 04 — Comprehensions y Generators

← [[03_oop]] | [[README|📘 Fase 1]] | Siguiente: [[05_errores_modulos]] →

---

## List Comprehensions

> [!NOTE]
> Forma pythónica de construir listas. Más legible y generalmente más rápida que un `for` + `append`.

```python
# Forma básica
cuadrados = [x**2 for x in range(10)]

# Con condición (filter)
pares = [x for x in range(20) if x % 2 == 0]

# Con transformación y filtro
resultado = [x**2 for x in range(20) if x % 2 == 0]

# Doble loop (producto cartesiano)
pares_xy = [(x, y) for x in range(3) for y in range(3)]
# [(0,0),(0,1),(0,2),(1,0),...]

# Anidada (aplanar lista de listas)
matriz = [[1,2,3],[4,5,6],[7,8,9]]
plana = [elem for fila in matriz for elem in fila]
# [1,2,3,4,5,6,7,8,9]
```

> [!WARNING]
> No abuses de las comprehensions anidadas — si tienes más de 2 niveles, una función con nombre es más clara. El objetivo es legibilidad, no mostrar que sabes hacerlo.

---

## Dict y Set Comprehensions

```python
# Dict comprehension
palabras = ["hola", "mundo", "python"]
longitudes = {p: len(p) for p in palabras}
# {'hola': 4, 'mundo': 5, 'python': 6}

# Invertir un dict
original = {"a": 1, "b": 2, "c": 3}
invertido = {v: k for k, v in original.items()}
# {1: 'a', 2: 'b', 3: 'c'}

# Set comprehension
vocales_en = {c for c in "programacion" if c in "aeiou"}
# {'a', 'o', 'i'}
```

---

## Generators — iteración perezosa

> [!NOTE]
> Un generator produce valores **uno a la vez** bajo demanda, sin cargar todo en memoria. Clave para trabajar con datasets grandes.

```python
# Generator expression (como list comp pero con paréntesis)
gen = (x**2 for x in range(1_000_000))   # ← no usa memoria aún

next(gen)   # 0  — calcula solo cuando se pide
next(gen)   # 1
next(gen)   # 4

# Se puede iterar como cualquier iterable
suma = sum(x**2 for x in range(1_000_000))   # eficiente
```

```python
# Función generadora con yield
def leer_en_bloques(ruta: str, tamaño: int = 1000):
    """Itera sobre un archivo grande en chunks sin cargarlo todo."""
    with open(ruta) as f:
        while bloque := f.read(tamaño):
            yield bloque

for bloque in leer_en_bloques("archivo_grande.txt"):
    procesar(bloque)
```

> [!TIP]
> PyTorch usa este patrón en sus `DataLoader` — carga batches bajo demanda en lugar de todo el dataset. Pandas tiene `pd.read_csv(..., chunksize=N)` para lo mismo.

---

## `yield` — funciones generadoras

```python
def fibonacci():
    """Genera números de Fibonacci infinitamente."""
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b

gen = fibonacci()
[next(gen) for _ in range(8)]   # [0, 1, 1, 2, 3, 5, 8, 13]

# Tomar los primeros N
from itertools import islice
list(islice(fibonacci(), 10))   # [0,1,1,2,3,5,8,13,21,34]
```

```python
# yield from — delegar en otro iterable
def chain_personalizada(*iterables):
    for it in iterables:
        yield from it

list(chain_personalizada([1,2], [3,4], [5]))   # [1,2,3,4,5]
```

---

## Protocolo iterador

> [!NOTE]
> Python define iteración a través de dos métodos: `__iter__` (retorna el iterador) y `__next__` (retorna el siguiente valor o lanza `StopIteration`).

```python
class Rango:
    """Implementación manual de range() para entender el protocolo."""

    def __init__(self, inicio, fin, paso=1):
        self.actual = inicio
        self.fin = fin
        self.paso = paso

    def __iter__(self):
        return self   # es su propio iterador

    def __next__(self):
        if self.actual >= self.fin:
            raise StopIteration
        valor = self.actual
        self.actual += self.paso
        return valor

list(Rango(0, 5))      # [0, 1, 2, 3, 4]
list(Rango(0, 10, 2))  # [0, 2, 4, 6, 8]
```

---

## `itertools` — combinadores de iterables

> [!TIP]
> `itertools` es uno de los módulos más útiles para data processing. Memorizar los 6-8 más comunes ahorra mucho código.

```python
import itertools as it

# chain — concatenar iterables
list(it.chain([1,2], [3,4], [5]))          # [1,2,3,4,5]

# islice — slice sobre iterables
list(it.islice(range(100), 5, 15, 2))      # [5,7,9,11,13]

# product — producto cartesiano
list(it.product([1,2], ["a","b"]))
# [(1,'a'),(1,'b'),(2,'a'),(2,'b')]

# combinations / permutations
list(it.combinations([1,2,3], 2))   # [(1,2),(1,3),(2,3)]
list(it.permutations([1,2,3], 2))   # [(1,2),(1,3),(2,1),...]

# groupby — agrupar consecutivos iguales (¡ordenar antes!)
datos = sorted([("A",1),("B",2),("A",3)], key=lambda x: x[0])
for clave, grupo in it.groupby(datos, key=lambda x: x[0]):
    print(clave, list(grupo))
# A [('A', 1), ('A', 3)]
# B [('B', 2)]

# accumulate — suma/producto acumulado
list(it.accumulate([1,2,3,4,5]))            # [1,3,6,10,15]
list(it.accumulate([1,2,3,4,5], lambda a,b: a*b))  # [1,2,6,24,120]

# takewhile / dropwhile
list(it.takewhile(lambda x: x < 5, [1,2,3,4,5,6]))  # [1,2,3,4]
list(it.dropwhile(lambda x: x < 5, [1,2,3,4,5,6]))  # [5,6]
```

---

## Comparación: comprehension vs generator

```python
datos = range(1_000_000)

# List comprehension — todo en memoria
lista = [x**2 for x in datos]         # ~8MB en memoria

# Generator — solo el próximo valor
gen = (x**2 for x in datos)           # ~200 bytes

# ¿Cuándo usar cada uno?
# Lista: necesitas índices, len(), múltiples pasadas, o el resultado completo
# Generator: una sola pasada, datos grandes, pipeline de transformaciones
```

> [!TIP]
> Para pipelines de preprocesamiento en datos grandes, encadena generators:
> ```python
> lineas = (l.strip() for l in open("datos.csv"))
> no_vacias = (l for l in lineas if l)
> filas = (l.split(",") for l in no_vacias)
> # Todo se evalúa lazy — cero overhead de memoria intermedia
> ```

---

## Ver también

- [[02_funciones_lambdas]] — `map`, `filter`, `functools.reduce` como alternativas
- [[03_oop]] — `__iter__` y `__next__` en el contexto de clases
- Fase 2: [[../02_datos_visualizacion/README]] — numpy y pandas usan iteración eficiente internamente
