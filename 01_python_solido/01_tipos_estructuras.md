---
aliases: [tipos, estructuras de datos, listas, diccionarios, sets, tuplas]
tags: [python/fundamentos, tipos, estructuras]
fase: 1
tema: tipos y estructuras de datos
libs: []
---

# 01 — Tipos y Estructuras de Datos

← [[../INDEX|🏠 Home]] | [[README|📘 Fase 1]] | Siguiente: [[02_funciones_lambdas]] →

---

## Tipos numéricos

> [!NOTE]
> Python tiene `int` de precisión arbitraria y `float` de 64 bits (IEEE 754). Para cómputo científico, numpy introduce sus propios tipos (`np.float32`, `np.int64`, etc.).

```python
x = 1_000_000      # int — guiones bajos para legibilidad
y = 3.14           # float
z = 2 + 3j         # complex — útil en señales y FFT
```

> [!WARNING]
> Nunca uses `float` para comparaciones exactas.
> ```python
> 0.1 + 0.2 == 0.3   # False — error de precisión flotante
> abs(0.1 + 0.2 - 0.3) < 1e-9   # ✅ forma correcta
> ```

---

## Strings

```python
s = "hola mundo"

# Métodos más útiles en datos
s.strip()          # quitar espacios/saltos
s.split(",")       # partir por separador
s.replace("a","@") # reemplazar
s.startswith("h")  # bool
",".join(["a","b","c"])  # "a,b,c"

# f-strings (úsalos siempre)
nombre = "María"
f"Hola {nombre}, tienes {2+3} mensajes"

# Multiline (útil para queries SQL o prompts)
query = """
    SELECT *
    FROM tabla
    WHERE id = 1
"""
```

> [!TIP]
> En pandas, los métodos de string se acceden con `.str.metodo()` sobre una Series — misma API que los strings nativos.

---

## Listas

> [!NOTE]
> Mutable, ordenada, permite duplicados. La estructura más usada en Python.

```python
nums = [1, 2, 3, 4, 5]

# Slicing — [inicio:fin:paso]
nums[1:3]      # [2, 3]
nums[::-1]     # [5, 4, 3, 2, 1] — invertir
nums[::2]      # [1, 3, 5] — cada dos

# Operaciones
nums.append(6)          # agregar al final
nums.extend([7, 8])     # agregar múltiples
nums.insert(0, 0)       # insertar en posición
nums.pop()              # sacar último
nums.pop(0)             # sacar por índice
nums.remove(3)          # sacar por valor (primera ocurrencia)
nums.sort()             # ordenar in-place
sorted(nums)            # nueva lista ordenada
```

> [!WARNING]
> `lista2 = lista1` NO es una copia — apuntan al mismo objeto.
> ```python
> lista1 = [1, 2, 3]
> lista2 = lista1          # ⚠️ misma referencia
> lista2 = lista1.copy()   # ✅ copia superficial
> lista2 = lista1[:]       # ✅ también copia
> import copy
> lista2 = copy.deepcopy(lista1)  # ✅ copia profunda (listas anidadas)
> ```

---

## Tuplas

> [!NOTE]
> Inmutable, ordenada. Usar cuando los datos no deben cambiar. Más rápidas que las listas.

```python
punto = (3.0, 4.0)
x, y = punto           # unpacking

# Named tuples — más legibles
from collections import namedtuple
Punto = namedtuple("Punto", ["x", "y"])
p = Punto(3.0, 4.0)
p.x   # 3.0

# Retornar múltiples valores en funciones
def minmax(lst):
    return min(lst), max(lst)   # retorna tupla

mn, mx = minmax([3, 1, 4, 1, 5])
```

> [!TIP]
> En numpy/pandas, las dimensiones de arrays se representan como tuplas: `array.shape` → `(100, 3)`.

---

## Diccionarios

> [!NOTE]
> Clave-valor, mutable, **ordenado por inserción** desde Python 3.7+. La estructura más versátil para datos estructurados.

```python
persona = {"nombre": "Ana", "edad": 30, "activo": True}

# Acceso seguro
persona["nombre"]              # "Ana" — KeyError si no existe
persona.get("email", "N/A")    # "N/A" — default seguro

# Modificar
persona["edad"] = 31
persona.update({"ciudad": "CDMX", "edad": 32})  # múltiples

# Iterar
for k, v in persona.items():
    print(f"{k}: {v}")

list(persona.keys())
list(persona.values())

# Eliminar
del persona["activo"]
persona.pop("ciudad", None)    # sin error si no existe

# Dict comprehension
cuadrados = {n: n**2 for n in range(1, 6)}
# {1:1, 2:4, 3:9, 4:16, 5:25}
```

> [!TIP]
> En pandas, un `dict` con listas de igual longitud se convierte directamente en DataFrame:
> ```python
> import pandas as pd
> df = pd.DataFrame({"x": [1,2,3], "y": [4,5,6]})
> ```

---

## Sets

> [!NOTE]
> Colección no ordenada, sin duplicados. Ideal para operaciones de conjuntos y eliminar duplicados.

```python
a = {1, 2, 3, 4}
b = {3, 4, 5, 6}

a | b    # unión      → {1,2,3,4,5,6}
a & b    # intersección → {3,4}
a - b    # diferencia   → {1,2}
a ^ b    # diferencia simétrica → {1,2,5,6}

# Eliminar duplicados de lista (no preserva orden)
lista = [1, 2, 2, 3, 3, 3]
sin_dup = list(set(lista))

# Membership test — O(1) vs O(n) en listas
"python" in {"python", "java", "rust"}  # ✅ muy rápido
```

---

## `collections` — estructuras especializadas

> [!TIP]
> El módulo `collections` extiende las estructuras nativas. Muy usado en data processing.

```python
from collections import Counter, defaultdict, deque, OrderedDict

# Counter — contar ocurrencias
palabras = ["a", "b", "a", "c", "b", "a"]
c = Counter(palabras)      # Counter({'a':3, 'b':2, 'c':1})
c.most_common(2)           # [('a',3), ('b',2)]

# defaultdict — evitar KeyError en acumuladores
from collections import defaultdict
grupos = defaultdict(list)
for nombre, dept in [("Ana","IT"), ("Luis","IT"), ("Eva","HR")]:
    grupos[dept].append(nombre)
# {'IT': ['Ana', 'Luis'], 'HR': ['Eva']}

# deque — cola eficiente O(1) en ambos extremos
cola = deque([1, 2, 3])
cola.appendleft(0)   # [0, 1, 2, 3]
cola.popleft()       # 0
```

---

## Elegir la estructura correcta

| Necesito... | Usar |
|-------------|------|
| Secuencia mutable | `list` |
| Secuencia inmutable / shape | `tuple` |
| Clave-valor | `dict` |
| Sin duplicados / operaciones de conjuntos | `set` |
| Contar elementos | `Counter` |
| Acumulador por grupo | `defaultdict(list)` |
| Cola FIFO eficiente | `deque` |
| Registro con nombre | `namedtuple` o `dataclass` |

---

## Ver también

- [[02_funciones_lambdas]] — cómo operar sobre estas estructuras
- [[04_comprehensions_generators]] — crear y transformar estructuras eficientemente
- Fase 2: [[../02_datos_visualizacion/README]] — numpy arrays y pandas DataFrames como extensiones de estas ideas
