---
aliases: [OOP, clases, herencia, dataclass, protocolo]
tags: [python/fundamentos, OOP, clases]
fase: 1
tema: programación orientada a objetos
libs: [dataclasses, abc]
---

# 03 — OOP Práctica

← [[02_funciones_lambdas]] | [[README|📘 Fase 1]] | Siguiente: [[04_comprehensions_generators]] →

---

## Por qué importa en ciencia de datos

> [!NOTE]
> PyTorch modela redes neuronales como clases. Scikit-learn define estimadores con OOP. Entender `__init__`, herencia y métodos especiales es esencial para usar (y extender) estas librerías.

---

## Anatomía de una clase

```python
class Dataset:
    """Representa un conjunto de datos tabular."""

    # Atributo de clase — compartido por todas las instancias
    version = "1.0"

    def __init__(self, nombre: str, datos: list):
        # Atributos de instancia
        self.nombre = nombre
        self._datos = datos        # _ = convención: "privado"
        self.__tamaño = len(datos) # __ = name mangling (más privado)

    def __len__(self):
        return self.__tamaño

    def __repr__(self):
        return f"Dataset(nombre={self.nombre!r}, n={len(self)})"

    def __str__(self):
        return f"Dataset '{self.nombre}' con {len(self)} registros"

    def resumen(self) -> dict:
        return {"nombre": self.nombre, "n": len(self)}

    @property
    def datos(self):
        """Acceso de solo lectura a los datos."""
        return self._datos

    @classmethod
    def desde_csv(cls, ruta: str):
        """Constructor alternativo desde archivo."""
        import csv
        with open(ruta) as f:
            datos = list(csv.DictReader(f))
        return cls(nombre=ruta, datos=datos)

    @staticmethod
    def validar_tipos(datos: list) -> bool:
        """No necesita acceso a la instancia ni a la clase."""
        return isinstance(datos, list)


ds = Dataset("iris", [[1,2],[3,4]])
len(ds)      # 2
repr(ds)     # Dataset(nombre='iris', n=2)
```

---

## Métodos especiales (Dunder methods)

> [!NOTE]
> Los métodos `__xx__` definen cómo se comporta tu clase con operadores y funciones nativas de Python.

```python
class Vector:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __add__(self, otro):          # v1 + v2
        return Vector(self.x + otro.x, self.y + otro.y)

    def __mul__(self, escalar):       # v * 3
        return Vector(self.x * escalar, self.y * escalar)

    def __eq__(self, otro):           # v1 == v2
        return self.x == otro.x and self.y == otro.y

    def __abs__(self):                # abs(v)
        return (self.x**2 + self.y**2) ** 0.5

    def __iter__(self):               # for c in v / list(v)
        yield self.x
        yield self.y

    def __getitem__(self, idx):       # v[0], v[1]
        return (self.x, self.y)[idx]

    def __repr__(self):
        return f"Vector({self.x}, {self.y})"


v1 = Vector(1, 2)
v2 = Vector(3, 4)
v1 + v2        # Vector(4, 6)
abs(v1)        # 2.23...
list(v1)       # [1, 2]
v1[0]          # 1
```

> [!TIP]
> Numpy usa `__add__`, `__mul__`, etc. para hacer que `array1 + array2` funcione elemento a elemento. PyTorch hace lo mismo con tensores.

---

## Herencia

```python
class Modelo:
    """Clase base para modelos."""

    def __init__(self, nombre: str):
        self.nombre = nombre
        self._entrenado = False

    def entrenar(self, X, y):
        raise NotImplementedError("Subclase debe implementar entrenar()")

    def predecir(self, X):
        if not self._entrenado:
            raise RuntimeError("Modelo no entrenado aún")
        return self._predecir(X)

    def _predecir(self, X):
        raise NotImplementedError


class RegresionLineal(Modelo):

    def __init__(self):
        super().__init__(nombre="RegresionLineal")
        self.coef_ = None
        self.intercept_ = None

    def entrenar(self, X, y):
        # lógica de entrenamiento...
        self._entrenado = True
        return self

    def _predecir(self, X):
        return X @ self.coef_ + self.intercept_
```

> [!TIP]
> Este patrón es exactamente cómo funciona scikit-learn: `BaseEstimator` define la interfaz, cada modelo hereda e implementa `fit()` y `predict()`. En PyTorch, `nn.Module` es la clase base de todas las redes.

---

## Clases abstractas

```python
from abc import ABC, abstractmethod

class Transformador(ABC):
    """Interfaz para transformaciones de datos."""

    @abstractmethod
    def fit(self, X):
        """Aprende parámetros de X."""
        ...

    @abstractmethod
    def transform(self, X):
        """Aplica transformación."""
        ...

    def fit_transform(self, X):
        """Implementación por defecto."""
        return self.fit(X).transform(X)


class Normalizador(Transformador):

    def fit(self, X):
        self.media = sum(X) / len(X)
        self.std = (sum((x - self.media)**2 for x in X) / len(X)) ** 0.5
        return self

    def transform(self, X):
        return [(x - self.media) / self.std for x in X]
```

---

## `@dataclass` — clases de datos sin boilerplate

> [!NOTE]
> `@dataclass` genera automáticamente `__init__`, `__repr__`, `__eq__` y más. Ideal para clases que principalmente almacenan datos.

```python
from dataclasses import dataclass, field
from typing import ClassVar

@dataclass
class Experimento:
    nombre: str
    modelo: str
    learning_rate: float = 0.01
    epochs: int = 100
    metricas: dict = field(default_factory=dict)  # ← mutable default

    # Atributo de clase (no instancia)
    version: ClassVar[str] = "v1"

    def __post_init__(self):
        """Se llama después de __init__ generado."""
        if self.learning_rate <= 0:
            raise ValueError("learning_rate debe ser positivo")

exp = Experimento(nombre="test1", modelo="ResNet")
repr(exp)
# Experimento(nombre='test1', modelo='ResNet', learning_rate=0.01, ...)
```

```python
# frozen=True → inmutable (como namedtuple pero con tipos)
@dataclass(frozen=True)
class Hiperparametros:
    lr: float = 1e-3
    batch_size: int = 32
    dropout: float = 0.2

hp = Hiperparametros()
hp.lr = 0.1   # FrozenInstanceError
```

> [!TIP]
> Usa `@dataclass` para configuraciones de modelos, resultados de experimentos, y cualquier clase "contenedor". Es más limpio que un dict y más explícito que una namedtuple.

---

## Composición vs Herencia

> [!NOTE]
> **Prefiere composición sobre herencia** cuando la relación no es claramente "es un tipo de". Composición = tener un objeto como atributo.

```python
# ❌ Herencia forzada — un Pipeline no "es" un Escalador
class PipelineMalo(Escalador):
    pass

# ✅ Composición — un Pipeline "tiene" pasos
class Pipeline:
    def __init__(self, pasos: list):
        self.pasos = pasos   # lista de transformadores

    def fit_transform(self, X):
        for paso in self.pasos:
            X = paso.fit_transform(X)
        return X
```

---

## Ver también

- [[02_funciones_lambdas]] — decoradores y `@property`
- [[04_comprehensions_generators]] — `__iter__` y el protocolo iterador
- Fase 4: [[../04_machine_learning/README]] — scikit-learn usa OOP extensivamente
- Fase 5: [[../05_deep_learning_ia/README]] — PyTorch `nn.Module` hereda este patrón
