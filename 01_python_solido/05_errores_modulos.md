---
aliases: [excepciones, try except, context managers, módulos, pathlib, logging]
tags: [python/fundamentos, errores, modulos, pathlib, logging]
fase: 1
tema: manejo de errores, módulos y herramientas del stdlib
libs: [pathlib, logging, os, sys, contextlib]
---

# 05 — Manejo de Errores, Módulos y Stdlib

← [[04_comprehensions_generators]] | [[README|📘 Fase 1]]

---

## Excepciones — jerarquía

```
BaseException
├── SystemExit
├── KeyboardInterrupt
└── Exception
    ├── ValueError       — valor incorrecto (ej. int("abc"))
    ├── TypeError        — tipo incorrecto (ej. 1 + "a")
    ├── KeyError         — clave no existe en dict
    ├── IndexError       — índice fuera de rango
    ├── AttributeError   — atributo no existe
    ├── FileNotFoundError
    ├── ZeroDivisionError
    └── RuntimeError     — error genérico en tiempo de ejecución
```

---

## `try / except / else / finally`

```python
def cargar_datos(ruta: str) -> list:
    try:
        with open(ruta) as f:
            datos = f.readlines()
    except FileNotFoundError:
        print(f"Archivo no encontrado: {ruta}")
        return []
    except PermissionError as e:
        print(f"Sin permisos: {e}")
        raise   # re-lanzar la excepción
    else:
        # Se ejecuta solo si NO hubo excepción
        print(f"Cargados {len(datos)} registros")
        return datos
    finally:
        # Se ejecuta SIEMPRE — ideal para limpieza
        print("Intento de carga finalizado")
```

> [!WARNING]
> Nunca hagas `except Exception: pass` — silencias errores reales y hace el debugging imposible. Si quieres ignorar algo, al menos loguéalo.

---

## Excepciones propias

```python
class ErrorDatos(Exception):
    """Excepción base para errores de datos."""
    pass

class ErrorFormatoCSV(ErrorDatos):
    def __init__(self, ruta: str, linea: int, mensaje: str):
        self.ruta = ruta
        self.linea = linea
        super().__init__(f"[{ruta}:{linea}] {mensaje}")

class ErrorValorFaltante(ErrorDatos):
    def __init__(self, columna: str):
        super().__init__(f"Valor faltante en columna: {columna}")


# Uso
try:
    raise ErrorValorFaltante("edad")
except ErrorDatos as e:
    print(f"Error de datos: {e}")
```

> [!TIP]
> Define una jerarquía de excepciones para tu proyecto desde el principio. Facilita el manejo selectivo y el debugging. Úsalas en lugar de `raise ValueError("...")` genérico.

---

## Context Managers (`with`)

> [!NOTE]
> El protocolo `with` garantiza que los recursos se liberen correctamente, incluso si hay excepciones. Implementado con `__enter__` y `__exit__`.

```python
# Uso estándar — archivos
with open("datos.csv") as f:
    contenido = f.read()
# f se cierra automáticamente aquí

# Context manager propio con clase
class Temporizador:
    import time

    def __enter__(self):
        self.inicio = time.time()
        return self

    def __exit__(self, tipo_exc, valor_exc, traceback):
        self.duracion = time.time() - self.inicio
        print(f"Duración: {self.duracion:.4f}s")
        return False  # False = no suprimir excepciones

with Temporizador() as t:
    suma = sum(range(1_000_000))
# Duración: 0.0421s
```

```python
# Context manager con @contextmanager (más simple)
from contextlib import contextmanager

@contextmanager
def temporizador():
    import time
    inicio = time.time()
    try:
        yield   # aquí se ejecuta el bloque with
    finally:
        print(f"Duración: {time.time() - inicio:.4f}s")

with temporizador():
    suma = sum(range(1_000_000))
```

> [!TIP]
> En machine learning: `torch.no_grad()`, `torch.cuda.device()`, `tf.device()` son context managers. Entender el protocolo ayuda a usarlos correctamente.

---

## `pathlib` — rutas como objetos

> [!NOTE]
> Reemplaza `os.path` con una API orientada a objetos. Úsalo para todo manejo de rutas de archivos.

```python
from pathlib import Path

# Construir rutas — multiplataforma (/ en todos los OS)
base = Path("/home/user/proyectos")
datos = base / "datos" / "iris.csv"

# Propiedades
datos.name        # "iris.csv"
datos.stem        # "iris"
datos.suffix      # ".csv"
datos.parent      # Path("/home/user/proyectos/datos")

# Existencia y tipo
datos.exists()
datos.is_file()
datos.is_dir()

# Crear directorios
Path("resultados/plots").mkdir(parents=True, exist_ok=True)

# Listar archivos
for csv in Path("datos").glob("*.csv"):
    print(csv)

for notebook in Path(".").rglob("*.ipynb"):
    print(notebook)

# Leer/escribir texto
contenido = datos.read_text(encoding="utf-8")
Path("output.txt").write_text("resultado", encoding="utf-8")
```

> [!TIP]
> Siempre usa `Path` en lugar de strings concatenados para rutas. Es más seguro en cross-platform y más legible: `Path("datos") / "subdir" / "archivo.csv"` vs `"datos" + os.sep + "subdir" + ...`

---

## `logging` — mensajes en producción

> [!NOTE]
> `print()` es para desarrollo. `logging` es para código que correrá en producción, scripts largos, o cualquier cosa que necesite traza histórica.

```python
import logging

# Configuración básica
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger(__name__)

# Niveles (de menor a mayor severidad)
logger.debug("Detalle de debugging")       # solo con DEBUG
logger.info("Proceso iniciado")            # info normal
logger.warning("Dato faltante en col X")  # advertencia
logger.error("No se pudo cargar archivo") # error recuperable
logger.critical("Falla crítica del sistema") # error fatal
```

```python
# Logger por módulo — patrón recomendado
# en cada archivo .py:
logger = logging.getLogger(__name__)

def entrenar(X, y):
    logger.info(f"Entrenando con {len(X)} muestras")
    # ...
    logger.debug(f"Coeficientes: {coef}")
```

---

## Estructura de módulos y paquetes

```
mi_proyecto/
├── __init__.py          ← convierte carpeta en paquete
├── datos/
│   ├── __init__.py
│   ├── cargador.py
│   └── preprocesamiento.py
├── modelos/
│   ├── __init__.py
│   └── regresion.py
└── utils.py
```

```python
# Importaciones relativas dentro del paquete
# en modelos/regresion.py:
from ..datos.preprocesamiento import normalizar   # sube un nivel
from ..utils import cronometrar

# Importaciones absolutas (preferidas)
from mi_proyecto.datos.preprocesamiento import normalizar
```

> [!TIP]
> En `__init__.py` puedes exponer la API pública del paquete:
> ```python
> # datos/__init__.py
> from .cargador import cargar_csv, cargar_json
> from .preprocesamiento import normalizar, codificar
> # Así el usuario hace: from mi_proyecto.datos import cargar_csv
> ```

---

## `__name__ == "__main__"` — scripts ejecutables

```python
# mi_script.py

def main():
    print("Ejecutando análisis...")

if __name__ == "__main__":
    # Solo se ejecuta si corres: python mi_script.py
    # NO se ejecuta si haces: import mi_script
    main()
```

---

## Variables de entorno y configuración

```python
import os
from pathlib import Path

# Leer variable de entorno con default
DB_URL = os.getenv("DATABASE_URL", "sqlite:///local.db")
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

# Patrón común con .env (requiere python-dotenv)
# pip install python-dotenv
from dotenv import load_dotenv
load_dotenv()   # carga .env en el directorio actual
API_KEY = os.getenv("API_KEY")
```

---

## Ver también

- [[03_oop]] — `__enter__` / `__exit__` en el contexto de clases
- [[02_funciones_lambdas]] — decoradores como `@contextmanager`
- Fase 2: [[../02_datos_visualizacion/README]] — pathlib se usa para cargar datasets
