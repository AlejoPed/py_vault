---
aliases: [pytorch, tensores, autograd, gradientes, GPU]
tags: [pytorch, tensores, autograd, deep-learning]
fase: 5
tema: PyTorch — Tensores y Autograd
libs: [torch, numpy]
---

# 01 — PyTorch: Tensores y Autograd

← [[../INDEX|🏠 Home]] | [[README|🧠 Fase 5]] | Siguiente: [[02_redes_neuronales]] →

---

## PyTorch vs NumPy

> [!NOTE]
> Los tensores de PyTorch son casi idénticos a los arrays de NumPy, con dos superpoderes: pueden vivir en **GPU** y soportan **diferenciación automática** (autograd). Esto los hace la unidad de cómputo de todo el deep learning moderno.

```python
import torch
import numpy as np

# Misma sintaxis que NumPy, distintas capacidades
a_np = np.array([[1., 2.], [3., 4.]])
a_t  = torch.tensor([[1., 2.], [3., 4.]])

# Puente NumPy ↔ PyTorch (comparten memoria en CPU)
t_desde_np = torch.from_numpy(a_np)   # sin copia
np_desde_t = a_t.numpy()              # sin copia

# Verificar dispositivo
print(torch.cuda.is_available())      # ¿GPU disponible?
print(a_t.device)                     # cpu o cuda:0
```

---

## Crear tensores

```python
# Desde datos
torch.tensor([1, 2, 3])                        # infiere dtype
torch.tensor([1., 2., 3.])                     # float32
torch.tensor([1, 2, 3], dtype=torch.float64)   # explícito

# Constructores
torch.zeros(3, 4)                  # (3,4) de ceros
torch.ones(2, 3)                   # (2,3) de unos
torch.eye(4)                       # identidad
torch.full((3, 3), fill_value=7.)  # constante
torch.arange(0, 10, 2)            # [0, 2, 4, 6, 8]
torch.linspace(0., 1., 5)         # [0., .25, .5, .75, 1.]

# Aleatorios (siempre fijar semilla)
torch.manual_seed(42)
torch.rand(3, 4)            # uniforme [0, 1)
torch.randn(3, 4)           # normal estándar N(0,1)
torch.randint(0, 10, (3,))  # enteros [0, 10)

# Como otro tensor (misma forma/dtype/device)
torch.zeros_like(a_t)
torch.ones_like(a_t)
torch.rand_like(a_t)
```

---

## Atributos y operaciones básicas

```python
t = torch.randn(3, 4)

t.shape        # torch.Size([3, 4])
t.dtype        # torch.float32
t.device       # device(type='cpu')
t.numel()      # 12 — total de elementos
t.ndim         # 2

# Dtype más comunes
# torch.float32  (default, alias: torch.float)
# torch.float16  (half precision, GPU efficient)
# torch.bfloat16 (brain float, mejor rango que float16)
# torch.int64    (alias: torch.long) ← para índices y etiquetas
# torch.bool

# Cambiar dtype
t.float()    # → float32
t.half()     # → float16
t.long()     # → int64
t.to(torch.float64)
```

---

## Indexing, slicing y reshape

```python
t = torch.arange(24.).reshape(2, 3, 4)

# Indexing (igual que NumPy)
t[0]           # primera "capa" → (3,4)
t[0, 1]        # → (4,)
t[0, 1, 2]     # escalar
t[:, :, -1]    # última columna de todas las capas

# Boolean indexing
mask = t > 10
t[mask]        # tensor 1D con valores > 10

# Reshape y view
t.reshape(6, 4)       # nueva forma, copia si es necesario
t.view(6, 4)          # nueva forma, debe ser contiguo en memoria
t.flatten()           # → 1D
t.squeeze()           # elimina dims de tamaño 1
t.unsqueeze(0)        # agrega dim en posición 0 → (1,2,3,4)

# Transponer
t2d = torch.randn(3, 4)
t2d.T             # transpuesta
t2d.transpose(0, 1)  # equivalente
t.permute(2, 0, 1)   # permuta dims arbitrariamente → (4,2,3)
```

---

## Operaciones vectorizadas

```python
a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])

# Elementales (igual que NumPy)
a + b; a - b; a * b; a / b; a ** 2
torch.sqrt(a); torch.exp(a); torch.log(a)
torch.sin(a); torch.abs(a)

# Reducción
a.sum(); a.mean(); a.std(); a.min(); a.max()
a.sum(dim=0)    # reducir a lo largo de dim 0
a.argmax()      # índice del máximo

# Álgebra lineal
A = torch.randn(3, 4)
B = torch.randn(4, 5)
A @ B                           # producto matricial (3,5)
torch.matmul(A, B)              # equivalente
torch.linalg.norm(A)            # norma
torch.linalg.svd(A)             # SVD
torch.linalg.eig(torch.randn(3,3))  # eigendescomposición

# Broadcasting — mismas reglas que NumPy
col = torch.randn(3, 1)
fila = torch.randn(1, 4)
col + fila   # → (3, 4)
```

---

## Mover a GPU / MPS

```python
# Seleccionar device disponible
device = (
    "cuda"   if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()   # Apple Silicon
    else "cpu"
)
print(f"Usando: {device}")

# Mover tensores al device
t = torch.randn(1000, 1000)
t_gpu = t.to(device)
t_gpu = t.cuda()        # equivalente si hay GPU

# Operaciones en GPU
resultado = t_gpu @ t_gpu.T   # cálculo en GPU

# Traer de vuelta a CPU (necesario para NumPy/matplotlib)
resultado_cpu = resultado.cpu()
resultado_np  = resultado.cpu().numpy()

# Crear directamente en el device
t = torch.randn(100, 100, device=device)
```

---

## Autograd — diferenciación automática

> [!NOTE]
> Autograd construye dinámicamente un **grafo computacional** conforme se ejecutan operaciones sobre tensores con `requires_grad=True`. Al llamar `.backward()`, propaga gradientes hacia atrás por ese grafo usando la regla de la cadena.

```python
# requires_grad=True → PyTorch trackea operaciones sobre este tensor
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

# Expresión: z = x³ + 2xy
z = x**3 + 2*x*y

# Backpropagation: calcula dz/dx y dz/dy
z.backward()

print(x.grad)   # dz/dx = 3x² + 2y = 3(4) + 6 = 18
print(y.grad)   # dz/dy = 2x = 4
```

```python
# Con tensores multidimensionales
x = torch.randn(3, 4, requires_grad=True)
w = torch.randn(4, 2, requires_grad=True)
b = torch.zeros(2, requires_grad=True)

# Forward pass
y = x @ w + b          # (3, 2)
loss = y.sum()

# Backward
loss.backward()

print(x.grad.shape)    # (3, 4)
print(w.grad.shape)    # (4, 2)
print(b.grad.shape)    # (2,)
```

```python
# Acumulación de gradientes: SIEMPRE hacer zero_grad antes de backward
# (los gradientes se ACUMULAN por defecto en PyTorch)
x = torch.tensor(1.0, requires_grad=True)

for _ in range(3):
    loss = x ** 2
    loss.backward()
    print(x.grad)   # 2.0, 4.0, 6.0 — ¡se acumula!

# Correcto:
for _ in range(3):
    loss = x ** 2
    loss.backward()
    print(x.grad)   # 2.0
    x.grad.zero_()  # limpiar antes del siguiente paso
```

> [!WARNING]
> Olvidar `optimizer.zero_grad()` (o `x.grad.zero_()` manualmente) es uno de los bugs más comunes en PyTorch. Los gradientes se acumulan entre llamadas a `.backward()`.

---

## Contextos sin gradiente

```python
# torch.no_grad() — inferencia o evaluación (más rápido, menos memoria)
with torch.no_grad():
    prediccion = modelo(X_test)   # sin construir grafo

# @torch.no_grad() como decorador
@torch.no_grad()
def evaluar(modelo, X):
    return modelo(X)

# torch.inference_mode() — más restrictivo, aún más eficiente
with torch.inference_mode():
    prediccion = modelo(X_test)

# detach() — extraer tensor sin gradiente (ej. para visualizar)
loss_valor = loss.detach().item()   # .item() convierte a Python float
```

---

## Gradient descent manual — implementación desde cero

```python
# Regresión lineal con PyTorch puro (sin nn.Module)
torch.manual_seed(42)

# Datos sintéticos
n, d = 200, 5
X = torch.randn(n, d)
w_real = torch.tensor([1., -2., 0.5, 3., -1.])
y = X @ w_real + 0.5 * torch.randn(n)

# Parámetros con requires_grad
w = torch.zeros(d, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

lr = 0.01
losses = []

for epoch in range(500):
    # Forward
    y_pred = X @ w + b
    loss   = ((y - y_pred) ** 2).mean()   # MSE

    # Backward
    loss.backward()

    # Update (sin grafo — usamos no_grad)
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    # Zero gradients
    w.grad.zero_()
    b.grad.zero_()

    losses.append(loss.item())

print(f"w estimado: {w.detach().numpy().round(3)}")
print(f"w real:     {w_real.numpy()}")
print(f"Loss final: {losses[-1]:.6f}")
```

---

## Gradient clipping — estabilizar entrenamiento

```python
import torch.nn as nn

# Clip por norma (evita gradientes explosivos en RNNs/Transformers)
torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)

# Clip por valor
torch.nn.utils.clip_grad_value_(modelo.parameters(), clip_value=0.5)
```

---

## Ver también

- [[../02_datos_visualizacion/01_numpy|NumPy]] — los tensores son muy similares en API
- [[02_redes_neuronales]] — `nn.Module` construye sobre estos conceptos
- [[../03_computo_cientifico/03_sympy|SymPy autograd vs PyTorch autograd]] — simbólico vs automático
