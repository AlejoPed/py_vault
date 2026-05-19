---
aliases: [redes neuronales, nn.Module, MLP, optimizadores, loss functions, DataLoader]
tags: [pytorch, redes-neuronales, nn-module, deep-learning]
fase: 5
tema: Redes Neuronales con nn.Module
libs: [torch, torch.nn, torch.optim]
---

# 02 — Redes Neuronales con `nn.Module`

← [[01_pytorch_tensores]] | [[README|🧠 Fase 5]] | Siguiente: [[03_cnn_vision]] →

---

## `nn.Module` — la clase base de todo

> [!NOTE]
> Todo modelo en PyTorch hereda de `nn.Module`. Esta clase gestiona automáticamente los parámetros, los modos train/eval, el movimiento a GPU y la serialización. Es el equivalente de `BaseEstimator` en sklearn, pero infinitamente más flexible.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
```

---

## Definir un MLP

```python
# Forma 1: Sequential (para arquitecturas lineales simples)
mlp_simple = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)

# Forma 2: clase propia (recomendada — más flexible y legible)
class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_sizes: list[int], out_features: int,
                 dropout: float = 0.3):
        super().__init__()

        # Construir capas programáticamente
        capas = []
        prev = in_features
        for h in hidden_sizes:
            capas += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        capas.append(nn.Linear(prev, out_features))

        self.red = nn.Sequential(*capas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.red(x)


modelo = MLP(in_features=20, hidden_sizes=[128, 64], out_features=1)
print(modelo)

# Contar parámetros
total_params = sum(p.numel() for p in modelo.parameters())
train_params = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
print(f"Total parámetros: {total_params:,}")
```

---

## Capas esenciales

```python
# ── Lineales ────────────────────────────────────────────────────
nn.Linear(in_features=128, out_features=64, bias=True)

# ── Activaciones ────────────────────────────────────────────────
nn.ReLU()
nn.LeakyReLU(negative_slope=0.01)
nn.GELU()          # usado en Transformers
nn.Sigmoid()       # salida binaria
nn.Tanh()
nn.Softmax(dim=-1) # clasificación multiclase (en la capa de salida)

# ── Normalización ────────────────────────────────────────────────
nn.BatchNorm1d(num_features=64)    # para datos tabulares / secuencias 1D
nn.BatchNorm2d(num_features=64)    # para imágenes (C, H, W)
nn.LayerNorm(normalized_shape=64)  # para Transformers
nn.GroupNorm(num_groups=8, num_channels=64)

# ── Regularización ───────────────────────────────────────────────
nn.Dropout(p=0.3)      # desactiva neuronas aleatoriamente en train
nn.Dropout2d(p=0.3)    # para features maps de CNNs

# ── Embedding ────────────────────────────────────────────────────
nn.Embedding(num_embeddings=vocab_size, embedding_dim=128)
```

---

## Funciones de pérdida

```python
# ── Clasificación binaria ────────────────────────────────────────
nn.BCELoss()           # espera probabilidades (después de Sigmoid)
nn.BCEWithLogitsLoss() # ← recomendada: logits directos, más estable

# ── Clasificación multiclase ─────────────────────────────────────
nn.CrossEntropyLoss()  # ← estándar: logits directos (NO usar Softmax antes)
# target: índices de clase (int64), NO one-hot

# ── Regresión ────────────────────────────────────────────────────
nn.MSELoss()           # Mean Squared Error
nn.L1Loss()            # Mean Absolute Error
nn.HuberLoss(delta=1.) # mezcla L1/L2, robusta a outliers

# Pesos de clase para clases desbalanceadas
pesos = torch.tensor([1.0, 3.0])   # clase 1 pesa 3×
criterion = nn.CrossEntropyLoss(weight=pesos)
```

> [!TIP]
> Usa `BCEWithLogitsLoss` y `CrossEntropyLoss` (con logits directos) en lugar de `BCELoss` + Sigmoid o `NLLLoss` + LogSoftmax. Las versiones "WithLogits" son numéricamente más estables (usan el log-sum-exp trick).

---

## Optimizadores

```python
# Principales optimizadores
optim.SGD(modelo.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
optim.Adam(modelo.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=0.01)  # ← recomendado para Transformers
optim.RMSprop(modelo.parameters(), lr=1e-3)

# Learning rate schedulers
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=5, verbose=True
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=1000)
```

---

## DataLoader — iterar sobre datos eficientemente

```python
from torch.utils.data import DataLoader, TensorDataset, Dataset

# TensorDataset — para tensores en memoria
X_t = torch.randn(1000, 20)
y_t = torch.randint(0, 2, (1000,))

dataset = TensorDataset(X_t, y_t)

# Split train/val
n_val = int(0.2 * len(dataset))
train_ds, val_ds = random_split(dataset, [len(dataset)-n_val, n_val],
                                 generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,
                           num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=256, shuffle=False)

# Dataset personalizado
class MiDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.transform:
            x = self.transform(x)
        return x, self.y[idx]
```

---

## El loop de entrenamiento completo

```python
def entrenar_epoca(modelo, loader, criterion, optimizer, device):
    modelo.train()   # activa BatchNorm y Dropout
    total_loss, total_correct, total = 0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()           # 1. limpiar gradientes
        logits = modelo(X_batch)        # 2. forward pass
        loss = criterion(logits, y_batch)  # 3. calcular loss
        loss.backward()                 # 4. backward pass
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)  # opcional
        optimizer.step()                # 5. actualizar pesos

        total_loss    += loss.item() * len(X_batch)
        total_correct += (logits.argmax(dim=1) == y_batch).sum().item()
        total         += len(X_batch)

    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluar(modelo, loader, criterion, device):
    modelo.eval()    # desactiva BatchNorm y Dropout
    total_loss, total_correct, total = 0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = modelo(X_batch)
        loss   = criterion(logits, y_batch)
        total_loss    += loss.item() * len(X_batch)
        total_correct += (logits.argmax(dim=1) == y_batch).sum().item()
        total         += len(X_batch)

    return total_loss / total, total_correct / total
```

```python
def entrenar(modelo, train_loader, val_loader, n_epochs=50,
             lr=1e-3, device="cpu", patience=10):

    modelo = modelo.to(device)
    optimizer = optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience//2)

    historial = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    mejor_val_loss = float("inf")
    epochs_sin_mejora = 0

    for epoch in range(n_epochs):
        tr_loss, tr_acc = entrenar_epoca(modelo, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc = evaluar(modelo, val_loader, criterion, device)
        scheduler.step(vl_loss)

        for k, v in zip(historial, [tr_loss, vl_loss, tr_acc, vl_acc]):
            historial[k].append(v)

        if epoch % 10 == 0:
            lr_actual = optimizer.param_groups[0]["lr"]
            print(f"Época {epoch:3d} | train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
                  f"val loss={vl_loss:.4f} acc={vl_acc:.4f} | lr={lr_actual:.2e}")

        # Early stopping
        if vl_loss < mejor_val_loss - 1e-4:
            mejor_val_loss = vl_loss
            epochs_sin_mejora = 0
            torch.save(modelo.state_dict(), "mejor_modelo.pth")  # checkpoint
        else:
            epochs_sin_mejora += 1
            if epochs_sin_mejora >= patience:
                print(f"Early stopping en época {epoch}")
                break

    # Cargar el mejor checkpoint
    modelo.load_state_dict(torch.load("mejor_modelo.pth"))
    return historial
```

---

## Guardar y cargar modelos

```python
# Guardar solo los pesos (recomendado)
torch.save(modelo.state_dict(), "modelo_pesos.pth")

# Cargar
modelo_nuevo = MLP(20, [128, 64], 10)
modelo_nuevo.load_state_dict(torch.load("modelo_pesos.pth"))
modelo_nuevo.eval()

# Guardar checkpoint completo (modelo + optimizer + época)
torch.save({
    "epoch": 50,
    "model_state_dict": modelo.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "val_loss": mejor_val_loss,
}, "checkpoint.pth")

# Cargar checkpoint
checkpoint = torch.load("checkpoint.pth")
modelo.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
epoch_inicio = checkpoint["epoch"]
```

---

## Inicialización de pesos

```python
def inicializar_pesos(modulo):
    if isinstance(modulo, nn.Linear):
        nn.init.kaiming_normal_(modulo.weight, mode="fan_out", nonlinearity="relu")
        if modulo.bias is not None:
            nn.init.zeros_(modulo.bias)
    elif isinstance(modulo, nn.BatchNorm1d):
        nn.init.ones_(modulo.weight)
        nn.init.zeros_(modulo.bias)

modelo.apply(inicializar_pesos)
```

> [!TIP]
> `kaiming_normal_` (He initialization) es la correcta para ReLU. `xavier_uniform_` / `xavier_normal_` para tanh/sigmoid. Las capas lineales y convolucionales de PyTorch usan kaiming_uniform por defecto.

---

## Visualizar el entrenamiento

```python
import matplotlib.pyplot as plt

def plot_historial(historial):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(historial["train_loss"], label="Train")
    axes[0].plot(historial["val_loss"],   label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Época")
    axes[0].legend()

    axes[1].plot(historial["train_acc"], label="Train")
    axes[1].plot(historial["val_acc"],   label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Época")
    axes[1].legend()

    # Diagnóstico visual: gap entre train y val
    # Gap grande → overfitting → más dropout/wd o menos parámetros
    # Ambos altos y juntos → underfitting → red más grande o más épocas
    plt.tight_layout()
    plt.show()
```

---

## Ver también

- [[01_pytorch_tensores]] — tensores y autograd que usa nn.Module
- [[03_cnn_vision]] — nn.Conv2d, arquitecturas de imagen
- [[04_nlp_transformers]] — nn.MultiheadAttention, arquitecturas de texto
- [[../04_machine_learning/02_supervisado|Sklearn modelos]] — los modelos de sklearn como referencia de API
