---
aliases: [CNN, convoluciones, visión por computadora, transfer learning, ResNet, torchvision]
tags: [pytorch, cnn, vision, torchvision, transfer-learning, deep-learning]
fase: 5
tema: CNNs y Visión por Computadora
libs: [torch, torchvision, torch.nn]
---

# 03 — CNNs & Visión por Computadora

← [[02_redes_neuronales]] | [[README|🧠 Fase 5]] | Siguiente: [[04_nlp_transformers]] →

---

## La intuición de las convoluciones

> [!NOTE]
> Una capa convolucional aplica un filtro (kernel) deslizante sobre la imagen. Cada filtro aprende a detectar un patrón local (borde, textura, forma). Las capas profundas combinan patrones simples en representaciones complejas: bordes → texturas → partes → objetos.

```python
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torchvision import models
```

---

## `nn.Conv2d` — la capa fundamental

```python
# nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
conv = nn.Conv2d(
    in_channels=3,     # RGB = 3 canales
    out_channels=64,   # 64 filtros = 64 feature maps de salida
    kernel_size=3,     # kernel 3×3
    stride=1,          # desplazamiento del kernel
    padding=1,         # "same" padding: preserva tamaño espacial con k=3, s=1
    bias=False         # False cuando se usa BatchNorm
)

# Para imagen (1, 3, 224, 224) → batch=1, C=3, H=224, W=224
x = torch.randn(1, 3, 224, 224)
y = conv(x)
print(y.shape)   # (1, 64, 224, 224)  — tamaño preservado por padding=1

# Fórmula de salida espacial:
# H_out = (H_in + 2*padding - kernel_size) / stride + 1
```

```python
# Bloque convolucional estándar: Conv → BN → ReLU
class ConvBNReLU(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)
```

---

## Pooling — reducir dimensionalidad espacial

```python
# MaxPool2d — downsampling (más común en CNNs clásicas)
nn.MaxPool2d(kernel_size=2, stride=2)   # divide HxW por 2

# AvgPool2d
nn.AvgPool2d(kernel_size=2, stride=2)

# AdaptiveAvgPool2d — output de tamaño fijo sin importar el input
nn.AdaptiveAvgPool2d(output_size=(1, 1))  # Global Average Pooling → (B, C, 1, 1)
# Luego: x.flatten(1) → (B, C)
```

---

## CNN completa — LeNet moderna

```python
class CNN(nn.Module):
    """
    CNN para clasificación de imágenes en escala de grises 28×28.
    Arquitectura: Conv→Pool → Conv→Pool → FC → FC
    """
    def __init__(self, n_clases=10):
        super().__init__()

        self.features = nn.Sequential(
            # Bloque 1: (1, 28, 28) → (32, 14, 14)
            ConvBNReLU(1, 32, k=3, p=1),
            nn.MaxPool2d(2, 2),

            # Bloque 2: (32, 14, 14) → (64, 7, 7)
            ConvBNReLU(32, 64, k=3, p=1),
            nn.MaxPool2d(2, 2),

            # Bloque 3: (64, 7, 7) → (128, 7, 7)
            ConvBNReLU(64, 128, k=3, p=1),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),   # (128, 4, 4)
            nn.Flatten(),                   # (128*4*4 = 2048)
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, n_clases)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
```

---

## Residual connections — ResNet

> [!NOTE]
> El problema de las redes muy profundas: el gradiente se desvanece. La solución de ResNet (He et al., 2015): **conexiones residuales** — `output = F(x) + x`. La red aprende la diferencia respecto a la identidad, lo que facilita el flujo del gradiente.

```python
class ResidualBlock(nn.Module):
    """
    Bloque residual básico de ResNet.
    output = F(x) + x   (skip connection)
    """
    def __init__(self, channels, stride=1):
        super().__init__()
        self.conv1 = ConvBNReLU(channels, channels, k=3, s=stride, p=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU(inplace=True)

        # Projection shortcut si el tamaño cambia
        self.shortcut = nn.Identity()
        if stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels)
            )

    def forward(self, x):
        residuo = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return self.relu(x + residuo)   # suma antes de la activación final
```

---

## Transfer Learning — el patrón más importante en visión

> [!NOTE]
> Entrenar desde cero requiere millones de imágenes y días de cómputo. **Transfer learning** reutiliza una red preentrenada en ImageNet (1.2M imágenes) y adapta las últimas capas a tu tarea específica. Con solo unos cientos de imágenes puedes obtener excelentes resultados.

```python
# Cargar modelo preentrenado
modelo_base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

# Estrategia 1: Feature extraction — congelar todo excepto la cabeza
for param in modelo_base.parameters():
    param.requires_grad = False

# Reemplazar la cabeza de clasificación
n_clases = 5
in_features = modelo_base.fc.in_features   # 2048 en ResNet50
modelo_base.fc = nn.Sequential(
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, n_clases)
)
# Solo los parámetros de la nueva cabeza tienen requires_grad=True
params_entrenables = sum(p.numel() for p in modelo_base.parameters() if p.requires_grad)
print(f"Parámetros entrenables: {params_entrenables:,}")
```

```python
# Estrategia 2: Fine-tuning — descongelar las últimas capas
for param in modelo_base.parameters():
    param.requires_grad = False

# Descongelar el último bloque residual (layer4) y la cabeza
for param in modelo_base.layer4.parameters():
    param.requires_grad = True
for param in modelo_base.fc.parameters():
    param.requires_grad = True

# Learning rates distintos: más bajo para capas preentrenadas
optimizer = optim.AdamW([
    {"params": modelo_base.layer4.parameters(), "lr": 1e-4},
    {"params": modelo_base.fc.parameters(),     "lr": 1e-3},
], weight_decay=1e-4)
```

```python
# Modelos disponibles en torchvision
models.resnet18(weights="DEFAULT")       # rápido, preciso
models.resnet50(weights="DEFAULT")       # estándar
models.efficientnet_b0(weights="DEFAULT") # eficiente en params
models.vit_b_16(weights="DEFAULT")       # Vision Transformer
models.mobilenet_v3_small(weights="DEFAULT")  # para edge devices
```

---

## Transformaciones de datos (Data Augmentation)

```python
# Pipeline de transforms para entrenamiento
train_transform = T.Compose([
    T.RandomResizedCrop(224, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(p=0.5),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    T.RandomRotation(degrees=15),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],   # media de ImageNet
                std=[0.229, 0.224, 0.225]),
])

# Para validación/test: solo resize y normalize (sin augmentation)
val_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])
```

> [!TIP]
> Siempre usa la **normalización de ImageNet** cuando apliques transfer learning con modelos preentrenados en ImageNet. Las capas aprendieron con esa distribución, y alimentarlas con datos sin normalizar degrada severamente el rendimiento.

---

## Cargar un dataset de imágenes propio

```python
from torchvision.datasets import ImageFolder

# Estructura esperada:
# dataset/
#   train/clase_A/img1.jpg, img2.jpg, ...
#   train/clase_B/img1.jpg, ...
#   val/clase_A/...
#   val/clase_B/...

train_dataset = ImageFolder(root="dataset/train", transform=train_transform)
val_dataset   = ImageFolder(root="dataset/val",   transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,
                           num_workers=4, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=64, shuffle=False,
                           num_workers=4)

print(f"Clases: {train_dataset.classes}")
print(f"Ejemplos train: {len(train_dataset)}")
```

---

## Visualizar feature maps y activaciones

```python
activaciones = {}

def hook_activacion(nombre):
    def hook(module, input, output):
        activaciones[nombre] = output.detach()
    return hook

# Registrar hooks
modelo.features[0].register_forward_hook(hook_activacion("conv1"))
modelo.features[3].register_forward_hook(hook_activacion("conv2"))

# Forward pass
with torch.no_grad():
    _ = modelo(imagen.unsqueeze(0))

# Visualizar los primeros 16 feature maps de conv1
fig, axes = plt.subplots(4, 4, figsize=(10, 10))
for i, ax in enumerate(axes.flat):
    ax.imshow(activaciones["conv1"][0, i].cpu(), cmap="viridis")
    ax.axis("off")
plt.suptitle("Feature maps — primera capa convolucional")
plt.tight_layout()
plt.show()
```

---

## Grad-CAM — visualizar qué mira el modelo

```python
# pip install grad-cam
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# Seleccionar la última capa convolucional
target_layers = [modelo_base.layer4[-1]]

cam = GradCAM(model=modelo_base, target_layers=target_layers)
grayscale_cam = cam(input_tensor=imagen.unsqueeze(0))

# Superponer sobre la imagen original
visualization = show_cam_on_image(
    imagen_original_np,   # imagen en [0,1] formato HxWxC
    grayscale_cam[0],
    use_rgb=True
)
plt.imshow(visualization)
plt.title("Grad-CAM — zonas de atención del modelo")
plt.axis("off")
plt.show()
```

---

## Ver también

- [[02_redes_neuronales]] — `nn.Module` y el loop de entrenamiento
- [[04_nlp_transformers]] — Vision Transformers (ViT) como alternativa a CNNs
- [[05_huggingface]] — modelos de visión preentrenados con HuggingFace
