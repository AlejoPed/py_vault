---
aliases: [Fase 5, Deep Learning, IA, PyTorch]
tags: [fase, pytorch, deep-learning, transformers, huggingface]
fase: 5
---

# 🧠 Fase 5 — Deep Learning & IA

← [[../INDEX|🏠 Home]] | Anterior: [[../04_machine_learning/README|🤖 Fase 4]]

> PyTorch como framework principal. De tensores y autograd a Transformers y modelos preentrenados con HuggingFace. El enfoque es entender qué pasa dentro, no solo usar APIs.

---

## Módulos planificados

| # | Tema | Archivo | Libs principales |
|---|------|---------|-----------------|
| 01 | PyTorch — Tensores y Autograd | [[01_pytorch_tensores]] | `torch` |
| 02 | Redes Neuronales con `nn.Module` | [[02_redes_neuronales]] | `torch.nn`, `torch.optim` |
| 03 | CNNs & Visión por Computadora | [[03_cnn_vision]] | `torchvision` |
| 04 | NLP & Transformers desde cero | [[04_nlp_transformers]] | `torch`, `einops` |
| 05 | HuggingFace & Modelos Preentrenados | [[05_huggingface]] | `transformers`, `datasets` |

---

## Stack de instalación

```bash
# CPU
pip install torch torchvision torchaudio

# GPU (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

pip install transformers datasets accelerate einops
```

---

## Mapa conceptual

```mermaid
graph TD
    T[Tensores & Autograd] --> NN[nn.Module]
    NN --> CNN[CNNs]
    NN --> RNN[RNNs / LSTMs]
    NN --> TR[Transformers]
    CNN --> TV[torchvision]
    TR --> HF[HuggingFace]
    HF --> FT[Fine-tuning]
    HF --> INF[Inferencia]
```

---

## Conceptos clave a dominar

- **Tensores**: creación, ops, broadcasting (igual que NumPy pero en GPU)
- **Autograd**: grafo computacional, `.backward()`, gradientes
- **`nn.Module`**: forward pass, capas, parámetros, `state_dict`
- **Entrenamiento**: loop manual, `DataLoader`, `optimizer.step()`, `scheduler`
- **CNNs**: convoluciones, pooling, transfer learning con ResNet/EfficientNet
- **Transformers**: attention, encoder/decoder, BERT, GPT
- **HuggingFace**: `pipeline`, tokenizers, fine-tuning, `Trainer`

---

## ¿Por qué PyTorch sobre TensorFlow?

- Más pythónico y didáctico — el grafo computacional es dinámico
- Domina en investigación (papers, implementaciones de referencia)
- HuggingFace usa PyTorch como backend principal
- Más fácil de debuggear con breakpoints normales de Python

---

## Checklist de fase

- [ ] [[01_pytorch_tensores|01 Tensores y Autograd]]
- [ ] [[02_redes_neuronales|02 Redes Neuronales]]
- [ ] [[03_cnn_vision|03 CNNs & Visión]]
- [ ] [[04_nlp_transformers|04 NLP & Transformers]]
- [ ] [[05_huggingface|05 HuggingFace]]
- [ ] Proyecto integrador completo
