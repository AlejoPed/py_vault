---
aliases: [transformers, atención, NLP, BERT, GPT, positional encoding, self-attention]
tags: [pytorch, transformers, nlp, attention, deep-learning]
fase: 5
tema: NLP y Transformers
libs: [torch, torch.nn, math]
---

# 04 — NLP & Transformers

← [[03_cnn_vision]] | [[README|🧠 Fase 5]] | Siguiente: [[05_huggingface]] →

---

## La idea central: Atención

> [!NOTE]
> Las RNNs procesan secuencias paso a paso — el token anterior limita lo que puede "recorarse" del token de hace 500 pasos. La **atención** rompe esa restricción: cada token puede mirar directamente a cualquier otro token de la secuencia, con un peso aprendido que indica cuánta atención prestarle.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
```

---

## Self-Attention desde cero

```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q: (batch, heads, seq_len, d_k)
    K: (batch, heads, seq_len, d_k)
    V: (batch, heads, seq_len, d_v)
    """
    d_k = Q.size(-1)

    # Scores = Q @ Kᵀ / sqrt(d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    # scores: (batch, heads, seq_len, seq_len)

    # Máscara causal (GPT): evita atender tokens futuros
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # Softmax → pesos de atención
    attn_weights = F.softmax(scores, dim=-1)

    # Salida ponderada
    return torch.matmul(attn_weights, V), attn_weights
    # salida: (batch, heads, seq_len, d_v)
```

> [!NOTE]
> La división por `sqrt(d_k)` estabiliza los gradientes. Sin ella, para d_k grande los scores tienen varianza alta → softmax devuelve valores muy cercanos a 0 o 1 → gradientes casi nulos.

---

## Multi-Head Attention

```python
class MultiHeadAttention(nn.Module):
    """
    Divide d_model en h cabezas de tamaño d_k = d_model // h.
    Cada cabeza aprende a atender relaciones distintas.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model  = d_model
        self.n_heads  = n_heads
        self.d_k      = d_model // n_heads

        # Proyecciones lineales Q, K, V y salida
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        # x: (batch, seq_len, d_model)
        B, T, _ = x.shape
        x = x.view(B, T, self.n_heads, self.d_k)
        return x.transpose(1, 2)   # → (B, heads, T, d_k)

    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)

        Q = self.split_heads(self.W_q(Q))   # (B, h, T, d_k)
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        out, attn = scaled_dot_product_attention(Q, K, V, mask)
        # out: (B, h, T, d_k) → (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)

        return self.W_o(out)   # proyección final
```

---

## Positional Encoding

> [!NOTE]
> La atención es invariante al orden — tratar una secuencia mezclada daría el mismo resultado. El **positional encoding** inyecta información de posición sumando un vector sinusoidal fijo al embedding de cada token.

```python
class PositionalEncoding(nn.Module):
    """
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Construir tabla de encodings
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()         # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))           # (d_model/2,)

        pe[:, 0::2] = torch.sin(pos * div)   # dimensiones pares
        pe[:, 1::2] = torch.cos(pos * div)   # dimensiones impares

        pe = pe.unsqueeze(0)   # (1, max_len, d_model)
        self.register_buffer("pe", pe)   # no es parámetro entrenable

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
```

---

## Feed-Forward y bloque Transformer completo

```python
class FeedForward(nn.Module):
    """
    Dos capas lineales con activación GELU.
    dim_feedforward típicamente = 4 × d_model.
    """
    def __init__(self, d_model: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerEncoderLayer(nn.Module):
    """
    Un bloque del Encoder de Transformer (estilo BERT).
    Pre-LN: LayerNorm antes de la subcapa (más estable que el original Post-LN).
    """
    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff   = FeedForward(d_model, dim_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention + residual
        x = x + self.dropout(self.attn(self.norm1(x), self.norm1(x), self.norm1(x), mask))
        # Feed-forward + residual
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x
```

---

## Transformer Encoder completo

```python
class TransformerEncoder(nn.Module):
    """
    Pila de N capas de encoder.
    Usable para clasificación de secuencias (similar a BERT).
    """
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 8,
                 n_layers: int = 4, dim_ff: int = 1024,
                 max_len: int = 512, dropout: float = 0.1, n_clases: int = 2):
        super().__init__()

        self.embedding  = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc    = PositionalEncoding(d_model, max_len, dropout)
        self.layers     = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm       = nn.LayerNorm(d_model)

        # Cabeza de clasificación: usa el token [CLS] (posición 0)
        self.classifier = nn.Linear(d_model, n_clases)

    def forward(self, x, mask=None):
        # x: (batch, seq_len) — índices de tokens
        x = self.pos_enc(self.embedding(x))   # (B, T, d_model)
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        cls_repr = x[:, 0]                    # token [CLS] → (B, d_model)
        return self.classifier(cls_repr)      # (B, n_clases)


# Verificar arquitectura
modelo_enc = TransformerEncoder(vocab_size=30522, d_model=256, n_heads=8, n_layers=4, n_clases=2)
dummy = torch.randint(1, 30522, (4, 128))    # batch=4, seq_len=128
print(modelo_enc(dummy).shape)               # (4, 2)
total_params = sum(p.numel() for p in modelo_enc.parameters())
print(f"Parámetros: {total_params:,}")
```

---

## Causal (Decoder-only) Transformer — estilo GPT

```python
class CausalTransformerLayer(nn.Module):
    """
    Bloque decoder-only con máscara causal.
    Cada posición solo puede atender posiciones anteriores.
    """
    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn  = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff    = FeedForward(d_model, dim_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        T = x.size(1)
        # Máscara triangular inferior: posición i puede ver 0..i
        mask = torch.tril(torch.ones(T, T, device=x.device))  # (T, T)
        x = x + self.dropout(self.attn(self.norm1(x), self.norm1(x), self.norm1(x), mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class MiniGPT(nn.Module):
    """
    GPT minimalista: embedding + pos_enc + N capas causales + head de LM.
    """
    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 3, dim_ff: int = 512, max_len: int = 256):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, d_model)
        self.pos_enc    = PositionalEncoding(d_model, max_len)
        self.layers     = nn.ModuleList([
            CausalTransformerLayer(d_model, n_heads, dim_ff)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: el embedding y la cabeza comparten pesos
        self.lm_head.weight = self.embedding.weight

    def forward(self, idx):
        # idx: (batch, seq_len) → logits: (batch, seq_len, vocab_size)
        x = self.pos_enc(self.embedding(idx))
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generar(self, idx, max_tokens: int = 50, temperature: float = 1.0, top_k: int = 50):
        """
        Genera tokens autoregressivamente.
        idx: (1, seq_len) — contexto inicial
        """
        for _ in range(max_tokens):
            logits = self(idx)[:, -1, :] / temperature   # últimos logits
            if top_k > 0:
                valores, _ = torch.topk(logits, top_k)
                logits[logits < valores[:, -1:]] = float("-inf")
            probs    = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx      = torch.cat([idx, next_tok], dim=1)
        return idx
```

---

## BERT vs GPT — comparación de arquitecturas

| Aspecto | BERT (Encoder) | GPT (Decoder-only) |
|---|---|---|
| **Atención** | Bidireccional — ve toda la secuencia | Causal — solo ve el pasado |
| **Preentrenamiento** | Masked Language Model (MLM) + NSP | Causal Language Model (CLM) |
| **Uso principal** | Clasificación, NER, QA, embeddings | Generación de texto, chat |
| **Token especial** | `[CLS]` para representación global | No necesita token especial |
| **Fine-tuning** | Añadir cabeza de clasificación | Prompt engineering o SFT |
| **Modelos** | BERT, RoBERTa, DistilBERT | GPT-2, GPT-4, LLaMA, Mistral |

```python
# Arquitecturas preentrenadas en PyTorch/HuggingFace
# BERT-base: 12 capas, 12 heads, d_model=768, dim_ff=3072, 110M params
# GPT-2 small: 12 capas, 12 heads, d_model=768, dim_ff=3072, 117M params
# La diferencia está en la máscara: bidireccional vs causal
```

---

## Tokenización — convertir texto a índices

```python
# Tokenización manual básica (solo para entender el concepto)
class SimpleTokenizer:
    def __init__(self, vocab: dict):
        self.vocab = vocab                          # palabra → índice
        self.inv_vocab = {v: k for k, v in vocab.items()}
        self.PAD, self.UNK = 0, 1

    def encode(self, texto: str, max_len: int = 128):
        tokens = texto.lower().split()
        ids = [self.vocab.get(t, self.UNK) for t in tokens][:max_len]
        # Padding
        ids += [self.PAD] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids):
        return " ".join(self.inv_vocab.get(i, "<unk>") for i in ids if i != self.PAD)

# En la práctica: usar HuggingFace tokenizers (ver [[05_huggingface]])
# from transformers import AutoTokenizer
# tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
# tokens = tokenizer("Hola mundo", return_tensors="pt", padding=True, truncation=True)
```

---

## Entrenamiento de Language Model (causal)

```python
def entrenar_lm(modelo, datos_texto: str, n_epochs: int = 10,
                seq_len: int = 64, batch_size: int = 32, lr: float = 3e-4):
    """
    Entrena MiniGPT sobre un corpus de texto tokenizado.
    datos_texto: string largo de texto
    """
    # Tokenización simple: nivel caracter (para demo)
    chars = sorted(set(datos_texto))
    vocab = {c: i+2 for i, c in enumerate(chars)}  # 0=PAD, 1=UNK
    encode = lambda s: torch.tensor([vocab.get(c, 1) for c in s], dtype=torch.long)
    data = encode(datos_texto)

    vocab_size = len(vocab) + 2
    modelo = MiniGPT(vocab_size, d_model=128, n_layers=3)
    optimizer = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=0.1)
    criterion = nn.CrossEntropyLoss()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    modelo.to(device); data = data.to(device)

    for epoch in range(n_epochs):
        # Muestrear posiciones aleatorias
        ix = torch.randint(len(data) - seq_len, (batch_size,))
        X = torch.stack([data[i:i+seq_len]   for i in ix])    # (B, T)
        Y = torch.stack([data[i+1:i+seq_len+1] for i in ix])  # (B, T) — shifted by 1

        logits = modelo(X)          # (B, T, V)
        loss = criterion(
            logits.reshape(-1, vocab_size),   # (B*T, V)
            Y.reshape(-1)                     # (B*T,)
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizer.step()

        if epoch % 2 == 0:
            print(f"Época {epoch}: loss={loss.item():.4f}  perplexity={loss.exp().item():.1f}")
```

> [!TIP]
> **Perplexity** = `exp(cross_entropy_loss)` — la métrica estándar para LMs. Un valor de 1 es perfecto; GPT-2 obtiene ~30 en WikiText-103; modelos grandes actuales llegan a ~10.

---

## nn.TransformerEncoder — el módulo nativo de PyTorch

```python
# PyTorch tiene implementación optimizada de Transformer
# (usa Flash Attention en versiones recientes)

encoder_layer = nn.TransformerEncoderLayer(
    d_model=256,
    nhead=8,
    dim_feedforward=1024,
    dropout=0.1,
    activation="gelu",
    batch_first=True,     # ← importante: (batch, seq, features)
    norm_first=True,      # Pre-LN (más estable)
)

encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

# Uso
x = torch.randn(32, 128, 256)      # (batch, seq_len, d_model)
src_key_padding_mask = torch.zeros(32, 128, dtype=torch.bool)  # True = ignorar
out = encoder(x, src_key_padding_mask=src_key_padding_mask)
print(out.shape)   # (32, 128, 256)
```

---

## Vision Transformer (ViT) — CNNs vs Transformers para imágenes

```python
class PatchEmbedding(nn.Module):
    """
    Divide una imagen en parches y proyecta cada parche a d_model.
    Imagen (B, C, H, W) → secuencia de parches (B, N, d_model).
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, d_model=768):
        super().__init__()
        n_patches = (img_size // patch_size) ** 2   # 196 para 224×224 y p=16
        self.proj = nn.Conv2d(
            in_channels, d_model,
            kernel_size=patch_size, stride=patch_size
        )
        # Token [CLS] aprendible + positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, d_model))

    def forward(self, x):
        B = x.size(0)
        x = self.proj(x)                    # (B, d_model, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)   # (B, N, d_model)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)   # (B, N+1, d_model) — prepend CLS
        x  += self.pos_embed
        return x

# ViT completo = PatchEmbedding + N × TransformerEncoderLayer + head
# torchvision.models.vit_b_16(weights="DEFAULT") — ViT preentrenado
```

---

## Ver también

- [[02_redes_neuronales]] — `nn.Module` y el loop de entrenamiento base
- [[03_cnn_vision]] — CNNs como alternativa convolucional a ViT
- [[05_huggingface]] — modelos preentrenados BERT/GPT listos para usar
