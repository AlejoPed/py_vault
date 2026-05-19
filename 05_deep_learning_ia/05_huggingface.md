---
aliases: [huggingface, transformers, pipeline, tokenizer, fine-tuning, Trainer, datasets]
tags: [huggingface, transformers, nlp, fine-tuning, deep-learning]
fase: 5
tema: HuggingFace — Modelos Preentrenados
libs: [transformers, datasets, torch, evaluate]
---

# 05 — HuggingFace: Modelos Preentrenados

← [[04_nlp_transformers]] | [[README|🧠 Fase 5]] →

---

## El ecosistema HuggingFace

> [!NOTE]
> HuggingFace es la plataforma estándar para modelos de IA preentrenados. Sus librerías principales son: `transformers` (modelos NLP/visión/audio), `datasets` (gestión de datos), `evaluate` (métricas), `accelerate` (entrenamiento multi-GPU) y `peft` (fine-tuning eficiente con LoRA).

```bash
pip install transformers datasets evaluate accelerate
```

```python
from transformers import (
    AutoTokenizer, AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    pipeline, Trainer, TrainingArguments
)
from datasets import load_dataset, Dataset
import evaluate
import torch
```

---

## `pipeline` — inferencia en una línea

```python
# La API más rápida: pipeline elige modelo por defecto para cada tarea
from transformers import pipeline

# Clasificación de sentimientos
clasificador = pipeline("sentiment-analysis",
                         model="distilbert-base-uncased-finetuned-sst-2-english",
                         device=0 if torch.cuda.is_available() else -1)

resultado = clasificador("This movie was absolutely fantastic!")
print(resultado)   # [{'label': 'POSITIVE', 'score': 0.9998}]

# Clasificación zero-shot (sin fine-tuning)
zero_shot = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli")
cands = ["política", "deportes", "tecnología", "economía"]
zero_shot("El gobierno aprobó el presupuesto anual", candidate_labels=cands)

# Generación de texto
generador = pipeline("text-generation", model="gpt2", max_new_tokens=50)
generador("The future of artificial intelligence is")

# Question Answering
qa = pipeline("question-answering", model="deepset/roberta-base-squad2")
qa(question="¿Cuándo nació Einstein?",
   context="Albert Einstein nació el 14 de marzo de 1879 en Ulm, Alemania.")

# Traducción
traductor = pipeline("translation_es_to_en",
                      model="Helsinki-NLP/opus-mt-es-en")
traductor("El aprendizaje automático transforma la industria.")

# Resumen
resumen = pipeline("summarization", model="facebook/bart-large-cnn",
                   max_length=100, min_length=30)
```

---

## Tokenizers — el detalle que importa

```python
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Tokenización básica
out = tokenizer("Hello, how are you?")
print(out.keys())     # input_ids, attention_mask, token_type_ids
print(out["input_ids"])  # [101, 7592, 1010, 2129, 2024, 2017, 1029, 102]
# 101 = [CLS], 102 = [SEP]

# Convertir ids a tokens legibles
tokens = tokenizer.convert_ids_to_tokens(out["input_ids"])
print(tokens)  # ['[CLS]', 'hello', ',', 'how', 'are', 'you', '?', '[SEP]']

# Batch con padding — siempre usar return_tensors="pt" para PyTorch
textos = ["Me encanta Python", "Deep learning es el futuro"]
batch = tokenizer(
    textos,
    padding=True,           # padding al texto más largo del batch
    truncation=True,        # truncar si excede max_length
    max_length=128,
    return_tensors="pt",    # tensores PyTorch
)
print(batch["input_ids"].shape)         # (2, max_longitud_con_padding)
print(batch["attention_mask"])          # 1 = token real, 0 = padding
```

> [!TIP]
> El `attention_mask` le dice al modelo qué posiciones son padding real — nunca pases batches sin él. La tokenización con `padding=True, truncation=True, return_tensors="pt"` es el patrón correcto para producción.

---

## Extraer embeddings con AutoModel

```python
model = AutoModel.from_pretrained("bert-base-uncased")
model.eval()

textos = ["Sentence embedding example", "Another example sentence"]
inputs = tokenizer(textos, padding=True, truncation=True,
                   max_length=128, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

# outputs.last_hidden_state: (batch, seq_len, 768)
# Estrategias para obtener un embedding por oración:

# 1. Token [CLS] (posición 0) — apropiado para classification tasks
cls_embeddings = outputs.last_hidden_state[:, 0, :]   # (batch, 768)

# 2. Mean pooling — suele ser mejor para similitud semántica
mask = inputs["attention_mask"].unsqueeze(-1).float()
mean_embeddings = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)

print(cls_embeddings.shape)    # (2, 768)
print(mean_embeddings.shape)   # (2, 768)

# Similitud coseno entre oraciones
sim = torch.cosine_similarity(mean_embeddings[0:1], mean_embeddings[1:2])
print(f"Similitud: {sim.item():.4f}")
```

---

## Datasets de HuggingFace

```python
from datasets import load_dataset, Dataset, DatasetDict

# Cargar dataset público
dataset = load_dataset("imdb")
# DatasetDict con splits: train (25k), test (25k), unsupervised

print(dataset["train"][0])
# {'text': 'I rented I AM CURIOUS...', 'label': 0}

# Dataset desde pandas
import pandas as pd
df = pd.read_csv("mis_datos.csv")
ds = Dataset.from_pandas(df)

# Split manual
ds_split = ds.train_test_split(test_size=0.2, seed=42)
# → DatasetDict con 'train' y 'test'

# Preprocesar con map (aplica función a cada ejemplo, en paralelo)
def tokenizar(ejemplo):
    return tokenizer(
        ejemplo["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

dataset_tokenizado = dataset.map(tokenizar, batched=True, num_proc=4)
dataset_tokenizado = dataset_tokenizado.remove_columns(["text"])
dataset_tokenizado = dataset_tokenizado.rename_column("label", "labels")
dataset_tokenizado.set_format("torch")   # devuelve tensores PyTorch

print(dataset_tokenizado["train"].features)
```

---

## Fine-tuning con `Trainer`

```python
# Fine-tuning de DistilBERT en clasificación de sentimientos (IMDB)

# 1. Modelo con cabeza de clasificación
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1},
)

# 2. Métrica de evaluación
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return metric.compute(predictions=preds, references=labels)

# 3. Configuración del entrenamiento
training_args = TrainingArguments(
    output_dir="./resultados_imdb",
    num_train_epochs=3,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,          # 10% de pasos con LR creciente
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    fp16=torch.cuda.is_available(),   # mixed precision si hay GPU
    report_to="none",          # desactivar W&B/TensorBoard
    logging_steps=100,
)

# 4. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset_tokenizado["train"],
    eval_dataset=dataset_tokenizado["test"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# 5. Entrenar
trainer.train()

# 6. Evaluar
resultados = trainer.evaluate()
print(f"Accuracy test: {resultados['eval_accuracy']:.4f}")

# 7. Guardar
trainer.save_model("./modelo_imdb_final")
tokenizer.save_pretrained("./modelo_imdb_final")
```

---

## Fine-tuning eficiente con LoRA (PEFT)

> [!NOTE]
> **LoRA** (Low-Rank Adaptation) congela el modelo base y añade matrices de bajo rango entrenables a las capas de atención. Reduce el número de parámetros entrenables en 100×, haciendo posible el fine-tuning de modelos grandes en hardware modesto.

```bash
pip install peft
```

```python
from peft import LoraConfig, get_peft_model, TaskType

# Modelo base (congelado)
base_model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2
)

# Configuración LoRA
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,               # rango de las matrices (4–16 es típico)
    lora_alpha=32,     # factor de escala (suele ser 2×r o 4×r)
    lora_dropout=0.1,
    target_modules=["query", "value"],   # módulos a adaptar
    bias="none",
)

# Aplicar LoRA
modelo_lora = get_peft_model(base_model, lora_config)
modelo_lora.print_trainable_parameters()
# trainable params: 296,450 || all params: 66,952,194 || trainable%: 0.44%

# Entrenar con Trainer normalmente
# (el 99.56% del modelo está congelado → RAM y cómputo mínimos)
```

---

## Generación de texto con modelos causales

```python
# Cargar GPT-2 para generación
gen_model = AutoModelForCausalLM.from_pretrained("gpt2")
gen_tokenizer = AutoTokenizer.from_pretrained("gpt2")
gen_tokenizer.pad_token = gen_tokenizer.eos_token

def generar_texto(prompt: str, max_new_tokens: int = 100,
                  temperature: float = 0.8, top_p: float = 0.9):
    inputs = gen_tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output_ids = gen_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,             # sampling (False = greedy)
            temperature=temperature,    # diversidad (>1 más random)
            top_p=top_p,                # nucleus sampling
            top_k=50,                   # top-k sampling
            repetition_penalty=1.2,    # penalizar repeticiones
            pad_token_id=gen_tokenizer.eos_token_id,
        )

    # Decodificar solo los tokens nuevos
    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    return gen_tokenizer.decode(new_tokens, skip_special_tokens=True)

print(generar_texto("The key to artificial intelligence is"))
```

---

## Modelos de visión con HuggingFace

```python
from transformers import AutoFeatureExtractor, AutoModelForImageClassification
from PIL import Image

# ViT preentrenado en ImageNet
feature_extractor = AutoFeatureExtractor.from_pretrained("google/vit-base-patch16-224")
vit_model = AutoModelForImageClassification.from_pretrained("google/vit-base-patch16-224")

imagen = Image.open("mi_imagen.jpg")
inputs = feature_extractor(images=imagen, return_tensors="pt")

with torch.no_grad():
    logits = vit_model(**inputs).logits

clase_pred = logits.argmax(-1).item()
print(f"Clase predicha: {vit_model.config.id2label[clase_pred]}")

# Pipelines de visión
pipe_img = pipeline("image-classification", model="google/vit-base-patch16-224")
pipe_img(imagen)   # devuelve lista de {label, score}
```

---

## Cargar y usar modelos en español

```python
# Ejemplos de modelos de calidad para español
modelos_es = {
    # NLP / Texto
    "embeddings":   "hiiamsid/sentence_similarity_spanish_es",
    "sentiment":    "pysentimiento/robertuito-sentiment-analysis",
    "ner":          "dccuchile/bert-base-spanish-wwm-cased",
    "generacion":   "datificate/gpt2-small-spanish",
    # Multimodal
    "vision-text":  "Salesforce/blip-image-captioning-base",
}

# Ejemplo: sentimientos en español
sent_es = pipeline("text-classification",
                    model="pysentimiento/robertuito-sentiment-analysis")
sent_es("El modelo funciona increíblemente bien para textos en español.")
```

---

## Guardar y compartir modelos

```python
# Guardar localmente
modelo_lora.save_pretrained("./mi_modelo")
tokenizer.save_pretrained("./mi_modelo")

# Cargar más tarde
from peft import PeftModel

base = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
modelo_cargado = PeftModel.from_pretrained(base, "./mi_modelo")

# Subir a HuggingFace Hub (requiere token)
# trainer.push_to_hub("usuario/nombre-del-modelo")
```

---

## Ver también

- [[04_nlp_transformers]] — arquitectura Transformer desde cero para entender qué hay dentro
- [[03_cnn_vision]] — transfer learning con torchvision como alternativa para visión
- [[02_redes_neuronales]] — `Trainer` usa `nn.Module` internamente
