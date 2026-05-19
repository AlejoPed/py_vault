---
aliases: [clustering, PCA, reducción dimensional, KMeans, DBSCAN, t-SNE, UMAP]
tags: [sklearn, no-supervisado, clustering, pca, reduccion-dimensional, machine-learning]
fase: 4
tema: Clustering y Reducción Dimensional
libs: [sklearn, numpy, pandas, matplotlib]
---

# 03 — Clustering & Reducción Dimensional

← [[02_supervisado]] | [[README|🤖 Fase 4]] | Siguiente: [[04_evaluacion]] →

---

## Reducción Dimensional — PCA

> [!NOTE]
> PCA (Principal Component Analysis) proyecta los datos en un subespacio de menor dimensión que captura la mayor varianza. Matemáticamente es la SVD de la matriz de datos centrada — los componentes principales son los vectores singulares dominantes.

```python
from sklearn.decomposition import PCA, TruncatedSVD, NMF
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

# ── PCA básico ──────────────────────────────────────────────────
# Siempre escalar antes de PCA
X_std = StandardScaler().fit_transform(X)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_std)

# Varianza explicada
print(f"Varianza explicada por componente: {pca.explained_variance_ratio_}")
print(f"Varianza acumulada: {pca.explained_variance_ratio_.cumsum()}")

# ¿Cuántos componentes para 95% de varianza?
pca_full = PCA().fit(X_std)
n_95 = np.argmax(pca_full.explained_variance_ratio_.cumsum() >= 0.95) + 1
print(f"Componentes para 95% varianza: {n_95}")

# Elbow plot
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(np.cumsum(pca_full.explained_variance_ratio_), marker="o", ms=4)
axes[0].axhline(0.95, color="red", linestyle="--", label="95%")
axes[0].set_xlabel("Número de componentes")
axes[0].set_ylabel("Varianza acumulada explicada")
axes[0].legend()

# Loadings — contribución de cada feature original a cada PC
loadings = pd.DataFrame(pca.components_.T,
                         columns=["PC1","PC2"],
                         index=[f"x{i}" for i in range(X.shape[1])])
loadings.abs().sort_values("PC1", ascending=False).plot.bar(ax=axes[1])
axes[1].set_title("Loadings de PC1 y PC2")
plt.tight_layout()
plt.show()
```

```python
# PCA en pipeline — la forma correcta (evita leakage)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

pipe_pca = Pipeline([
    ("scaler", StandardScaler()),
    ("pca",    PCA(n_components=0.95)),    # 0.95 = retener 95% varianza
    ("clf",    LogisticRegression(max_iter=1000))
])

scores = cross_val_score(pipe_pca, X, y, cv=5, scoring="accuracy")
print(f"Accuracy con PCA: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

## Visualización 2D — t-SNE y UMAP

> [!NOTE]
> PCA es lineal. **t-SNE** y **UMAP** capturan estructuras no lineales y son la herramienta estándar para visualizar datos de alta dimensión (e.g., embeddings de texto, imágenes, scRNA-seq).

```python
from sklearn.manifold import TSNE

# t-SNE — estocástico, solo para visualización (no para downstream tasks)
tsne = TSNE(
    n_components=2,
    perplexity=30,        # ~tamaño de vecindario local (5–50)
    learning_rate="auto",
    n_iter=1000,
    metric="euclidean",
    random_state=42
)
X_tsne = tsne.fit_transform(X_std)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
scatter_pca  = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="tab10", s=10, alpha=0.7)
scatter_tsne = axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap="tab10", s=10, alpha=0.7)
axes[0].set_title("PCA")
axes[1].set_title("t-SNE")
plt.colorbar(scatter_tsne, ax=axes[1])
plt.tight_layout()
plt.show()
```

```python
# UMAP — más rápido que t-SNE, preserva estructura global
# pip install umap-learn
import umap

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,       # ~tamaño del vecindario (como perplexity en t-SNE)
    min_dist=0.1,         # qué tan juntos pueden estar puntos en el embedding
    metric="euclidean",
    random_state=42
)
X_umap = reducer.fit_transform(X_std)
```

> [!TIP]
> Usa **UMAP** sobre t-SNE cuando: el dataset es grande (>10k puntos), necesitas reproducibilidad con `transform()` para nuevos datos, o necesitas más velocidad. t-SNE es mejor para exploración inicial con datasets pequeños.

---

## Clustering — K-Means

```python
from sklearn.cluster import KMeans, MiniBatchKMeans

# K-Means
km = KMeans(
    n_clusters=4,
    init="k-means++",    # inicialización inteligente (evita mínimos locales)
    n_init=10,           # intentos con distintas semillas
    max_iter=300,
    random_state=42
)
km.fit(X_std)

labels = km.labels_         # asignación de cada punto
centroides = km.cluster_centers_  # centros de cada cluster
inercia = km.inertia_       # suma de distancias al centroide (minimizada)

# MiniBatchKMeans — más rápido para datasets grandes (>100k)
mbkm = MiniBatchKMeans(n_clusters=4, batch_size=1024, random_state=42)
```

```python
# ── Elegir k con el método del codo ────────────────────────────
inercias = []
silhouettes = []
k_range = range(2, 12)

from sklearn.metrics import silhouette_score

for k in k_range:
    km_k = KMeans(n_clusters=k, n_init=5, random_state=42).fit(X_std)
    inercias.append(km_k.inertia_)
    silhouettes.append(silhouette_score(X_std, km_k.labels_, sample_size=2000))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(k_range, inercias, marker="o")
axes[0].set_title("Método del codo — Inercia vs k")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Inercia")

axes[1].plot(k_range, silhouettes, marker="o", color="green")
axes[1].set_title("Silhouette score vs k")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette")
plt.tight_layout()
plt.show()
```

---

## DBSCAN — clustering basado en densidad

> [!NOTE]
> DBSCAN no requiere especificar k de antemano y detecta clusters de forma arbitraria. Los puntos de baja densidad se etiquetan como **ruido (-1)**. Ideal para datos con clusters irregulares o con muchos outliers.

```python
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(
    eps=0.5,          # radio del vecindario
    min_samples=5,    # mínimo de puntos para ser core point
    metric="euclidean",
    n_jobs=-1
)
labels_db = dbscan.fit_predict(X_std)

n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
n_ruido = (labels_db == -1).sum()
print(f"Clusters: {n_clusters}, Ruido: {n_ruido} ({n_ruido/len(X_std)*100:.1f}%)")
```

```python
# ── Elegir eps con k-distance plot ────────────────────────────
from sklearn.neighbors import NearestNeighbors

nn = NearestNeighbors(n_neighbors=5).fit(X_std)
distancias, _ = nn.kneighbors(X_std)
distancias_k = np.sort(distancias[:, -1])   # distancia al k-ésimo vecino

plt.figure(figsize=(8, 4))
plt.plot(distancias_k)
plt.ylabel("Distancia al 5º vecino")
plt.xlabel("Puntos ordenados")
plt.title("k-distance plot — buscar el 'codo' para eps")
plt.show()
# eps ≈ valor en el codo
```

---

## Otros algoritmos de clustering

```python
from sklearn.cluster import (
    AgglomerativeClustering,   # jerárquico aglomerativo
    SpectralClustering,        # basado en grafos
    GaussianMixture            # modelos de mezcla gaussiana
)
from sklearn.mixture import GaussianMixture

# Agglomerativo — no necesita k si se usa un dendrograma
agg = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward",   # "complete", "average", "single"
    compute_distances=True
)
agg.fit(X_std)

# GMM — probabilístico, permite asignación soft
gmm = GaussianMixture(
    n_components=4,
    covariance_type="full",   # "tied", "diag", "spherical"
    n_init=3,
    random_state=42
)
gmm.fit(X_std)
probs = gmm.predict_proba(X_std)   # probabilidad de pertenecer a cada cluster
labels_gmm = gmm.predict(X_std)

# BIC/AIC para elegir n_components
bic = [GaussianMixture(n_components=k, random_state=42).fit(X_std).bic(X_std)
       for k in range(2, 10)]
```

---

## Métricas de evaluación de clustering

```python
from sklearn.metrics import (
    silhouette_score,         # entre -1 y 1, mayor es mejor (no necesita y)
    davies_bouldin_score,     # menor es mejor (no necesita y)
    calinski_harabasz_score,  # mayor es mejor (no necesita y)
    adjusted_rand_score,      # necesita etiquetas reales (solo para benchmark)
    normalized_mutual_info_score
)

labels_pred = km.labels_

# Métricas internas (no requieren ground truth)
sil = silhouette_score(X_std, labels_pred, sample_size=2000)
db  = davies_bouldin_score(X_std, labels_pred)
ch  = calinski_harabasz_score(X_std, labels_pred)
print(f"Silhouette: {sil:.4f} | Davies-Bouldin: {db:.4f} | Calinski-Harabasz: {ch:.1f}")

# Métricas externas (requieren etiquetas verdaderas)
ari = adjusted_rand_score(y, labels_pred)
nmi = normalized_mutual_info_score(y, labels_pred)
print(f"ARI: {ari:.4f} | NMI: {nmi:.4f}")
```

---

## Otras descomposiciones

```python
from sklearn.decomposition import (
    TruncatedSVD,  # PCA eficiente para matrices sparse (ej. TF-IDF)
    NMF,           # Non-negative Matrix Factorization (topics, recomendación)
    FastICA,       # Independent Component Analysis (señales mixtas)
    FactorAnalysis
)

# NMF — para datos no negativos (texto, imágenes), componentes interpretables
nmf = NMF(n_components=10, random_state=42, max_iter=500)
W = nmf.fit_transform(X_nonneg)   # (n_muestras, n_components)
H = nmf.components_               # (n_components, n_features)
# X ≈ W @ H

# TruncatedSVD — para matrices sparse (no centra los datos)
svd = TruncatedSVD(n_components=50, random_state=42)
X_svd = svd.fit_transform(X_sparse)
```

---

## Ver también

- [[../03_computo_cientifico/01_scipy_stats_linalg|SciPy linalg SVD]] — la matemática detrás de PCA
- [[04_evaluacion]] — evaluar modelos y clusters
- [[../05_deep_learning_ia/04_nlp_transformers|Transformers NLP]] — embeddings como features para clustering
