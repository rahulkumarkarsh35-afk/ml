import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import umap


def tsne_plot(features, labels):

    os.makedirs("outputs/embeddings", exist_ok=True)

    features = np.array(features)
    labels = np.array(labels)

    tsne = TSNE(n_components=2, perplexity=30, random_state=42)

    emb = tsne.fit_transform(features)

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        emb[:, 0],
        emb[:, 1],
        c=labels,
        cmap="tab10"
    )

    plt.colorbar(scatter)

    plt.title("t-SNE Embedding")

    plt.savefig("outputs/embeddings/tsne.png")

    plt.close()


def umap_plot(features, labels):

    os.makedirs("outputs/embeddings", exist_ok=True)

    features = np.array(features)
    labels = np.array(labels)

    reducer = umap.UMAP(random_state=42)

    emb = reducer.fit_transform(features)

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        emb[:, 0],
        emb[:, 1],
        c=labels,
        cmap="tab10"
    )

    plt.colorbar(scatter)

    plt.title("UMAP Embedding")

    plt.savefig("outputs/embeddings/umap.png")

    plt.close()