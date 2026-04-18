from sklearn.manifold import TSNE
import umap
import matplotlib.pyplot as plt

def tsne_plot(features,labels):

    tsne = TSNE(n_components=2)

    emb = tsne.fit_transform(features)

    plt.scatter(emb[:,0],emb[:,1],c=labels)

    plt.savefig("outputs/embeddings/tsne.png")


def umap_plot(features,labels):

    reducer = umap.UMAP()

    emb = reducer.fit_transform(features)

    plt.scatter(emb[:,0],emb[:,1],c=labels)

    plt.savefig("outputs/embeddings/umap.png")