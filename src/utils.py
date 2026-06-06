# utils.py
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

def show_reconstructions(X, X_hat, n=8, cmap='gray', title='Reconstructions', save_path=None):
    plt.figure(figsize=(n*2,4))
    for i in range(n):
        plt.subplot(2, n, i+1)
        plt.imshow(X[i].squeeze(), cmap=cmap)
        plt.axis('off')
        if i==0: plt.title('Original')
        plt.subplot(2, n, n+i+1)
        plt.imshow(X_hat[i].squeeze(), cmap=cmap)
        plt.axis('off')
        if i==0: plt.title('Reconstructed')
    plt.suptitle(title)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_tsne(latent, labels, save_path=None, perplexity=30):
    # use PCA first for speed
    pca = PCA(n_components=min(50, latent.shape[1]))
    z = pca.fit_transform(latent)
    ts = TSNE(n_components=2, perplexity=perplexity, init='random', learning_rate='auto')
    z2 = ts.fit_transform(z)
    plt.figure(figsize=(6,6))
    scatter = plt.scatter(z2[:,0], z2[:,1], c=labels, cmap='tab10', s=8)
    plt.legend(*scatter.legend_elements(), title="classes")
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
