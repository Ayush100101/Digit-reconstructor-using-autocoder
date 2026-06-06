# eval_latent.py
import argparse
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from ae_models import build_mnist_autoencoder, build_tabular_autoencoder
from utils import plot_tsne, ensure_dir
import tensorflow as tf
import os

def eval_mnist(encoder_path, out_dir, n_clusters=10):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x = np.concatenate([x_train, x_test]).astype('float32')/255.0
    y = np.concatenate([y_train, y_test])
    x = x[..., None]

    encoder = tf.keras.models.load_model(encoder_path)
    latent = encoder.predict(x, batch_size=256)
    ensure_dir(out_dir)

    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(latent)
    labels = kmeans.labels_
    ari = adjusted_rand_score(y, labels)
    nmi = normalized_mutual_info_score(y, labels)
    sil = silhouette_score(latent, labels)

    print(f"MNIST clustering: ARI={ari:.4f}, NMI={nmi:.4f}, Sil={sil:.4f}")

    plot_tsne(latent, y, save_path=os.path.join(out_dir, 'mnist_tsne.png'))

def eval_iris(encoder_path, scaler_path, out_dir, n_clusters=3):
    from sklearn.datasets import load_iris
    data = load_iris()
    X = data.data
    y = data.target
    scaler = joblib.load(scaler_path)
    Xs = scaler.transform(X)
    encoder = tf.keras.models.load_model(encoder_path)
    latent = encoder.predict(Xs)
    ensure_dir(out_dir)

    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(latent)
    labels = kmeans.labels_
    ari = adjusted_rand_score(y, labels)
    nmi = normalized_mutual_info_score(y, labels)
    sil = silhouette_score(latent, labels)

    print(f"Iris clustering: ARI={ari:.4f}, NMI={nmi:.4f}, Sil={sil:.4f}")
    plot_tsne(latent, y, save_path=os.path.join(out_dir, 'iris_tsne.png'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mnist','iris'], default='mnist')
    parser.add_argument('--encoder', type=str, default='../results/encoder_mnist.h5')
    parser.add_argument('--scaler', type=str, default='../results/scaler.save')
    parser.add_argument('--out', type=str, default='../results')
    args = parser.parse_args()
    if args.dataset=='mnist':
        eval_mnist(args.encoder, args.out)
    else:
        eval_iris(args.encoder, args.scaler, args.out)
