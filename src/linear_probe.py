# linear_probe.py
import argparse
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

def mnist_linear_probe(encoder_path, label_fraction=0.1):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x = np.concatenate([x_train, x_test]).astype('float32')/255.0
    y = np.concatenate([y_train, y_test])
    x = x[..., None]

    encoder = tf.keras.models.load_model(encoder_path)
    latent = encoder.predict(x, batch_size=256)

    X_train, X_val, y_tr, y_val = train_test_split(latent, y, train_size=label_fraction, stratify=y, random_state=0)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_tr)
    preds = clf.predict(X_val)
    acc = accuracy_score(y_val, preds)
    print(f"Linear probe (MNIST) with {label_fraction*100:.1f}% labels → acc = {acc:.4f}")

def iris_linear_probe(encoder_path, scaler_path, label_fraction=0.5):
    from sklearn.datasets import load_iris
    data = load_iris()
    X = data.data
    y = data.target
    scaler = joblib.load(scaler_path)
    Xs = scaler.transform(X)

    encoder = tf.keras.models.load_model(encoder_path)
    latent = encoder.predict(Xs)

    X_train, X_val, y_tr, y_val = train_test_split(latent, y, train_size=label_fraction, stratify=y, random_state=0)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_tr)
    preds = clf.predict(X_val)
    acc = accuracy_score(y_val, preds)
    print(f"Linear probe (Iris) with {label_fraction*100:.1f}% labels → acc = {acc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mnist','iris'], default='mnist')
    parser.add_argument('--encoder', type=str, default='../results/encoder_mnist.h5')
    parser.add_argument('--scaler', type=str, default='../results/scaler.save')
    parser.add_argument('--labels_frac', type=float, default=0.1)
    args = parser.parse_args()
    if args.dataset=='mnist':
        mnist_linear_probe(args.encoder, args.labels_frac)
    else:
        iris_linear_probe(args.encoder, args.scaler, args.labels_frac)
