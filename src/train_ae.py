# train_ae.py
import argparse
import numpy as np
import tensorflow as tf
from ae_models import build_mnist_autoencoder, build_tabular_autoencoder
from utils import show_reconstructions, ensure_dir
import os
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def train_mnist(latent_dim, epochs, batch_size, out_dir):
    (x_train, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype('float32')/255.0
    x_test = x_test.astype('float32')/255.0
    x_train = x_train[..., None]
    x_test = x_test[..., None]

    auto, encoder, decoder = build_mnist_autoencoder(latent_dim=latent_dim)
    auto.compile(optimizer='adam', loss='mse')

    ensure_dir(out_dir)
    ckpt = ModelCheckpoint(os.path.join(out_dir, 'auto_mnist.h5'), save_best_only=True, monitor='val_loss')
    es = EarlyStopping(patience=6, restore_best_weights=True)

    auto.fit(x_train, x_train, validation_split=0.1, epochs=epochs, batch_size=batch_size, callbacks=[ckpt, es])

    x_hat = auto.predict(x_test[:16])
    show_reconstructions(x_test[:16], x_hat, n=8, save_path=os.path.join(out_dir, 'recons.png'))

    encoder.save(os.path.join(out_dir, 'encoder_mnist.h5'))
    decoder.save(os.path.join(out_dir, 'decoder_mnist.h5'))

def train_iris(latent_dim, epochs, batch_size, out_dir):
    from sklearn.datasets import load_iris
    from sklearn.preprocessing import StandardScaler
    data = load_iris()
    X = data.data
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    auto, encoder, decoder = build_tabular_autoencoder(input_dim=Xs.shape[1], latent_dim=latent_dim)
    auto.compile(optimizer='adam', loss='mse')

    ensure_dir(out_dir)
    ckpt = ModelCheckpoint(os.path.join(out_dir, 'auto_iris.h5'), save_best_only=True, monitor='val_loss')
    es = EarlyStopping(patience=8, restore_best_weights=True)

    auto.fit(Xs, Xs, validation_split=0.1, epochs=epochs, batch_size=batch_size, callbacks=[ckpt, es])

    # save models
    encoder.save(os.path.join(out_dir, 'encoder_iris.h5'))
    decoder.save(os.path.join(out_dir, 'decoder_iris.h5'))
    # save scaler
    import joblib
    joblib.dump(scaler, os.path.join(out_dir, 'scaler.save'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mnist','iris'], default='mnist')
    parser.add_argument('--latent', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--out', type=str, default='../results')
    args = parser.parse_args()

    if args.dataset == 'mnist':
        train_mnist(args.latent, args.epochs, args.batch, args.out)
    else:
        train_iris(args.latent, args.epochs, args.batch, args.out)
