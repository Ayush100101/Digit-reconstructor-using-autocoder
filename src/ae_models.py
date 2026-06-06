# ae_models.py
import tensorflow as tf
from tensorflow.keras import layers, Model

def build_mnist_autoencoder(latent_dim=64, input_shape=(28,28,1)):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inp)
    x = layers.MaxPool2D(2, padding='same')(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPool2D(2, padding='same')(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    z = layers.Dense(latent_dim, name='latent')(x)

    # encoder
    encoder = Model(inputs=inp, outputs=z, name='encoder')

    # decoder
    latent_in = layers.Input(shape=(latent_dim,))
    x = layers.Dense(7*7*64, activation='relu')(latent_in)
    x = layers.Reshape((7,7,64))(x)
    x = layers.Conv2DTranspose(64, 3, strides=1, padding='same', activation='relu')(x)
    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2DTranspose(32, 3, strides=1, padding='same', activation='relu')(x)
    x = layers.UpSampling2D(2)(x)
    out = layers.Conv2D(1, 3, activation='sigmoid', padding='same')(x)
    decoder = Model(inputs=latent_in, outputs=out, name='decoder')

    auto = Model(inputs=inp, outputs=decoder(encoder(inp)), name='autoencoder')
    return auto, encoder, decoder

def build_tabular_autoencoder(input_dim, latent_dim=16):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation='relu')(inp)
    x = layers.Dense(32, activation='relu')(x)
    z = layers.Dense(latent_dim, activation='relu', name='latent')(x)
    encoder = Model(inputs=inp, outputs=z, name='encoder_tabular')

    latent_in = layers.Input(shape=(latent_dim,))
    x = layers.Dense(32, activation='relu')(latent_in)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(input_dim, activation='linear')(x)
    decoder = Model(inputs=latent_in, outputs=out, name='decoder_tabular')

    auto = Model(inputs=inp, outputs=decoder(encoder(inp)), name='autoencoder_tabular')
    return auto, encoder, decoder
