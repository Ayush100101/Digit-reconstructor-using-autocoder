# backend.py
import numpy as np
import tensorflow as tf
from PIL import Image
import streamlit as st

# Use Streamlit's caching to load the models only once
@st.cache_resource
def load_models():
    """Load the trained encoder and decoder models."""
    try:
        encoder = tf.keras.models.load_model('encoder_mnist.h5', compile=False)
        decoder = tf.keras.models.load_model('decoder_mnist.h5', compile=False)
        return encoder, decoder
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

def preprocess_image(image_data):
    """
    Preprocess the image from the canvas to match MNIST format.
    - Resize to 28x28
    - Convert to grayscale
    - Normalize pixel values
    """
    # The canvas returns a 4-channel RGBA image, we need grayscale
    img = Image.fromarray(image_data.astype('uint8'), 'RGBA')
    img = img.convert('L') # Convert to grayscale
    img = img.resize((28, 28), Image.NEAREST)
    
    # Convert to numpy array and normalize
    img_array = np.array(img).astype('float32') / 255.0
    
    # Reshape for the model (add batch and channel dimensions)
    img_array = np.reshape(img_array, (1, 28, 28, 1))
    
    return img_array

def reconstruct_image(encoder, decoder, processed_image):
    """
    Use the autoencoder to reconstruct the image.
    """
    # Get the latent representation from the encoder
    latent_vector = encoder.predict(processed_image)
    
    # Get the reconstructed image from the decoder
    reconstructed_image = decoder.predict(latent_vector)
    
    # Reshape back to a displayable image format
    reconstructed_image = np.reshape(reconstructed_image, (28, 28))
    
    return reconstructed_image