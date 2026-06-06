# app.py
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import backend as be

# Set up the page configuration
st.set_page_config(page_title="MNIST Autoencoder", layout="wide")

st.title("🎨 Interactive MNIST Autoencoder")
st.write("Draw a digit (0-9) in the box below and click 'Reconstruct' to see the model's reconstruction.")

# Load the encoder and decoder models using our backend function
encoder, decoder = be.load_models()

# Create two columns for the UI
col1, col2 = st.columns(2)

with col1:
    st.subheader("Draw a Digit Here")
    # Create a canvas component
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",  # Fixed fill color with some opacity
        stroke_width=20,
        stroke_color="#FFFFFF", # White stroke
        background_color="#000000", # Black background
        update_streamlit=True,
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

with col2:
    st.subheader("Reconstructed Digit")
    reconstruct_button = st.button("Reconstruct")

    # Placeholder for the reconstructed image
    output_image_placeholder = st.empty()
    output_image_placeholder.image(
        "https://dummyimage.com/280x280/000/fff.png&text=Output", 
        width=280
    )


# If the models are loaded and the button is clicked
if encoder and decoder and reconstruct_button:
    if canvas_result.image_data is not None:
        # Preprocess the drawn image
        processed_img = be.preprocess_image(canvas_result.image_data)
        
        # Get the reconstruction
        reconstructed_img = be.reconstruct_image(encoder, decoder, processed_img)
        
        # Display the reconstructed image in the placeholder
        output_image_placeholder.image(reconstructed_img, width=280)
    else:
        st.warning("Please draw a digit before reconstructing.")

st.info("This app uses a trained autoencoder. The encoder compresses the image into a small latent space, and the decoder attempts to recreate it from that compressed data.")