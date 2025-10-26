# src/app.py

import streamlit as st
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
import torch

# --- 1. SETUP THE MODEL ---
# We use a @st.cache_resource decorator to ensure the model is loaded only ONCE
# at the start of the app, not on every user interaction. This saves a lot of time.
@st.cache_resource
def load_model():
    """
    Loads the pre-trained image classification model and processor.
    We're using a model fine-tuned on a "trash" dataset.
    Model: 'garythung/swin-tiny-patch4-window7-224-trash-classification'
    """
    # Define the model checkpoint we want to use
    model_checkpoint = "youssefabdelmottaleb/Garbage-Classification-SWIN-Transformer"
    
    # Load the processor (converts images into the format the model expects)
    processor = AutoImageProcessor.from_pretrained(model_checkpoint)
    
    # Load the model itself (the "brain")
    model = AutoModelForImageClassification.from_pretrained(model_checkpoint)
    
    return processor, model

# Call the function to load the model and processor
# This will run once when the app starts
processor, model = load_model()

# --- 2. DEFINE THE PREDICTION FUNCTION ---
# --- 2. DEFINE THE PREDICTION FUNCTION ---
def predict_trash(image):
    """
    Takes a PIL Image, processes it, and returns the predicted label.
    """
    try:
        # --- THIS IS THE FIX ---
        # Ensure the image is in RGB format (3 channels)
        # This handles grayscale (1 channel) or PNGs with alpha (4 channels)
        rgb_image = image.convert("RGB")
        
        # Process the *converted* image: resize, normalize, and convert to tensors
        inputs = processor(images=rgb_image, return_tensors="pt")
        
        # Make a prediction
        with torch.no_grad(): # Turn off gradient calculations (saves memory)
            outputs = model(**inputs)
        
        # Get the class with the highest probability
        logits = outputs.logits
        predicted_class_idx = logits.argmax(-1).item()
        
        # Get the human-readable label string (e.g., "plastic", "cardboard")
        predicted_label = model.config.id2label[predicted_class_idx]
        
        return predicted_label
    
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None

# --- 3. BUILD THE STREAMLIT UI (THE WEBSITE) ---

# Set the title and a small description for the webpage
st.title("♻️ WasteWise: Trash Classifier")
st.write("Upload an image of trash, and the model will try to classify it.")
st.write("This app uses a pre-trained 'Swin Transformer' model from Hugging Face.")

# Create the file uploader widget
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # If a file is uploaded, open it as an image
    image = Image.open(uploaded_file)
    
    # Display the uploaded image
    st.image(image, caption="You uploaded this image:", use_column_width=True)
    
    # Add a "Classify" button
    if st.button("Classify Image"):
        # Show a spinner while the model is thinking
        with st.spinner("Classifying..."):
            # Call our prediction function
            label = predict_trash(image)
            
            if label:
                # Display the result!
                st.success(f"**Prediction:** {label.title()}")

# Add a little footer
st.markdown("---")
st.markdown("Created by us, powered by Streamlit and Hugging Face. Let's do our best! 👊")

