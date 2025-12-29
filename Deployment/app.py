import os
import streamlit as st
import numpy as np
from PIL import Image
import urllib.request

from utils import (
    gen_labels,
    preprocess,
    model_arc,
    reduce_reuse_recycle
)

# ---------------------------------
# Page config
# ---------------------------------
st.set_page_config(
    page_title="Garbage Segregation",
    layout="centered"
)

# ---------------------------------
# Paths
# ---------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "weights", "model.h5")

# ---------------------------------
# Load labels
# ---------------------------------
@st.cache_data
def load_labels():
    return gen_labels()

labels = load_labels()

# ---------------------------------
# Load trained model
# ---------------------------------
@st.cache_resource
def load_model():
    model = model_arc(num_classes=len(labels))
    model.load_weights(MODEL_PATH)
    return model

model = load_model()

# ---------------------------------
# UI
# ---------------------------------
st.markdown("<center><h1>♻️ Garbage Segregation System</h1></center>", unsafe_allow_html=True)
st.markdown("<center><h3>Upload a waste image to classify and get disposal guidance</h3></center>", unsafe_allow_html=True)

# ---------------------------------
# Image input
# ---------------------------------
image = None
option = st.selectbox(
    "Choose image source",
    ("Select", "Upload from device", "Upload via URL")
)

if option == "Upload from device":
    file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])
    if file:
        image = Image.open(file)

elif option == "Upload via URL":
    url = st.text_input("Enter image URL")
    if st.button("Load Image"):
        try:
            image = Image.open(urllib.request.urlopen(url))
        except:
            st.error("❌ Invalid image URL")

# ---------------------------------
# Prediction
# ---------------------------------
if image is not None:
    st.image(image, width=300, caption="Uploaded Image")

    if st.button("Predict"):
        with st.spinner("Analyzing image..."):
            img = preprocess(image)
            prediction = model.predict(img)

            class_index = np.argmax(prediction[0])
            class_name = labels[class_index]

            action, message = reduce_reuse_recycle(class_name)

            st.success(f"🗑️ Waste Type: **{class_name.upper()}**")
            st.info(f"{action} → {message}")
