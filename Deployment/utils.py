import os
import numpy as np
from PIL import Image

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model


# ---------------------------------
# Generate labels from dataset
# ---------------------------------
def gen_labels():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_dir = os.path.join(BASE_DIR, "Data", "Train")

    datagen = ImageDataGenerator(rescale=1./255)

    generator = datagen.flow_from_directory(
        train_dir,
        target_size=(300, 300),
        batch_size=32,
        class_mode="sparse",
        shuffle=False
    )

    # index → class name
    labels = {v: k for k, v in generator.class_indices.items()}
    return labels


# ---------------------------------
# Image preprocessing
# ---------------------------------
def preprocess(image):
    image = image.convert("RGB")
    image = image.resize((300, 300), Image.Resampling.LANCZOS)
    image = np.array(image, dtype="float32") / 255.0
    image = np.expand_dims(image, axis=0)
    return image


# ---------------------------------
# Inception-V3 model
# ---------------------------------
def model_arc(num_classes=6):
    base_model = InceptionV3(
        weights="imagenet",
        include_top=False,
        input_shape=(300, 300, 3)
    )

    base_model.trainable = False  # transfer learning

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    output = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)
    return model


# ---------------------------------
# Reduce / Reuse / Recycle logic
# ---------------------------------
def reduce_reuse_recycle(waste_type):
    waste_type = waste_type.lower()

    if waste_type == "organic":
        return (
            "🌱 COMPOST",
            "This is biodegradable waste. Dispose it in wet waste / compost bin."
        )

    elif waste_type == "glass":
        return (
            "🔁 REUSE / ♻️ RECYCLE",
            "Glass bottles can be reused. If broken, send for recycling."
        )

    elif waste_type == "plastic":
        return (
            "♻️ RECYCLE",
            "Plastic should be recycled. Avoid single-use plastics whenever possible."
        )

    elif waste_type == "metal":
        return (
            "♻️ RECYCLE",
            "Metal waste has high recycling value and should be recycled."
        )

    elif waste_type == "paper":
        return (
            "♻️ RECYCLE",
            "Paper waste should be recycled. Keep it dry and clean."
        )

    elif waste_type == "cardboard":
        return (
            "♻️ RECYCLE",
            "Flatten cardboard boxes before recycling."
        )

    else:
        return (
            "❓ UNKNOWN",
            "Waste type not recognized. Please dispose responsibly."
        )
