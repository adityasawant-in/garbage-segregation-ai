import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from Deployment.utils import model_arc


# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "Data", "Train")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
MODEL_PATH = os.path.join(WEIGHTS_DIR, "model.h5")


# -----------------------------
# Data generators
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_gen = datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(300, 300),
    batch_size=32,
    class_mode="sparse",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(300, 300),
    batch_size=32,
    class_mode="sparse",
    subset="validation"
)


# -----------------------------
# Model
# -----------------------------
model = model_arc(num_classes=train_gen.num_classes)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)


# -----------------------------
# Save model
# -----------------------------
os.makedirs(WEIGHTS_DIR, exist_ok=True)
model.save(MODEL_PATH)

print("✅ Training complete. Model saved at:", MODEL_PATH)
