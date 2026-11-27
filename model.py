"""Завантаження власної донавченої моделі й прогноз для одного зображення."""
import json
from pathlib import Path

import keras
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "characters_model.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"

MODEL_NAME = "EfficientNetV2-B0 (донавчена на героях «Історії іграшок»)"
IMG_SIZE = (160, 160)  # розмір входу, з яким модель навчалась

with open(CLASSES_PATH, encoding="utf-8") as f:
    CLASSES = json.load(f)  # порядок = порядок виходів моделі (алфавітний, як у image_dataset_from_directory)


def load_model():
    return keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(image: Image.Image) -> tuple[np.ndarray, Image.Image]:
    """Готує картинку так само, як при навчанні: центральне обрізання до квадрата і 160×160.

    Нормалізація пікселів уже всередині моделі, тому на вхід ідуть значення 0–255.
    Повертає масив для моделі і саму обрізану картинку (щоб показати, що бачить модель).
    """
    image = ImageOps.exif_transpose(image)  # фото з телефона можуть бути «повернуті» в EXIF
    image = image.convert("RGB")  # RGBA, сірі, CMYK, палітра -> 3 канали
    crop = ImageOps.fit(image, IMG_SIZE, method=Image.Resampling.BILINEAR)
    array = np.asarray(crop, dtype="float32")[None]  # (1, 160, 160, 3)
    return array, crop


def predict(model, image: Image.Image) -> tuple[list[dict], Image.Image]:
    """Повертає всі класи, посортовані за ймовірністю, і обрізану картинку."""
    array, crop = prepare_image(image)
    probs = model.predict(array, verbose=0)[0]
    order = np.argsort(probs)[::-1]
    results = [{**CLASSES[i], "prob": float(probs[i])} for i in order]
    return results, crop
