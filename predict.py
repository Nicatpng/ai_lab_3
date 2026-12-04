"""
predict.py - Loads the saved model and returns the class name for a 32x32 RGB image.

Usage (from Python):
    from predict import predict
    print(predict("image.png"))              # pass a file path
    print(predict(numpy_array))              # or a (32,32,3) numpy array

Usage (from the terminal):
    python predict.py image.png

The prediction averages the probabilities of the image and its mirrored copy.
Since the model saw flipped images during training, this is a bit more stable
(measured on the CIFAR-10 test set: 95.40% -> 95.77%).
"""
import json
import os
import sys

import numpy as np
import keras
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

# The model and labels are loaded only once, not on every call.
_model = keras.models.load_model(os.path.join(HERE, "model.keras"))
with open(os.path.join(HERE, "class_labels.json"), encoding="utf-8") as f:
    _labels = json.load(f)               # {"0": "airplane", ...}


def predict(image):
    """image: a file path or a (32x32x3) numpy array. Returns the class name (str)."""
    # 1) Turn the input into an array
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")       # force RGB (handles RGBA / grayscale files)
    if isinstance(image, Image.Image):
        image = image.convert("RGB").resize((32, 32))  # shrink/enlarge if not 32x32
    arr = np.asarray(image, dtype="float32")

    # 2) Check the shape
    if arr.shape != (32, 32, 3):
        raise ValueError(f"Expected an image of shape (32, 32, 3), got {arr.shape} instead")

    # 3) Normalize exactly like in training: 0..255 -> 0..1
    if arr.max() > 1.0:
        arr = arr / 255.0

    # 4) Image + mirrored copy in one batch: (2,32,32,3); average the probabilities
    batch = np.stack([arr, arr[:, ::-1]])
    probs = _model.predict(batch, verbose=0).mean(axis=0)
    return _labels[str(int(np.argmax(probs)))]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py image.png")
    else:
        print(predict(sys.argv[1]))
