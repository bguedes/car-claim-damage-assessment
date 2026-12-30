"""Trains one head again: python train.py damage | location | severity

This is how it was done before generative AI: one set of photos sorted by hand
into folders, and one training, for every question.

1. VGG16, already trained on ImageNet, turns each photo into 7 x 7 x 512 numbers.
2. Only the small head learns to link these numbers to our labels.

The result goes to trained/. Copy it to heads/ to use it in the application.
"""
import sys
from pathlib import Path

import keras
import numpy as np

from model import HERE, LABELS, build_head, read_photo

EPOCHS = 15


def load_features(folder, base):
    """The label of a photo is the folder it is in."""
    features, labels = [], []
    for label, directory in enumerate(sorted(d for d in folder.iterdir() if d.is_dir())):
        photos = np.stack([read_photo(f.read_bytes()) for f in sorted(directory.iterdir()) if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
        print(f"  {folder.name}/{directory.name}: {len(photos)} photos")
        features.append(base.predict(photos / 255, batch_size=16, verbose=0))
        labels += [label] * len(photos)
    return np.concatenate(features), np.array(labels)


def main(name):
    data = HERE / "training-data" / name
    base = keras.applications.VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    x, y = load_features(data / "training", base)
    x_val, y_val = load_features(data / "validation", base)

    loss = "binary_crossentropy" if len(LABELS[name]) == 2 else "sparse_categorical_crossentropy"
    current = build_head(name)
    current.load_weights(HERE / "heads" / f"{name}.weights.h5")
    current.compile(loss=loss, metrics=["accuracy"])

    target = HERE / "trained" / f"{name}.weights.h5"
    target.parent.mkdir(exist_ok=True)
    head = build_head(name)
    head.compile(optimizer="rmsprop", loss=loss, metrics=["accuracy"])
    keep_best = keras.callbacks.ModelCheckpoint(target, monitor="val_accuracy", save_best_only=True, save_weights_only=True)
    history = head.fit(x, y, epochs=EPOCHS, batch_size=16, validation_data=(x_val, y_val), callbacks=[keep_best], verbose=2).history

    print(f"\n{name}: {len(y)} training photos, {len(y_val)} validation photos")
    print(f"  head in use   {current.evaluate(x_val, y_val, verbose=0)[1]:.1%}")
    print(f"  new head      {max(history['val_accuracy']):.1%}  -> {target.relative_to(HERE)}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in LABELS:
        sys.exit(__doc__)
    main(sys.argv[1])
