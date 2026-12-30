"""One model for the four questions of the claim.

VGG16 looks at the photo once for the three damage questions, and each question has its own head:

    photo ─ VGG16 ─┬─ ImageNet layers ─ is it a car?
                   ├─ head "damage" ─── is it damaged?
                   ├─ head "location" ─ front, rear or side?
                   └─ head "severity" ─ minor, moderate or severe?

VGG16 and its ImageNet layers are public and downloaded by Keras.
The heads are the parts trained for this demo: heads/*.weights.h5.
"""
import io
import json
from pathlib import Path

import keras
import numpy as np
from keras import layers
from PIL import Image, ImageOps

HERE = Path(__file__).parent
SIZE = 224

# The order of the labels is the order of the training folders
LABELS = {
    "damage": ["damaged", "whole"],
    "location": ["Front", "Rear", "Side"],
    "severity": ["Minor", "Moderate", "Severe"],
}

# The 1000 things ImageNet can name
IMAGENET_CLASSES = json.loads((HERE / "imagenet_classes.json").read_text())

# It has no "car" class, but several kinds of vehicles and car parts: these count as a car.
# "railway carriage" is what ImageNet calls "passenger car": it must stay out of this list.
CAR_NAMES = [
    "minivan", "sports car", "pickup", "convertible", "grille", "jeep", "beach wagon", "car wheel",
    "racer", "limousine", "cab", "minibus", "moving van", "tow truck", "trailer truck", "snowplow",
    "recreational vehicle", "police van", "ambulance", "fire engine", "garbage truck", "car mirror",
    "Model T",
]
CAR_CLASSES = [IMAGENET_CLASSES.index(name) for name in CAR_NAMES]

# A photo shows a car when the car classes add up to at least this probability.
# Low on purpose: a badly damaged car does not look much like a car any more.
CAR_THRESHOLD = 0.10


def build_head(name):
    """The layers trained for one question, on top of what VGG16 sees."""
    n = len(LABELS[name])
    last = layers.Dense(1, activation="sigmoid") if n == 2 else layers.Dense(n, activation="softmax")
    return keras.Sequential(
        [
            layers.Input((7, 7, 512)),
            layers.Flatten(),
            layers.Dense(224, activation="relu"),
            layers.Dropout(0.5),
            last,
        ],
        name=name,
    )


def build_model():
    vgg = keras.applications.VGG16(weights="imagenet")
    base = keras.Model(vgg.input, vgg.get_layer("block5_pool").output, name="vgg16_base")

    photo = keras.Input((SIZE, SIZE, 3), name="photo")  # RGB, 0 to 255

    # Car detection expects the ImageNet preparation: blue first, average colour removed
    x = base(layers.Lambda(keras.applications.vgg16.preprocess_input, output_shape=(SIZE, SIZE, 3))(photo))
    for name in ("flatten", "fc1", "fc2", "predictions"):
        x = vgg.get_layer(name)(x)
    outputs = {"car": x}

    # The heads were trained on photos simply scaled from 0 to 1
    seen = base(layers.Rescaling(1 / 255)(photo))
    for name in LABELS:
        head = build_head(name)
        head.load_weights(HERE / "heads" / f"{name}.weights.h5")
        outputs[name] = head(seen)

    return keras.Model(photo, outputs)


def read_photo(data):
    """Bytes of an image file -> array the model accepts. Raises on anything else."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    pixels = np.asarray(image, dtype="float32")
    return keras.ops.convert_to_numpy(keras.ops.image.resize(pixels, (SIZE, SIZE)))


def best_label(name, scores):
    """Label and confidence of one head."""
    if len(scores) == 1:  # sigmoid: probability of the second label
        scores = [1 - scores[0], scores[0]]
    i = int(np.argmax(scores))
    return LABELS[name][i], float(scores[i])


def seen_as(scores):
    """What the photo looks like when it is not a car. ImageNet names breeds: we say cat or dog."""
    groups = {"dog": scores[151:269].sum(), "cat": scores[281:286].sum()}
    i = int(np.argmax(scores))
    groups.setdefault(IMAGENET_CLASSES[i], scores[i])
    label = max(groups, key=groups.get)
    return label.capitalize(), float(groups[label])


def assess(model, data):
    """Asks the four questions in order, and stops as soon as the next one makes no sense."""
    out = {k: v[0] for k, v in model.predict(read_photo(data)[None], verbose=0).items()}

    is_car = bool(out["car"][CAR_CLASSES].sum() >= CAR_THRESHOLD)
    result = {"carDetected": is_car, "seenAs": None, "isDamaged": None, "localization": None, "severity": None, "confidence": {}}
    if not is_car:
        result["seenAs"], result["confidence"]["seenAs"] = seen_as(out["car"])
        return result

    label, result["confidence"]["isDamaged"] = best_label("damage", out["damage"])
    result["isDamaged"] = label == "damaged"
    if not result["isDamaged"]:
        return result

    result["localization"], result["confidence"]["localization"] = best_label("location", out["location"])
    result["severity"], result["confidence"]["severity"] = best_label("severity", out["severity"])
    return result
