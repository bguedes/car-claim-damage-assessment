"""Run with: docker compose run --rm server python -m unittest -v"""
import base64
import io
import unittest

import numpy as np
from PIL import Image

import app as server
from model import IMAGENET_CLASSES, assess, best_label


class FakeModel:
    """Answers fixed scores, to test the order of the questions."""

    def __init__(self, imagenet_class, damage, location=(0.1, 0.8, 0.1), severity=(0.2, 0.1, 0.7)):
        car = np.zeros(1000)
        car[imagenet_class] = 0.9
        self.scores = {"car": car, "damage": [damage], "location": location, "severity": severity}

    def predict(self, photos, verbose=0):
        return {k: np.array([v]) for k, v in self.scores.items()}


def photo():
    out = io.BytesIO()
    Image.new("RGB", (300, 200), "grey").save(out, "JPEG")
    return out.getvalue()


class Questions(unittest.TestCase):
    def test_no_car_stops_the_questions(self):
        result = assess(FakeModel(0, 0.0), photo())
        self.assertEqual((result["carDetected"], result["isDamaged"], result["severity"]), (False, None, None))

    def test_says_what_it_sees_instead_of_a_car(self):
        for imagenet_class, expected in ((207, "Dog"), (281, "Cat"), (571, "Gas pump"), (705, "Railway carriage")):
            result = assess(FakeModel(imagenet_class, 0.0), photo())
            self.assertEqual((result["carDetected"], result["seenAs"]), (False, expected))

    def test_a_faint_trace_of_car_is_not_enough(self):
        model = FakeModel(281, 0.0)
        model.scores["car"][IMAGENET_CLASSES.index("cab")] = 0.05
        self.assertFalse(assess(model, photo())["carDetected"])

    def test_undamaged_car_has_no_location(self):
        result = assess(FakeModel(IMAGENET_CLASSES.index("sports car"), 0.9), photo())
        self.assertEqual((result["isDamaged"], result["localization"]), (False, None))

    def test_damaged_car(self):
        result = assess(FakeModel(IMAGENET_CLASSES.index("sports car"), 0.1), photo())
        self.assertEqual((result["isDamaged"], result["localization"], result["severity"]), (True, "Rear", "Severe"))
        self.assertAlmostEqual(result["confidence"]["isDamaged"], 0.9)

    def test_labels(self):
        self.assertEqual(best_label("damage", [0.75]), ("whole", 0.75))


class Api(unittest.TestCase):
    def post(self, body):
        return server.app.test_client().post("/receive/claim/image", json=body)

    def test_real_model_answers(self):
        response = self.post({"claimId": "7", "carImageBased64encoding": base64.b64encode(photo()).decode()})
        self.assertEqual((response.status_code, response.json["claimId"]), (200, "7"))

    def test_bad_requests(self):
        for body in ({}, [], {"carImageBased64encoding": "%%%"}, {"carImageBased64encoding": "AQID"}):
            self.assertEqual(self.post(body).status_code, 400, body)


if __name__ == "__main__":
    unittest.main()
