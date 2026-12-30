# Car Claim Damage Assessment

Assess the damage of a car from one photo, for an insurance claim, with neural networks trained on photos sorted by hand.

This is a new version of a demo created in 2020, which had also been adapted to the Cloudera platform.

## Why

A car accident is stressful, and the claim that follows is slow: forms, letters, and several people involved. The idea is to let the driver take a photo, and to let computer vision classify the damage, so that the insurer can sort the claims faster.

![A usual claim compared with a claim that starts from one photo](docs/why.svg)

## Workflow

![Workflow: car, damaged, then location and severity](docs/workflow.svg)

| Step | Role | Decided by |
|---|---|---|
| Car? | First gate: stops cats, dogs, houses... | VGG16 as published: its car classes must add up to 10 % or more |
| Damaged? | Second gate: stops undamaged cars | Head `damage`, 2 answers |
| Location? | Classification | Head `location`, 3 answers |
| Severity? | Classification | Head `severity`, 3 answers |

The result gives no description, no list of damaged parts and no price.

![The page after an assessment](docs/page.jpg)

## Start

```bash
docker compose up --build
```

Open <http://localhost:8082>. The first build downloads about 600 MB of public weights. The server uses about 2 GB of memory. The page loads its styles from the internet.

## How it works

| Folder | Content |
|---|---|
| `web/` | Web page (Spring Boot, Thymeleaf) |
| `server/app.py` | API called by the page |
| `server/model.py` | The model and the order of the questions |
| `server/heads/` | The trained parts, one file per question |
| `server/train.py` | Training |
| `server/training-data/` | Photos sorted by hand, one folder per answer |

## Can a computer "see" car damage?

The models are convolutional neural networks. Training one from nothing takes millions of photos, so this demo uses **transfer learning**:

1. **Start from VGG16**, a network already trained on ImageNet (1000 kinds of objects). It turns each photo into 25,088 numbers that describe shapes and textures.
2. **Train only a small head** on top of it, which links these numbers to our answers. About 300 photos per answer are enough to start.

![VGG16 describes the photo, and one small head answers each question](docs/transfer-learning.svg)

VGG16 is shared by all the questions, and each question adds a head of 21 MB. VGG16 itself is not changed by our training.

The training photos, sorted by hand, show 1,150 damaged cars and 1,150 undamaged cars. The damaged ones are sorted again by location and by severity.

## Keras and VGG16: who does what?

They are often seen together, but they are not the same kind of thing:

- **Keras is a tool**: a Python library to build, train and run neural networks. On its own, it recognises nothing.
- **VGG16 is a neural network**: a precise architecture, published by the University of Oxford in 2014 and trained on more than a million photos.

Think of Keras as the kitchen and VGG16 as a recipe. Keras comes with VGG16 ready to use, which is why the two are easily confused:

```python
vgg = keras.applications.VGG16(weights="imagenet")
```

Each can do without the other: Keras also offers ResNet or EfficientNet, and VGG16 also exists for PyTorch.

| In this project | Role |
|---|---|
| VGG16 | Sees: describes the photo in numbers, and tells whether it shows a car |
| Our heads | Decide: damaged or not, where, how badly. The only part trained with our photos |
| Keras | Runs it all: loads VGG16, builds and trains the heads, computes the answers |
| TensorFlow | The engine under Keras, which does the calculations |

### Why TensorFlow and not PyTorch?

This demo was created in 2020, when Keras and TensorFlow were a common choice. TensorFlow is kept here to show how it was done. For a new project today, PyTorch would make more sense: it has become the most used framework for research and recent models.

Keras no longer depends on TensorFlow: since version 3, it also runs on PyTorch or JAX. With PyTorch installed and `KERAS_BACKEND=torch`, the prediction code of this project runs unchanged and gives the same scores.

## Results

Measured on the validation photos, which are not used for training (except five that are in both sets):

| Question | Accuracy | Precision | Recall | Photos |
|---|---|---|---|---|
| Car? (these photos all show a car) | 97 % | | | 460 |
| Damaged? | 92 % | 92 % | 92 % | 460 |
| Location? | 71 % | 71 % | 71 % | 171 |
| Severity? | 65 % | 65 % | 65 % | 171 |

Accuracy is the share of right answers. Precision: when the model gives an answer, how often it is right. Recall: how many of the real cases it finds. Both are averages over the answers.

![Right and wrong answers of the three heads](docs/results.svg)

Where the models go wrong:

- **Damaged?** 22 of the 230 damaged cars are taken for undamaged ones.
- **Location?** Rear damage is the hardest to recognise: 31 of 50 photos. Seen from close up, a front and a rear can look alike.
- **Severity?** "Moderate" is right for 29 of 55 photos only. The limit between two levels was a matter of opinion when the photos were sorted.

These scores are a little optimistic: the best training epoch was chosen on the same photos. The confidence shown on the page is not a guarantee either: the model is often "100 %" sure of a wrong answer.

## Train again

```bash
docker compose run --rm server python train.py location   # or damage, severity
```

It takes a minute or two on a laptop. The script compares the new head with the one in use and writes it to `server/trained/`. Copy it to `server/heads/` and rebuild to use it.

Adding a question, or a new answer to a question, means sorting hundreds of photos by hand and training again.

## Tests

```bash
docker compose run --rm server python -m unittest discover -v tests
```

The tests of the web page run during its build.

## Conclusions and next step

- Transfer learning gives useful answers with little data: only 1,150 photos of damaged cars.
- It cannot go beyond the answers it was trained for. Predicting a repair cost would take a richer dataset, with the make, the model and the cost of each repair.

## Credits

The method, the workflow, the texts of the page and the training photos come from [Car Damage Detective](https://github.com/neokt/car-damage-detective). The single model, the prediction API, the Spring Boot application and the car detection rule are specific to this version.

The image dataset of Car Damage Detective is made available under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). Its author collected the photos from Google Images and the Stanford Car dataset: the rights on each photo stay with its owner.

Photo in the screenshot: [Tilehurst, Berkshire - UK](https://www.flickr.com/photos/33756577@N08/3845401003) by Mic V., [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), number hidden. The drawings were made for this project.
