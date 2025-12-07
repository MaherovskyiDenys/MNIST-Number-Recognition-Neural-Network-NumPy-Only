# MNIST — Number Recognition Neural Network (NumPy Only)

A fully-from-scratch neural network built using only NumPy, created for educational purposes to understand what happens under the hood in machine learning.

This project demonstrates forward propagation, backpropagation, gradient descent, weight initialization, activation functions, and numerical stability — all without using machine-learning frameworks.

Diagram:
![Diagram](assets/diagram.png)

784 → 128 → 64 → 10
(ReLU → ReLU → Softmax)

## Features

* Fully custom 3-layer neural network
* ReLU + Softmax architecture
* Cross-entropy loss
* Mini-batch gradient descent
* He initialization for stable and efficient training
* Reaches ~97% accuracy on the MNIST test set
* NO ML frameworks — NumPy only

## Description
This project was built to deeply understand the fundamentals of machine learning.

It implements a simple 3-layer neural network (2 hidden layers + 1 output layer) that predicts handwritten digits from 28×28 grayscale images.
The code is intentionally simple and transparent to clearly show:

* how the forward pass works
* how gradients propagate backward
* how weights and biases update
* why numerical stability matters
* how batching and data reshaping work

Typical training time: ~30–45 seconds on a modern CPU.

Graphs showing loss and accuracy over 30 epochs (lr = 0.001) are included in the assets/ folder.

![Accuracy/Loss Graphs](assets/LossAndAccuracy.png)

## What I Learned

* How backpropagation really works mathematically
* Numerical stability techniques (log-sum-exp, safe softmax)
* Why good weight initialization matters
* Differences between ReLU and sigmoid
* How to structure and batch datasets
* How to flatten image inputs
* One-hot encoding for classification
* Evaluating loss vs. accuracy
* Importance of stability in softmax and cross-entropy

## Getting Started

Initialize the model:

```
from neuralnetwork.model import NumberClassification

model = NumberClassification()
```

`model.predict(img)` — Predicts the digit from a (28, 28) NumPy image

`model.train()` — Trains the model on the 60,000-sample MNIST training set

`model.forward()` — Returns probabilities (mainly used internally)

### Dependencies

* Python 3
* NumPy
* idx2numpy (for loading MNIST)
* OpenCV (optional) — for testing your own images

### Example: Predict Your Own Image
```
from neuralnetwork.model import NumberClassification
import cv2

# Load and normalize image
img = cv2.imread("example.png", cv2.IMREAD_GRAYSCALE) / 255

model = NumberClassification()
model.train()

result = model.predict(img)
print(result)

```
## Authors

Contributors names and contact info

[Denys Maherovskyi](https://github.com/MaherovskyiDenys)

## Version History

* Initial Release

## License

This project is licensed under the MIT License — see the `LICENSE.md` file for details.