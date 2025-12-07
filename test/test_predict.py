import cv2
from neuralnetwork.model import NumberClassification

"""
Testing single 28x28 image of a number handwritten [white color, no background]
to test prediction
"""

img = cv2.imread("img/1.png", cv2.IMREAD_GRAYSCALE) / 255  # / 255 to normalize input, grey to have only 1 channel

model = NumberClassification()

model.train()

print(f"Result: {model.predict(img)}")

