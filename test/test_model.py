from neuralnetwork.model import NumberClassification
from data.dataset import loader
import numpy as np

model = NumberClassification()

print(f"Training...")
model.train()

x_test, y_test = loader(train=False)  # Load data

predicted = model.predict(x_test)

correct = np.sum(predicted == y_test)  # n of correct
n = len(x_test)  # n of samples
accuracy = correct / n  # Accuracy

print(f"[After] ~ Wrong {n - correct}/{n} | Correct {correct}/{n} | Accuracy {accuracy * 100:.2f}%")
