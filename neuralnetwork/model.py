import numpy as np
from neuralnetwork.utils import relu, relu_derivative, safe_softmax, flattening, convert_to_one_hot
from data.dataset import loader


class NumberClassification:
    def __init__(self):
        self.lr = 1e-03  # 0.001
        self.epochs = 30

        # Decrease values of weights * √ 2 / n due to lots of inputs
        self.layer_1 = np.random.randn(784, 128) * np.sqrt(2 / 784)
        self.layer_2 = np.random.randn(128, 64) * np.sqrt(2 / 128)
        self.layer_3 = np.random.randn(64, 10) * np.sqrt(2 / 64)

        self.bias_1 = np.zeros((1, 128))
        self.bias_2 = np.zeros((1, 64))
        self.bias_3 = np.zeros((1, 10))

    def forward(self, x: np.ndarray, train: bool = False) -> tuple[np.ndarray] | np.ndarray:
        # x: dims (28, 28) or (n, 28, 28) - already normalized!
        flatten = flattening(x)

        z1 = np.dot(flatten, self.layer_1) + self.bias_1
        h1 = relu(z1)

        z2 = np.dot(h1, self.layer_2) + self.bias_2
        h2 = relu(z2)

        z3 = np.dot(h2, self.layer_3) + self.bias_3

        probabilities = safe_softmax(z3)

        return (flatten, h1, h2, probabilities) if train else probabilities

    def predict(self, x: np.ndarray) -> np.ndarray[int]:
        """return clean predicted value as int"""
        probabilities = self.forward(x, train=False)
        return np.argmax(probabilities, axis=-1)

    def train(self) -> None:
        # Load dataset
        X, Y = loader(train=True, shuffle=True)

        batch_size = 64

        for epoch in range(self.epochs):
            total_loss = 0
            num_batches = X.shape[0] // batch_size

            for i in range(0, X.shape[0], batch_size):
                # Batching train data
                X_batch = X[i:i + batch_size]
                Y_batch = Y[i:i + batch_size]

                flatten, h1, h2, result = self.forward(X_batch, train=True)

                Y_batch = convert_to_one_hot(Y_batch)

                # Calculate loss using "Cross-entropy loss"
                loss = -np.mean(np.sum(Y_batch * np.log(result + 1e-12), axis=1))
                total_loss += loss

                # Gradients
                error = result - Y_batch
                err_h2 = np.dot(error, self.layer_3.T) * relu_derivative(h2)
                err_h1 = np.dot(err_h2, self.layer_2.T) * relu_derivative(h1)

                # Update weights and biases
                self.layer_3 -= self.lr * np.dot(h2.T, error)
                self.bias_3 -= self.lr * np.sum(error, axis=0, keepdims=True)

                self.layer_2 -= self.lr * np.dot(h1.T, err_h2)
                self.bias_2 -= self.lr * np.sum(err_h2, axis=0, keepdims=True)

                self.layer_1 -= self.lr * np.dot(flatten.T, err_h1)
                self.bias_1 -= self.lr * np.sum(err_h1, axis=0, keepdims=True)

            if epoch % 2 == 0:
                print(f"Epoch: #{epoch} | Loss: {total_loss / num_batches}")