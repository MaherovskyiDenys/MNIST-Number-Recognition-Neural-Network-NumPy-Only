import numpy as np

def safe_softmax(x):
    """
    Numerically stable softmax function

    Reference:
        https://medium.com/@weidagang/essential-math-for-machine-learning-safe-softmax-1ddcc21c744f

    :param x: dims can be (10, ) or (n, 10)

    :return: Softmax probabilities with the same shape as input as np.array

    Example:
        input:
            x = np.array[0.15178359 0.91790428 0.48003285 5.88461138 0.00142665 0.15293116
            0.8846527  0.55962359 0.61684519 0.30578985]
        return:
            np.array[0.00310959 0.00668998 0.00431777 0.96036922 0.00267549 0.00311316
            0.00647118 0.00467547 0.00495081 0.00362733]
    """

    x_shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def relu(x):
    return np.maximum(0.0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def flattening(x: np.ndarray):
    """
    Flatten 2D or 3D image arrays into 1D vectors

    Example:
        (28, 28) to (784, )
        (60000, 28, 28) to (60000, 784)

    :param x: Input array
    :return: Flatten array
    """

    if x.ndim == 3:  # batch of samples
        return x.reshape(x.shape[0], -1)

    return x.reshape(1, -1)  # single sample

def convert_to_one_hot(y_true: np.ndarray) -> np.ndarray:
    num_classes = 10
    """
    Creates empty array with length 10 for [0-9]

    Sets y_true index to 1.0
    
    Example:
        input:
            y_true = np.array[2 3 4]
        return:
            np.array[[0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
                     [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
                     [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]]

    :param y_true: Array of target values with dims (1, n)
    :return: OneHot array with target value = 1. else 0.
    """
    emp = np.zeros((y_true.shape[0], num_classes))
    emp[np.arange(y_true.shape[0]), y_true] = 1.0
    return emp