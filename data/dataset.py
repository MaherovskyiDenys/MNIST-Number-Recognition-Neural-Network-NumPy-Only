import numpy as np
from idx2numpy import convert_from_file as convert
import os


def loader(train: bool = True, shuffle: bool = False) -> tuple[np.array, np.array]:
    """
    Dataset loader, by default loads dataset for training

    :returns
    normalized tuple [x, y]

    Shuffle needs to be added

    Train dataset shape: (60000, 28, 28)
    Test dataset shape: (10000, 28, 28)

    """
    base = os.path.dirname(__file__)

    image_files = {
        True: r"train/train-images.idx3-ubyte",
        False: r"test/t10k-images.idx3-ubyte"
    }

    label_files = {
        True: r"train/train-labels.idx1-ubyte",
        False: r"test/t10k-labels.idx1-ubyte"
    }

    x = convert(os.path.join(base, image_files[train]))
    y = convert(os.path.join(base, label_files[train]))

    # Normalizing
    x = x / 255.0

    # Shuffle
    if shuffle:
        ...

    return x, y