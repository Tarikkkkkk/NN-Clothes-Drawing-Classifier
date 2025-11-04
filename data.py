import numpy as np
import struct


def load_data(path):
    with open(path, 'rb') as file:
        magic_num, num_item = struct.unpack(">II", file.read(8))
        if magic_num == 2051:
            rows, columns = struct.unpack(">II", file.read(8))
            loaded_data = np.frombuffer(file.read(), dtype=np.uint8).reshape(num_item, rows * columns)
        elif magic_num == 2049:
            loaded_data = np.frombuffer(file.read(), dtype=np.uint8)
        else:
            print(f"Incorrect magic number in file {path}")
            return None
    return loaded_data


def load_mnist():
    x_train = load_data("train-images-idx3-ubyte") / 255.0
    y_train = load_data("train-labels-idx1-ubyte")
    x_test = load_data("t10k-images-idx3-ubyte") / 255.0
    y_test = load_data("t10k-labels-idx1-ubyte")

    return x_train, y_train, x_test, y_test
