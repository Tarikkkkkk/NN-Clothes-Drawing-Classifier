import numpy as np
import pickle
from data import load_mnist
from model import NeuralNetwork


def batch(x, y, b_size):
    samples = x.shape[0]
    idx = np.random.permutation(samples)
    x_idx = x[idx]
    y_idx = y[idx]
    for i in range(0, samples, b_size):
        x_batches = x_idx[i:i + b_size]
        y_batches = y_idx[i:i + b_size]
        yield x_batches, y_batches


def one_hot(labels, classes=10):
    return np.eye(classes)[labels]


x_train, y_train, x_t10k, y_t10k = load_mnist()
y_train_one_hot = one_hot(y_train)

neural_network = NeuralNetwork(inp=784, hid=[256, 128, 64], out=10, learn_rate=0.01)

b_size = 64
losses = []

for epoch in range(25):
    loss_of_epoch = 0
    for x_batch, y_batch in batch(x_train, y_train_one_hot, b_size):
        loss = neural_network.train(x_batch, y_batch)
        loss_of_epoch += loss

    print(f"Epoch {epoch + 1}/{25} completed. Total Loss: {loss_of_epoch:.4f}")
    losses.append(loss_of_epoch)

with open("model.pkl", "wb") as file:
    pickle.dump((neural_network.w, neural_network.b), file)