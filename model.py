import numpy as np
import pickle


class NeuralNetwork:
    def __init__(self, inp, hid, out, learn_rate):
        self.inp = inp
        self.hid = hid
        self.out = out
        self.learn_rate = learn_rate
        self.w = self.weights()
        self.b = self.biases()

    def weights(self):
        layer = [self.inp] + self.hid + [self.out]
        w = []
        for i in range(len(layer) - 1):
            w.append(np.random.randn(layer[i], layer[i + 1]) * np.sqrt(2 / layer[i]))
        return w

    def biases(self):
        layer = [self.inp] + self.hid + [self.out]
        b = []
        for i in layer[1:]:
            b.append(np.zeros((1, i)))
        return b

    @staticmethod
    def softmax(x):
        x = x - np.max(x, axis=1, keepdims=True)
        x_exp = np.exp(x)
        return x_exp / np.sum(x_exp, axis=1, keepdims=True)

    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def der_relu(x):
        return (x > 0).astype(float)

    def f_prop(self, y):
        self.activate = [y]
        self.x_values = []

        for M, b in zip(self.w, self.b):
            x = self.activate[-1] @ M + b
            self.x_values.append(x)
            if len(self.activate) < len(self.w):
                self.activate.append(self.relu(x))
            else:
                self.activate.append(self.softmax(x))

        return self.activate[-1]

    def train(self, x_batch, y_batch):
        y_predictions = self.f_prop(x_batch)
        x_shape = x_batch.shape[0]
        loss = -np.sum(y_batch * np.log(y_predictions + 1e-8)) / x_shape

        dy = []
        dx = []
        for y in self.w:
            dy.append(np.zeros_like(y))
        for x in self.b:
            dx.append(np.zeros_like(x))
        dz = y_predictions - y_batch
        dy[-1] = self.activate[-2].T @ dz / x_shape
        dx[-1] = np.sum(dz, axis=0, keepdims=True) / x_shape

        for i in range(len(self.w) - 2, -1, -1):
            dz = dz @ self.w[i + 1].T * self.der_relu(self.x_values[i])
            dy[i] = self.activate[i].T @ dz / x_shape
            dx[i] = np.sum(dz, axis=0, keepdims=True) / x_shape

        for i in range(len(self.w)):
            self.w[i] -= self.learn_rate * dy[i]
            self.b[i] -= self.learn_rate * dx[i]

        return loss

    def save_w(self, name="model.pkl"):
        with open(name, "wb") as file:
            pickle.dump({"Weights": self.w, "Biases": self.b}, file)