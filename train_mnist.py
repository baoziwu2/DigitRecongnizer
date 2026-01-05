import numpy as np
from torchvision.datasets import MNIST

def one_hot(y, num_classes=10):
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out

def softmax(logits):
    # logits: (N, C)
    z = logits - np.max(logits, axis=1, keepdims=True)  # stability
    exp = np.exp(z)
    return exp / np.sum(exp, axis=1, keepdims=True)

def cross_entropy(probs, y_onehot):
    # mean CE
    eps = 1e-12
    return -np.mean(np.sum(y_onehot * np.log(probs + eps), axis=1))

def accuracy(logits, y):
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)

class MLP:
    def __init__(self, in_dim=784, hidden=128, out_dim=10, seed=42):
        rng = np.random.default_rng(seed)
        # He init for ReLU
        self.W1 = (rng.standard_normal((in_dim, hidden)).astype(np.float32) * np.sqrt(2.0 / in_dim))
        self.b1 = np.zeros((1, hidden), dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden, out_dim)).astype(np.float32) * np.sqrt(2.0 / hidden))
        self.b2 = np.zeros((1, out_dim), dtype=np.float32)

        # Adam states
        self.m = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.t = 0

    def params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, x):
        # x: (N, 784)
        z1 = x @ self.W1 + self.b1        # (N, H)
        a1 = np.maximum(0, z1)            # ReLU
        z2 = a1 @ self.W2 + self.b2       # (N, 10)
        cache = (x, z1, a1, z2)
        return z2, cache

    def backward(self, cache, probs, y_onehot):
        x, z1, a1, z2 = cache
        N = x.shape[0]

        # dL/dz2 = (probs - y)/N  (softmax + cross-entropy)
        dz2 = (probs - y_onehot) / N                     # (N, 10)
        dW2 = a1.T @ dz2                                 # (H, 10)
        db2 = np.sum(dz2, axis=0, keepdims=True)         # (1, 10)

        da1 = dz2 @ self.W2.T                            # (N, H)
        dz1 = da1 * (z1 > 0)                             # ReLU grad
        dW1 = x.T @ dz1                                  # (784, H)
        db1 = np.sum(dz1, axis=0, keepdims=True)         # (1, H)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        return grads

    def adam_step(self, grads, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.t += 1
        for k, p in self.params().items():
            g = grads[k].astype(np.float32)
            if weight_decay != 0.0 and k.startswith("W"):
                g = g + weight_decay * p

            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g * g)

            m_hat = self.m[k] / (1 - beta1 ** self.t)
            v_hat = self.v[k] / (1 - beta2 ** self.t)

            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def save(self, path="mnist_mlp.npz"):
        np.savez(path, **self.params())

    @staticmethod
    def load(path="mnist_mlp.npz"):
        data = np.load(path)
        model = MLP()
        model.W1 = data["W1"]; model.b1 = data["b1"]
        model.W2 = data["W2"]; model.b2 = data["b2"]
        # reset adam states
        model.m = {k: np.zeros_like(v) for k, v in model.params().items()}
        model.v = {k: np.zeros_like(v) for k, v in model.params().items()}
        model.t = 0
        return model

# ---------- data ----------
def load_mnist_numpy():
    train = MNIST(root="./data", train=True, download=True)
    test = MNIST(root="./data", train=False, download=True)

    X_train = np.array(train.data, dtype=np.float32) / 255.0   # (60000, 28, 28)
    y_train = np.array(train.targets, dtype=np.int64)

    X_test = np.array(test.data, dtype=np.float32) / 255.0     # (10000, 28, 28)
    y_test = np.array(test.targets, dtype=np.int64)

    # flatten -> (N, 784)
    X_train = X_train.reshape(-1, 784)
    X_test = X_test.reshape(-1, 784)

    X_train = (X_train - 0.1307) / 0.3081
    X_test  = (X_test  - 0.1307) / 0.3081

    return X_train, y_train, X_test, y_test

def iterate_minibatches(X, y, batch_size=128, shuffle=True, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(X.shape[0])
    if shuffle:
        rng.shuffle(idx)
    for start in range(0, X.shape[0], batch_size):
        batch_idx = idx[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]

# train
def main():
    X_train, y_train, X_test, y_test = load_mnist_numpy()
    model = MLP(in_dim=784, hidden=128, out_dim=10)

    epochs = 6
    lr = 1e-3
    batch_size = 128

    for ep in range(1, epochs + 1):
        # train
        losses = []
        for Xb, yb in iterate_minibatches(X_train, y_train, batch_size=batch_size, shuffle=True, seed=ep):
            yoh = one_hot(yb, 10)
            logits, cache = model.forward(Xb)
            probs = softmax(logits)
            loss = cross_entropy(probs, yoh)
            grads = model.backward(cache, probs, yoh)
            model.adam_step(grads, lr=lr, weight_decay=1e-4)
            losses.append(loss)

        # eval
        test_logits, _ = model.forward(X_test)
        test_acc = accuracy(test_logits, y_test)

        print(f"Epoch {ep} | train_loss={float(np.mean(losses)):.4f} | test_acc={float(test_acc):.4f}")

    model.save("mnist_mlp.npz")
    print("Saved -> mnist_mlp.npz")

if __name__ == "__main__":
    main()
