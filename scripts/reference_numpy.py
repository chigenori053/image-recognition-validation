#!/usr/bin/env python3
"""
NumPy reference implementation of the 2-layer MLP (G4 authority).

Architecture and operation order are written to mirror the hand-written
backprop that main.rsn (ReasonScript, mode A') will perform, so that the two
implementations can be compared op-for-op:

    h_pre  = X @ W1
    h      = relu(h_pre)
    logits = h @ W2 + b2
    probs  = softmax(logits, axis=-1)

    d_logits = (probs - Y) / N
    g2       = h.T @ d_logits
    gb2      = sum(d_logits, axis=0)
    d_h      = d_logits @ W2.T
    mask     = (h_pre > 0)
    d_pre    = d_h * mask
    g1       = X.T @ d_pre

    W1 -= lr * g1 ; W2 -= lr * g2 ; b2 -= lr * gb2

Full-batch gradient descent, plain SGD (no momentum), consistent with the
ReasonScript tensor.* primitive set (no autodiff, no optimizers available).
"""
import json

import numpy as np

from common import EPOCHS, LEARNING_RATE, ROOT, load_dataset, load_init_weights

REPORT_PATH = ROOT / "artifacts" / "reference_report.json"


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.sum(y * np.log(probs), axis=1)))


def accuracy(probs: np.ndarray, y_label: np.ndarray) -> float:
    pred = np.argmax(probs, axis=1)
    return float(np.mean(pred == y_label))


def forward(x: np.ndarray, w1: np.ndarray, w2: np.ndarray, b2: np.ndarray):
    h_pre = x @ w1
    h = np.maximum(h_pre, 0.0)
    logits = h @ w2 + b2
    probs = softmax(logits)
    return h_pre, h, logits, probs


def train() -> dict:
    dataset = load_dataset()
    weights = load_init_weights()
    w1, w2, b2 = weights["w1"].copy(), weights["w2"].copy(), weights["b2"].copy()

    x_train = np.array(dataset["train"]["X"], dtype=np.float64)
    y_train = np.array(dataset["train"]["y_onehot"], dtype=np.float64)
    y_train_label = np.array(dataset["train"]["y_label"], dtype=np.int64)
    x_test = np.array(dataset["test"]["X"], dtype=np.float64)
    y_test = np.array(dataset["test"]["y_onehot"], dtype=np.float64)
    y_test_label = np.array(dataset["test"]["y_label"], dtype=np.int64)

    n = x_train.shape[0]
    loss_history = []

    for _epoch in range(EPOCHS):
        h_pre, h, _logits, probs = forward(x_train, w1, w2, b2)
        loss = cross_entropy(probs, y_train)
        loss_history.append(loss)

        d_logits = (probs - y_train) / n
        g2 = h.T @ d_logits
        gb2 = np.sum(d_logits, axis=0, keepdims=True)
        d_h = d_logits @ w2.T
        mask = (h_pre > 0.0).astype(np.float64)
        d_pre = d_h * mask
        g1 = x_train.T @ d_pre

        w1 = w1 - LEARNING_RATE * g1
        w2 = w2 - LEARNING_RATE * g2
        b2 = b2 - LEARNING_RATE * gb2

    _, _, _, final_train_probs = forward(x_train, w1, w2, b2)
    _, _, _, final_test_probs = forward(x_test, w1, w2, b2)

    report = {
        "schema_version": "image-recognition-validation-reference/0.1",
        "config": {"epochs": EPOCHS, "learning_rate": LEARNING_RATE},
        "train_loss_final": cross_entropy(final_train_probs, y_train),
        "train_accuracy_final": accuracy(final_train_probs, y_train_label),
        "test_loss_final": cross_entropy(final_test_probs, y_test),
        "test_accuracy_final": accuracy(final_test_probs, y_test_label),
        "loss_history": loss_history,
        "final_weights": {"w1": w1.tolist(), "w2": w2.tolist(), "b2": b2.tolist()},
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=1) + "\n")
    return report


def main() -> None:
    report = train()
    print(f"epochs={EPOCHS} lr={LEARNING_RATE}")
    print(f"train: loss={report['train_loss_final']:.6f} acc={report['train_accuracy_final']:.4f}")
    print(f"test:  loss={report['test_loss_final']:.6f} acc={report['test_accuracy_final']:.4f}")


if __name__ == "__main__":
    main()
