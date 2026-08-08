#!/usr/bin/env python3
"""
N3: NumPy forward-pass-only reference for the CNN's BaselineAccuracy
calculation (train_cnn.rsn). Forward-only by design (docs/design.md N3):
a full backward-pass NumPy CNN reference was judged not worth the effort
here -- FiniteDifferenceGradientCheck in train_cnn.rsn already validates
tensor.grad's conv2d/max_pool2d backward path, so this file only needs to
catch forward-pass wiring bugs (transposed conv_w axes, wrong reshape order
between [N,8,4,4] and [N,128], etc.) that a gradient check alone cannot see.
"""
import json

import numpy as np

from common import CONV_KERNEL, load_cnn_init_weights, load_dataset
from reference_numpy import accuracy, softmax

REPORT_PATH_KEY = "baseline_test_accuracy"


def conv2d_same(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x: [N,1,H,W], w: [O,1,kh,kw] (OIHW), b: [O]. stride=1, padding=kh//2
    (matches train_cnn.rsn's conv2d(..., stride=[1,1], padding=[1,1], ...))."""
    n, _, h, wid = x.shape
    out_c = w.shape[0]
    pad = CONV_KERNEL // 2
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((n, out_c, h, wid), dtype=np.float64)
    for i in range(h):
        for j in range(wid):
            patch = padded[:, :, i:i + CONV_KERNEL, j:j + CONV_KERNEL]  # [N,1,kh,kw]
            out[:, :, i, j] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


def max_pool2d_2x2(x: np.ndarray) -> np.ndarray:
    """x: [N,C,H,W] with H,W even. kernel=stride=2, no padding."""
    n, c, h, w = x.shape
    reshaped = x.reshape(n, c, h // 2, 2, w // 2, 2)
    return reshaped.max(axis=(3, 5))


def forward(x_flat: np.ndarray, weights: dict) -> np.ndarray:
    x = x_flat.reshape(-1, 1, 8, 8)
    conv_out = conv2d_same(x, weights["conv_w"], weights["conv_b"])
    relu_out = np.maximum(conv_out, 0.0)
    pooled = max_pool2d_2x2(relu_out)
    flat = pooled.reshape(pooled.shape[0], -1)
    logits = flat @ weights["linear_w"] + weights["linear_b"]
    return softmax(logits)


def main() -> dict:
    dataset = load_dataset()
    weights = load_cnn_init_weights()
    x_test = np.array(dataset["test"]["X"], dtype=np.float64)
    y_test_label = np.array(dataset["test"]["y_label"], dtype=np.int64)
    probs = forward(x_test, weights)
    acc = accuracy(probs, y_test_label)
    report = {"schema_version": "image-recognition-validation-reference-cnn/0.1", REPORT_PATH_KEY: acc}
    print(f"CNN baseline (untrained) test accuracy: {acc:.6f}")
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    main()
