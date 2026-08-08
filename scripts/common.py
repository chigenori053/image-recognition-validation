"""Shared, deterministic model configuration for both the NumPy reference
implementation (reference_numpy.py) and the ReasonScript training entry
point (train.rsn, via export_tensors.py). Both consumers must read the
*same* rounded initial weights so that a numeric comparison between the two
is meaningful.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "dataset.json"
INIT_WEIGHTS_PATH = ROOT / "data" / "init_weights.json"
INIT_WEIGHTS_CNN_PATH = ROOT / "data" / "init_weights_cnn.json"

INPUT_DIM = 64
HIDDEN_DIM = 32
NUM_CLASSES = 10
WEIGHT_SEED = 20260806
ROUND_DECIMALS = 6

EPOCHS = 35
LEARNING_RATE = 0.5

# CNN (N3): [N,1,8,8] -> conv2d(8,1,3,3) pad=1 -> relu -> maxpool2d(2,2) ->
# [N,8,4,4] -> reshape [N,128] -> linear(128,10). See docs/design.md N3.
CONV_OUT_CHANNELS = 8
CONV_IN_CHANNELS = 1
CONV_KERNEL = 3
LINEAR_IN_DIM = CONV_OUT_CHANNELS * 4 * 4  # 128, after one 2x2 maxpool on 8x8
WEIGHT_SEED_CNN = 20260808


def load_dataset() -> dict:
    return json.loads(DATASET_PATH.read_text())


def _round(m: np.ndarray) -> np.ndarray:
    return np.round(m, ROUND_DECIMALS)


def generate_init_weights() -> dict[str, np.ndarray]:
    """Deterministically generate He-initialized weights and persist the
    rounded values as the single source of truth. Re-running this is
    idempotent: same seed, same rounding -> byte-identical output.
    """
    rng = np.random.RandomState(WEIGHT_SEED)
    w1 = _round(rng.normal(0.0, np.sqrt(2.0 / INPUT_DIM), size=(INPUT_DIM, HIDDEN_DIM)))
    w2 = _round(rng.normal(0.0, np.sqrt(2.0 / HIDDEN_DIM), size=(HIDDEN_DIM, NUM_CLASSES)))
    b2 = np.zeros((1, NUM_CLASSES), dtype=np.float64)

    payload = {
        "schema_version": "image-recognition-validation-init-weights/0.1",
        "seed": WEIGHT_SEED,
        "round_decimals": ROUND_DECIMALS,
        "shapes": {"w1": list(w1.shape), "w2": list(w2.shape), "b2": list(b2.shape)},
        "w1": w1.tolist(),
        "w2": w2.tolist(),
        "b2": b2.tolist(),
    }
    INIT_WEIGHTS_PATH.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    digest = hashlib.sha256(INIT_WEIGHTS_PATH.read_bytes()).hexdigest()
    (ROOT / "data" / "init_weights.sha256").write_text(f"{digest}  init_weights.json\n")
    return {"w1": w1, "w2": w2, "b2": b2}


def load_init_weights() -> dict[str, np.ndarray]:
    if not INIT_WEIGHTS_PATH.exists():
        return generate_init_weights()
    payload = json.loads(INIT_WEIGHTS_PATH.read_text())
    return {
        "w1": np.array(payload["w1"], dtype=np.float64),
        "w2": np.array(payload["w2"], dtype=np.float64),
        "b2": np.array(payload["b2"], dtype=np.float64),
    }


def generate_cnn_init_weights() -> dict[str, np.ndarray]:
    """Deterministic He-initialized CNN weights (docs/design.md N3), persisted
    the same way as generate_init_weights() -- separate file, separate seed,
    does not touch the MLP's init_weights.json.
    """
    rng = np.random.RandomState(WEIGHT_SEED_CNN)
    conv_fan_in = CONV_IN_CHANNELS * CONV_KERNEL * CONV_KERNEL
    conv_w = _round(rng.normal(
        0.0, np.sqrt(2.0 / conv_fan_in),
        size=(CONV_OUT_CHANNELS, CONV_IN_CHANNELS, CONV_KERNEL, CONV_KERNEL),
    ))
    conv_b = np.zeros((CONV_OUT_CHANNELS,), dtype=np.float64)
    linear_w = _round(rng.normal(0.0, np.sqrt(2.0 / LINEAR_IN_DIM), size=(LINEAR_IN_DIM, NUM_CLASSES)))
    linear_b = np.zeros((NUM_CLASSES,), dtype=np.float64)

    payload = {
        "schema_version": "image-recognition-validation-init-weights-cnn/0.1",
        "seed": WEIGHT_SEED_CNN,
        "round_decimals": ROUND_DECIMALS,
        "shapes": {
            "conv_w": list(conv_w.shape), "conv_b": list(conv_b.shape),
            "linear_w": list(linear_w.shape), "linear_b": list(linear_b.shape),
        },
        "conv_w": conv_w.tolist(),
        "conv_b": conv_b.tolist(),
        "linear_w": linear_w.tolist(),
        "linear_b": linear_b.tolist(),
    }
    INIT_WEIGHTS_CNN_PATH.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    digest = hashlib.sha256(INIT_WEIGHTS_CNN_PATH.read_bytes()).hexdigest()
    (ROOT / "data" / "init_weights_cnn.sha256").write_text(f"{digest}  init_weights_cnn.json\n")
    return {"conv_w": conv_w, "conv_b": conv_b, "linear_w": linear_w, "linear_b": linear_b}


def load_cnn_init_weights() -> dict[str, np.ndarray]:
    if not INIT_WEIGHTS_CNN_PATH.exists():
        return generate_cnn_init_weights()
    payload = json.loads(INIT_WEIGHTS_CNN_PATH.read_text())
    return {
        "conv_w": np.array(payload["conv_w"], dtype=np.float64),
        "conv_b": np.array(payload["conv_b"], dtype=np.float64),
        "linear_w": np.array(payload["linear_w"], dtype=np.float64),
        "linear_b": np.array(payload["linear_b"], dtype=np.float64),
    }
