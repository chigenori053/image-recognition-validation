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

INPUT_DIM = 64
HIDDEN_DIM = 32
NUM_CLASSES = 10
WEIGHT_SEED = 20260806
ROUND_DECIMALS = 6

EPOCHS = 35
LEARNING_RATE = 0.5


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
