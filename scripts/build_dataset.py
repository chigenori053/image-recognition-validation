#!/usr/bin/env python3
"""
Generate the self-contained 8x8 digit dataset used by this validation project.

Deterministic: fixed seed, fixed draw order, rounded floats -> two runs of this
script produce byte-identical data/dataset.json (verified by dataset.sha256).

Source of truth for the glyph shapes is data/glyphs.json (hand-authored).
No external dataset or network access is used.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
GLYPHS_PATH = ROOT / "data" / "glyphs.json"
DATASET_PATH = ROOT / "data" / "dataset.json"
SHA256_PATH = ROOT / "data" / "dataset.sha256"
PNG_DIR = ROOT / "data" / "png"

SEED = 20260805
NOISE_SIGMA = 0.15
TRAIN_PER_CLASS = 20
TEST_PER_CLASS = 6
GRID = 8
DIM = GRID * GRID
CLASSES = list(range(10))
PNG_UPSCALE = 8


def load_glyphs() -> dict[int, np.ndarray]:
    raw = json.loads(GLYPHS_PATH.read_text())["glyphs"]
    glyphs = {}
    for digit_str, rows in raw.items():
        digit = int(digit_str)
        assert len(rows) == GRID, f"digit {digit}: expected {GRID} rows"
        arr = np.zeros((GRID, GRID), dtype=np.float64)
        for r, row in enumerate(rows):
            assert len(row) == GRID, f"digit {digit} row {r}: expected {GRID} cols"
            for c, ch in enumerate(row):
                arr[r, c] = 1.0 if ch == "#" else 0.0
        glyphs[digit] = arr
    return glyphs


def one_hot(label: int, num_classes: int = 10) -> list[float]:
    return [1.0 if i == label else 0.0 for i in range(num_classes)]


def generate_split(
    glyphs: dict[int, np.ndarray], rng: np.random.RandomState, per_class: int
) -> tuple[list[list[float]], list[int]]:
    samples: list[list[float]] = []
    labels: list[int] = []
    for digit in CLASSES:
        base = glyphs[digit]
        for _ in range(per_class):
            noise = rng.normal(0.0, NOISE_SIGMA, size=(GRID, GRID))
            noisy = np.clip(base + noise, 0.0, 1.0)
            flat = [round(float(v), 4) for v in noisy.flatten().tolist()]
            samples.append(flat)
            labels.append(digit)
    return samples, labels


def save_png(flat: list[float], path: Path) -> str:
    arr = (np.array(flat).reshape(GRID, GRID) * 255.0).round().astype(np.uint8)
    img = Image.fromarray(arr, mode="L").resize(
        (GRID * PNG_UPSCALE, GRID * PNG_UPSCALE), Image.Resampling.NEAREST
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    glyphs = load_glyphs()
    rng = np.random.RandomState(SEED)

    x_train, y_train = generate_split(glyphs, rng, TRAIN_PER_CLASS)
    x_test, y_test = generate_split(glyphs, rng, TEST_PER_CLASS)

    if PNG_DIR.exists():
        for f in PNG_DIR.glob("*.png"):
            f.unlink()

    png_provenance = []
    for split_name, xs, ys in (("train", x_train, y_train), ("test", x_test, y_test)):
        counters = {d: 0 for d in CLASSES}
        for flat, label in zip(xs, ys):
            idx = counters[label]
            counters[label] += 1
            fname = f"{split_name}_{label}_{idx:03d}.png"
            digest = save_png(flat, PNG_DIR / fname)
            png_provenance.append({"file": f"png/{fname}", "sha256": digest, "label": label, "split": split_name})

    dataset = {
        "schema_version": "image-recognition-validation-dataset/0.1",
        "generation": {
            "seed": SEED,
            "noise_sigma": NOISE_SIGMA,
            "train_per_class": TRAIN_PER_CLASS,
            "test_per_class": TEST_PER_CLASS,
            "grid_size": GRID,
            "source": "data/glyphs.json (hand-authored templates)",
        },
        "classes": CLASSES,
        "dim": DIM,
        "train": {
            "count": len(x_train),
            "X": x_train,
            "y_label": y_train,
            "y_onehot": [one_hot(label) for label in y_train],
        },
        "test": {
            "count": len(x_test),
            "X": x_test,
            "y_label": y_test,
            "y_onehot": [one_hot(label) for label in y_test],
        },
        "png_provenance": png_provenance,
    }

    DATASET_PATH.write_text(json.dumps(dataset, indent=1, sort_keys=True) + "\n")
    digest = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    SHA256_PATH.write_text(f"{digest}  dataset.json\n")

    print(f"train: {len(x_train)} samples, test: {len(x_test)} samples, dim={DIM}")
    print(f"dataset.json sha256: {digest}")
    print(f"png files: {len(png_provenance)}")


if __name__ == "__main__":
    main()
