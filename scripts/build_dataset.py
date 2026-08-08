#!/usr/bin/env python3
"""
Generate the self-contained 8x8 digit dataset used by this validation project.

Deterministic: fixed seed, fixed draw order, rounded floats -> two runs of this
script produce byte-identical data/dataset.json (verified by dataset.sha256).

Source of truth for the glyph shapes is data/glyphs.json (hand-authored).
No external dataset or network access is used.

N5 (docs/design.md): build_dataset() is parameterized so scripts/cli.py can
generate scale-swept datasets into per-scale directories without touching
the canonical data/. `python3 scripts/build_dataset.py` with no arguments
reproduces the original fixed-scale, data/-only behavior exactly (same
TRAIN_PER_CLASS/TEST_PER_CLASS/SEED/NOISE_SIGMA module defaults as before).
"""
import argparse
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
    glyphs: dict[int, np.ndarray], rng: np.random.RandomState, per_class: int, *, noise_sigma: float
) -> tuple[list[list[float]], list[int]]:
    samples: list[list[float]] = []
    labels: list[int] = []
    for digit in CLASSES:
        base = glyphs[digit]
        for _ in range(per_class):
            noise = rng.normal(0.0, noise_sigma, size=(GRID, GRID))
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


def build_dataset(
    *,
    seed: int = SEED,
    noise_sigma: float = NOISE_SIGMA,
    train_per_class: int = TRAIN_PER_CLASS,
    test_per_class: int = TEST_PER_CLASS,
    grid: int = GRID,
    out_dir: Path = ROOT / "data",
    write_png: bool = True,
) -> dict:
    """Generate a dataset dict and write it (plus its .sha256, plus PNGs
    unless write_png=False) to out_dir. grid must equal GRID (8) -- the
    glyph templates are fixed 8x8 bitmaps; changing resolution would require
    re-authoring data/glyphs.json, which is out of scope here (docs/design.md
    N5 keeps resolution fixed and varies sample count / epochs only, per
    the user's explicit choice).
    """
    if grid != GRID:
        raise ValueError(f"grid={grid} unsupported: data/glyphs.json templates are fixed at {GRID}x{GRID}")

    glyphs = load_glyphs()
    rng = np.random.RandomState(seed)

    x_train, y_train = generate_split(glyphs, rng, train_per_class, noise_sigma=noise_sigma)
    x_test, y_test = generate_split(glyphs, rng, test_per_class, noise_sigma=noise_sigma)

    png_dir = out_dir / "png"
    png_provenance = []
    if write_png:
        if png_dir.exists():
            for f in png_dir.glob("*.png"):
                f.unlink()
        for split_name, xs, ys in (("train", x_train, y_train), ("test", x_test, y_test)):
            counters = {d: 0 for d in CLASSES}
            for flat, label in zip(xs, ys):
                idx = counters[label]
                counters[label] += 1
                fname = f"{split_name}_{label}_{idx:03d}.png"
                digest = save_png(flat, png_dir / fname)
                png_provenance.append({"file": f"png/{fname}", "sha256": digest, "label": label, "split": split_name})

    dataset = {
        "schema_version": "image-recognition-validation-dataset/0.1",
        "generation": {
            "seed": seed,
            "noise_sigma": noise_sigma,
            "train_per_class": train_per_class,
            "test_per_class": test_per_class,
            "grid_size": grid,
            "source": "data/glyphs.json (hand-authored templates)",
        },
        "classes": CLASSES,
        "dim": grid * grid,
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

    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "dataset.json"
    dataset_path.write_text(json.dumps(dataset, indent=1, sort_keys=True) + "\n")
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    (out_dir / "dataset.sha256").write_text(f"{digest}  dataset.json\n")

    print(f"train: {len(x_train)} samples, test: {len(x_test)} samples, dim={grid * grid}")
    print(f"dataset.json sha256: {digest}")
    print(f"png files: {len(png_provenance)}")

    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--noise-sigma", type=float, default=NOISE_SIGMA)
    parser.add_argument("--train-per-class", type=int, default=TRAIN_PER_CLASS)
    parser.add_argument("--test-per-class", type=int, default=TEST_PER_CLASS)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--no-png", action="store_true", help="skip PNG export (impractical at large N)")
    args = parser.parse_args()

    build_dataset(
        seed=args.seed,
        noise_sigma=args.noise_sigma,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        out_dir=args.out_dir,
        write_png=not args.no_png,
    )


if __name__ == "__main__":
    main()
