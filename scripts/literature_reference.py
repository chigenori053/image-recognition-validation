#!/usr/bin/env python3
"""
N5 (docs/design.md): literature figures for `cli.py report --include-literature`
context rows. Researched via WebSearch during N5 planning -- each entry
carries its source so the comparison stays honest about provenance.

None of these are apples-to-apples with this project's sweep results: the
sklearn entry shares this project's 8x8 resolution but is a different
(real, not self-generated) dataset; the MNIST/LeNet-5 entries differ in
both resolution (28x28) and dataset. Report these as context, not
equivalence -- docs/design.md N5 and the user's own framing ("distinct
comparison, not requiring an external dataset download") both explain why.
"""

LITERATURE: list[dict] = [
    {
        "label": "sklearn digits + MLPClassifier(100)",
        "resolution": "8x8 (same as this project)",
        "dataset": "sklearn.datasets.load_digits (real handwritten digits, 1797 samples)",
        "model": "MLPClassifier(hidden_layer_sizes=(100,))",
        "epochs": None,
        "train_samples": 1797,
        "accuracy": "train ~99.3%, test ~95.9%",
        "source": "https://thedatafrog.com/en/articles/handwritten-digit-recognition-scikit-learn/",
    },
    {
        "label": "MNIST 2x512 MLP baseline",
        "resolution": "28x28 (this project is 8x8 -- not comparable pixel-for-pixel)",
        "dataset": "MNIST (real handwritten digits, 60,000 train / 10,000 test)",
        "model": "2 hidden layers x 512 units, batch=128, lr=0.05 decayed x0.1 every 20 epochs",
        "epochs": 60,
        "train_samples": 60000,
        "accuracy": "high-90s%; simple kNN baseline ~97%",
        "source": "https://www.makariev.com/blog/exploring-the-classic-MNIST-Benchmark-for-machine-learning-models/",
    },
    {
        "label": "LeNet-5 (original paper) on MNIST",
        "resolution": "28x28 (this project is 8x8 -- not comparable pixel-for-pixel)",
        "dataset": "MNIST",
        "model": "LeNet-5 CNN",
        "epochs": "~10-12 per original paper spec; reimplementations range 5-200 depending on target quality",
        "train_samples": 60000,
        "accuracy": "~99%",
        "source": "https://hackmd.io/@machine-learning/S1WvJyqmI (and other LeNet-5 summaries)",
    },
]


def render_rows() -> list[str]:
    lines = ["", "Literature reference (context only -- see caveats in scripts/literature_reference.py):"]
    for entry in LITERATURE:
        lines.append(f"  - {entry['label']}")
        lines.append(f"      resolution={entry['resolution']}")
        lines.append(f"      dataset={entry['dataset']}")
        lines.append(f"      model={entry['model']}  epochs={entry['epochs']}  train_samples={entry['train_samples']}")
        lines.append(f"      accuracy={entry['accuracy']}")
        lines.append(f"      source={entry['source']}")
    return lines


if __name__ == "__main__":
    print("\n".join(render_rows()))
