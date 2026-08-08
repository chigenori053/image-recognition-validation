#!/usr/bin/env python3
"""
N0: export data/dataset.json and data/init_weights.json to canonical
.rstensor files via `reason tensor import`, then verify each with
`reason tensor verify`.

Replaces the v0.1 literal-embedding path (scripts/generate_rsn.py /
generate_mode_a.py, fmt_float() in common.py): train.rsn reads these files
directly with tensor.load instead of carrying data as source literals.
See docs/design.md section 4.3 (D4).

N3 adds CNN_TENSORS (docs/design.md N3) and refactors the per-tensor export
into a reusable export_tensors() function so scripts/cli.py can export to
per-scale directories (docs/design.md N5) without duplicating this logic.
`python3 scripts/export_tensors.py` with no arguments reproduces the
original MLP-only, data/-only behavior exactly.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    load_cnn_init_weights,
    load_init_weights,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

TensorSpec = Callable[[dict, dict], list]

TENSORS: dict[str, TensorSpec] = {
    "x_train": lambda ds, _w: ds["train"]["X"],
    "y_train": lambda ds, _w: ds["train"]["y_onehot"],
    "x_test": lambda ds, _w: ds["test"]["X"],
    "y_test": lambda ds, _w: ds["test"]["y_onehot"],
    "w1_init": lambda _ds, w: w["w1"].tolist(),
    "w2_init": lambda _ds, w: w["w2"].tolist(),
    "b2_init": lambda _ds, w: w["b2"].tolist(),
}

CNN_TENSORS: dict[str, TensorSpec] = {
    "conv_w_init": lambda _ds, w: w["conv_w"].tolist(),
    "conv_b_init": lambda _ds, w: w["conv_b"].tolist(),
    "linear_w_init": lambda _ds, w: w["linear_w"].tolist(),
    "linear_b_init": lambda _ds, w: w["linear_b"].tolist(),
}


def reason_tensor_import(values, target: Path, tmp_dir: Path) -> dict:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=tmp_dir
    ) as handle:
        json.dump({"values": values, "dtype": "f64"}, handle)
        tmp_path = Path(handle.name)
    try:
        proc = subprocess.run(
            [
                "reason", "tensor", "import",
                "--from", "json",
                "--input", str(tmp_path),
                "--output", str(target),
                "--dtype", "f64",
                "--overwrite",
                "--json",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    finally:
        tmp_path.unlink()
    if proc.returncode != 0:
        raise RuntimeError(
            f"reason tensor import failed for {target.name}:\n{proc.stdout}\n{proc.stderr}"
        )
    receipt = json.loads(proc.stdout)
    if not receipt.get("ok"):
        raise RuntimeError(f"reason tensor import reported failure for {target.name}: {receipt}")
    return receipt


def reason_tensor_verify(target: Path) -> dict:
    proc = subprocess.run(
        ["reason", "tensor", "verify", str(target), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"reason tensor verify failed for {target.name}:\n{proc.stdout}\n{proc.stderr}")
    result = json.loads(proc.stdout)
    if not result.get("ok"):
        raise RuntimeError(f"reason tensor verify reported failure for {target.name}: {result}")
    return result


def export_tensors(
    tensor_specs: dict[str, TensorSpec],
    dataset: dict,
    weights: dict,
    out_dir: Path,
    *,
    quiet: bool = False,
) -> dict:
    """Export each named tensor in tensor_specs to <out_dir>/<name>.rstensor,
    verify it, and return a manifest dict. Does not write the manifest to
    disk -- callers decide the filename/location.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, extract in tensor_specs.items():
        values = extract(dataset, weights)
        target = out_dir / f"{name}.rstensor"
        receipt = reason_tensor_import(values, target, out_dir)
        verified = reason_tensor_verify(target)
        manifest[name] = {
            "path": str(target.relative_to(ROOT)) if out_dir.is_relative_to(ROOT) else str(target),
            "shape": verified["shape"],
            "dtype": verified["dtype"],
            "checksum": receipt["checksum"],
            "byte_size": receipt["byte_size"],
        }
        if not quiet:
            print(f"[OK] {name:14s} shape={verified['shape']!s:16s} "
                  f"checksum={receipt['checksum'][:19]}...")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["mlp", "cnn", "all"], default="mlp")
    parser.add_argument("--data-dir", type=Path, default=None, help="source data dir (default: data/)")
    parser.add_argument("--out-dir", type=Path, default=None, help="output dir (default: data/)")
    args = parser.parse_args()

    data_dir = args.data_dir or DATA_DIR
    out_dir = args.out_dir or DATA_DIR

    dataset = None
    manifest: dict = {}
    if args.target in ("mlp", "all"):
        dataset = json.loads((data_dir / "dataset.json").read_text())
        weights = load_init_weights()
        manifest.update(export_tensors(TENSORS, dataset, weights, out_dir))
    if args.target in ("cnn", "all"):
        if dataset is None:
            dataset = json.loads((data_dir / "dataset.json").read_text())
        cnn_weights = load_cnn_init_weights()
        manifest.update(export_tensors(CNN_TENSORS, dataset, cnn_weights, out_dir))

    manifest_name = "tensors_manifest.json" if args.target == "mlp" else f"tensors_manifest_{args.target}.json"
    manifest_path = out_dir / manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"\nWrote {manifest_path}")


if __name__ == "__main__":
    main()
