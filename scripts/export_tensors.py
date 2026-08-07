#!/usr/bin/env python3
"""
N0: export data/dataset.json and data/init_weights.json to canonical
.rstensor files via `reason tensor import`, then verify each with
`reason tensor verify`.

Replaces the v0.1 literal-embedding path (scripts/generate_rsn.py /
generate_mode_a.py, fmt_float() in common.py): train.rsn reads these files
directly with tensor.load instead of carrying data as source literals.
See docs/design.md section 4.3 (D4).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_dataset, load_init_weights  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

TENSORS = {
    "x_train": lambda ds, _w: ds["train"]["X"],
    "y_train": lambda ds, _w: ds["train"]["y_onehot"],
    "x_test": lambda ds, _w: ds["test"]["X"],
    "y_test": lambda ds, _w: ds["test"]["y_onehot"],
    "w1_init": lambda _ds, w: w["w1"].tolist(),
    "w2_init": lambda _ds, w: w["w2"].tolist(),
    "b2_init": lambda _ds, w: w["b2"].tolist(),
}


def reason_tensor_import(values, target: Path) -> dict:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=DATA_DIR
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


def main() -> None:
    dataset = load_dataset()
    weights = load_init_weights()

    manifest = {}
    for name, extract in TENSORS.items():
        values = extract(dataset, weights)
        target = DATA_DIR / f"{name}.rstensor"
        receipt = reason_tensor_import(values, target)
        verified = reason_tensor_verify(target)
        manifest[name] = {
            "path": f"data/{name}.rstensor",
            "shape": verified["shape"],
            "dtype": verified["dtype"],
            "checksum": receipt["checksum"],
            "byte_size": receipt["byte_size"],
        }
        print(f"[OK] {name:10s} shape={verified['shape']!s:16s} "
              f"checksum={receipt['checksum'][:19]}...")

    manifest_path = DATA_DIR / "tensors_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"\nWrote {manifest_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
