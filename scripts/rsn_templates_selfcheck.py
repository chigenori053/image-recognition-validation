#!/usr/bin/env python3
"""
N5: verifies scripts/rsn_templates.py's mlp_template() reproduces train.rsn's
Train calculation, at train.rsn's own hyperparameters (35 epochs, full
batch, lr=0.5, 200 train samples), to the same 1e-9 relative-error tolerance
scripts/validate.py uses elsewhere. This is a behavioral check (does the
generated program compute the same thing), not a source-text diff --
train.rsn is hand-written/commented, the template's output is not, so they
are never expected to match character-for-character.

Generated .rsn files must live flat at the repo root (docs/design.md N5):
tensor.load/save paths resolve relative to the .rsn file's own directory,
and ".." is rejected (TIO-002) with no escape hatch, so a nested generated
file could never reach data/.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rsn_templates import mlp_template  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GENERATED_PATH = ROOT / "_sweep_generated.rsn"
REFERENCE_RUN_PATH = ROOT / "artifacts" / "run-n" / "runtime_result.json"
REL_TOL = 1e-9


def rel_error(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / denom


def main() -> int:
    reference = json.loads(REFERENCE_RUN_PATH.read_text())
    reference_train = reference["runtime_result"]["calculations"]["Train"]

    source = mlp_template(
        epochs=35, batch_size=None, learning_rate=0.5, n_train=200,
        data_dir="data", init_dir="data",
        artifacts_dir="artifacts/experiments/selfcheck",
        module_name="SelfCheckMLP",
    )
    GENERATED_PATH.write_text(source)
    try:
        proc = subprocess.run(
            ["reason", "run", str(GENERATED_PATH.relative_to(ROOT)), "--json", "--allow-read", "--allow-write"],
            cwd=ROOT, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(f"FAIL: generated run failed:\n{proc.stdout}\n{proc.stderr}")
            return 1
        generated = json.loads(proc.stdout)
        if not generated.get("ok"):
            print(f"FAIL: generated run ok=false: {generated.get('diagnostics')}")
            return 1
        generated_train = generated["runtime_result"]["calculations"]["Train"]
    finally:
        GENERATED_PATH.unlink(missing_ok=True)

    errors = [rel_error(a, b) for a, b in zip(reference_train, generated_train)]
    worst = max(errors)
    passed = worst < REL_TOL
    print(f"train.rsn Train:      {reference_train}")
    print(f"mlp_template() Train: {generated_train}")
    print(f"max relative error: {worst:.3e} (tolerance < {REL_TOL:.0e})")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
