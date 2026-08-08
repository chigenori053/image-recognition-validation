#!/usr/bin/env python3
"""
Run every N0-N1 acceptance gate from docs/design.md section 6 and print a
pass/fail summary. Exits non-zero if any gate fails.

Gates:
  P0  dataset.json is byte-identical across two generations (determinism)
  P0  NumPy reference test accuracy >= 0.90
  N0  every exported .rstensor passes `reason tensor verify`
  N1  train.rsn: reason run ok=true, zero diagnostics
  N1  GradientParityCheck: autograd vs. hand-derived backprop gradient,
      max abs diff < 1e-15 (docs/design.md section 2 C4 / section 6)
  N1  Train vs NumPy reference: train_loss/test_loss relative error < 1e-9
  N1  Train vs NumPy reference: train_accuracy/test_accuracy match exactly
  N1  Train test accuracy matches the frozen 0.5.4.4 baseline
      (artifacts/baseline-0.5.4.4/run-aprime/runtime_result.json)
  N2  TrainMinibatch (random_permutation-shuffled minibatch SGD) test
      accuracy >= 0.85
  N2  CheckpointReplay (loads TrainMinibatch's saved .rstensor checkpoint
      fresh, no shared in-memory state) matches TrainMinibatch's own
      test_accuracy exactly -- the save/load round trip is faithful
  N2  train.rsn: two live `reason run` invocations produce bit-identical
      `calculations` (minibatch shuffling included)
  N3  train_cnn.rsn: reason run ok=true, zero diagnostics
  N3  BaselineAccuracy vs NumPy forward-only CNN reference: relative
      error < 1e-9 (catches forward-pass wiring bugs; see
      scripts/reference_numpy_cnn.py)
  N3  FiniteDifferenceGradientCheck: each of conv_w/conv_b/linear_w/
      linear_b's probed element, numeric vs analytic gradient, relative
      error < 2e-2 (finite-difference precision, not the 1e-15
      analytic-vs-analytic precision N1 uses -- see train_cnn.rsn's
      comment on the conv_b/ReLU-kink finding)
  N3  Train (CNN): test accuracy >= 0.85, improves over untrained baseline
"""
import contextlib
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
from reference_numpy_cnn import main as cnn_reference_main  # noqa: E402

DATASET_PATH = ROOT / "data" / "dataset.json"
TENSORS_MANIFEST_PATH = ROOT / "data" / "tensors_manifest.json"
REFERENCE_REPORT_PATH = ROOT / "artifacts" / "reference_report.json"
RUN_N_PATH = ROOT / "artifacts" / "run-n" / "runtime_result.json"
RUN_N_CNN_PATH = ROOT / "artifacts" / "run-n-cnn" / "runtime_result.json"
BASELINE_APRIME_PATH = ROOT / "artifacts" / "baseline-0.5.4.4" / "run-aprime" / "runtime_result.json"

REL_TOL = 1e-9
GRADIENT_PARITY_TOL = 1e-15
FINITE_DIFFERENCE_TOL = 2e-2
BASELINE_IMPROVEMENT_MIN = 0.5  # trained accuracy must exceed baseline by at least this much
REFERENCE_TEST_ACC_MIN = 0.90
MINIBATCH_TEST_ACC_MIN = 0.85
CNN_TEST_ACC_MIN = 0.85

results: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str) -> None:
    results.append((name, passed, detail))


def rel_error(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / denom


def gate_dataset_determinism() -> None:
    before = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dataset.py")], check=True, cwd=ROOT, capture_output=True)
    after = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    check("P0 dataset determinism", before == after, f"sha256 before={before[:12]} after={after[:12]}")


def gate_reference_accuracy() -> dict:
    report = json.loads(REFERENCE_REPORT_PATH.read_text())
    acc = report["test_accuracy_final"]
    check(
        "P0 NumPy reference test accuracy >= 0.90",
        acc >= REFERENCE_TEST_ACC_MIN,
        f"test_accuracy={acc:.4f}",
    )
    return report


def gate_tensor_exports() -> None:
    if not TENSORS_MANIFEST_PATH.exists():
        check("N0 .rstensor exports verified", False, "data/tensors_manifest.json missing; run scripts/export_tensors.py")
        return
    manifest = json.loads(TENSORS_MANIFEST_PATH.read_text())
    failures = []
    for name, entry in manifest.items():
        proc = subprocess.run(
            ["reason", "tensor", "verify", str(ROOT / entry["path"]), "--json"],
            cwd=ROOT, capture_output=True, text=True,
        )
        ok = proc.returncode == 0 and json.loads(proc.stdout or "{}").get("ok") is True
        if not ok:
            failures.append(name)
    check("N0 .rstensor exports verified", not failures, f"{len(manifest)} tensors, failed={failures or 'none'}")


def gate_train_run(reference: dict) -> dict:
    data = json.loads(RUN_N_PATH.read_text())
    ok = data.get("ok") is True
    codes = [d.get("code") for d in data.get("diagnostics", [])]
    calcs = data.get("runtime_result", {}).get("calculations", {}) or {}

    check("N1 train.rsn: reason run ok=true", ok, f"ok={ok} diagnostics={codes}")
    check("N1 train.rsn: zero diagnostics", len(codes) == 0, f"diagnostics={codes}")

    parity = calcs.get("GradientParityCheck")
    if parity is not None:
        max_diff = max(parity)
        check(
            f"N1 GradientParityCheck: autograd vs manual backprop < {GRADIENT_PARITY_TOL:.0e}",
            max_diff < GRADIENT_PARITY_TOL,
            f"[dW1, dW2, db2] max abs diff={parity} -> {max_diff:.3e}",
        )
    else:
        check("N1 GradientParityCheck: autograd vs manual backprop", False, f"missing calculation: {calcs}")

    train_metrics = calcs.get("Train")
    if train_metrics is not None and len(train_metrics) == 4:
        train_loss, train_accuracy, test_loss, test_accuracy = train_metrics
        train_loss_err = rel_error(train_loss, reference["train_loss_final"])
        test_loss_err = rel_error(test_loss, reference["test_loss_final"])
        check(
            f"N1 Train vs NumPy: train_loss relative error < {REL_TOL:.0e}",
            train_loss_err < REL_TOL,
            f"rsn={train_loss!r} numpy={reference['train_loss_final']!r} rel_err={train_loss_err:.2e}",
        )
        check(
            f"N1 Train vs NumPy: test_loss relative error < {REL_TOL:.0e}",
            test_loss_err < REL_TOL,
            f"rsn={test_loss!r} numpy={reference['test_loss_final']!r} rel_err={test_loss_err:.2e}",
        )
        check(
            "N1 Train vs NumPy: train_accuracy matches",
            train_accuracy == reference["train_accuracy_final"],
            f"rsn={train_accuracy} numpy={reference['train_accuracy_final']}",
        )
        check(
            "N1 Train vs NumPy: test_accuracy matches",
            test_accuracy == reference["test_accuracy_final"],
            f"rsn={test_accuracy} numpy={reference['test_accuracy_final']}",
        )

        if BASELINE_APRIME_PATH.exists():
            baseline = json.loads(BASELINE_APRIME_PATH.read_text())
            baseline_acc = baseline.get("runtime_result", {}).get("calculations", {}).get("TrainAndEvaluate")
            check(
                "N1 Train test_accuracy matches frozen 0.5.4.4 baseline",
                baseline_acc is not None and test_accuracy == baseline_acc,
                f"rsn(N1)={test_accuracy} baseline(0.5.4.4)={baseline_acc}",
            )
        else:
            check("N1 Train test_accuracy matches frozen 0.5.4.4 baseline", False, f"missing {BASELINE_APRIME_PATH}")

        baseline_test_accuracy = calcs.get("BaselineAccuracy")
        if baseline_test_accuracy is not None:
            improved = (test_accuracy - baseline_test_accuracy) >= BASELINE_IMPROVEMENT_MIN
            check(
                "N1 trained accuracy improves over untrained baseline",
                improved,
                f"baseline={baseline_test_accuracy:.4f} trained={test_accuracy:.4f} delta={test_accuracy - baseline_test_accuracy:.4f}",
            )
        else:
            check("N1 trained accuracy improves over untrained baseline", False, f"missing calculations: {calcs}")
    else:
        check("N1 Train vs NumPy: calculations present", False, f"missing/malformed Train calculation: {calcs}")

    return calcs


def gate_minibatch(calcs: dict) -> None:
    minibatch_metrics = calcs.get("TrainMinibatch")
    replay = calcs.get("CheckpointReplay")

    if minibatch_metrics is not None and len(minibatch_metrics) == 4:
        test_accuracy = minibatch_metrics[3]
        check(
            f"N2 TrainMinibatch: test accuracy >= {MINIBATCH_TEST_ACC_MIN}",
            test_accuracy >= MINIBATCH_TEST_ACC_MIN,
            f"test_accuracy={test_accuracy:.4f}",
        )
        if replay is not None:
            check(
                "N2 CheckpointReplay matches TrainMinibatch test_accuracy (save/load round trip)",
                replay == test_accuracy,
                f"CheckpointReplay={replay} TrainMinibatch.test_accuracy={test_accuracy}",
            )
        else:
            check("N2 CheckpointReplay matches TrainMinibatch test_accuracy (save/load round trip)", False, f"missing calculation: {calcs}")
    else:
        check(f"N2 TrainMinibatch: test accuracy >= {MINIBATCH_TEST_ACC_MIN}", False, f"missing/malformed TrainMinibatch calculation: {calcs}")


def gate_determinism(saved_calcs: dict) -> None:
    proc = subprocess.run(
        ["reason", "run", "train.rsn", "--json", "--allow-read", "--allow-write"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        check("N2 train.rsn determinism: two live runs bit-identical", False, f"second run failed: {proc.stderr[:300]}")
        return
    rerun = json.loads(proc.stdout)
    rerun_calcs = rerun.get("runtime_result", {}).get("calculations", {}) or {}
    matches = rerun_calcs == saved_calcs
    check(
        "N2 train.rsn determinism: two live runs bit-identical",
        matches,
        "calculations dict identical" if matches else f"mismatch: saved={saved_calcs} rerun={rerun_calcs}",
    )


def gate_cnn() -> None:
    if not RUN_N_CNN_PATH.exists():
        check("N3 train_cnn.rsn: reason run ok=true", False, f"missing {RUN_N_CNN_PATH}; run reason run train_cnn.rsn --json --allow-read --allow-write > {RUN_N_CNN_PATH}")
        return
    data = json.loads(RUN_N_CNN_PATH.read_text())
    ok = data.get("ok") is True
    codes = [d.get("code") for d in data.get("diagnostics", [])]
    calcs = data.get("runtime_result", {}).get("calculations", {}) or {}

    check("N3 train_cnn.rsn: reason run ok=true", ok, f"ok={ok} diagnostics={codes}")
    check("N3 train_cnn.rsn: zero diagnostics", len(codes) == 0, f"diagnostics={codes}")

    baseline_accuracy = calcs.get("BaselineAccuracy")
    if baseline_accuracy is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            cnn_reference = cnn_reference_main()
        ref_accuracy = cnn_reference["baseline_test_accuracy"]
        err = rel_error(baseline_accuracy, ref_accuracy)
        check(
            f"N3 BaselineAccuracy vs NumPy CNN forward reference: relative error < {REL_TOL:.0e}",
            err < REL_TOL,
            f"rsn={baseline_accuracy!r} numpy={ref_accuracy!r} rel_err={err:.2e}",
        )
    else:
        check("N3 BaselineAccuracy vs NumPy CNN forward reference", False, f"missing calculation: {calcs}")
        baseline_accuracy = None

    parity = calcs.get("FiniteDifferenceGradientCheck")
    if parity is not None and len(parity) == 8:
        names = ["conv_w", "conv_b", "linear_w", "linear_b"]
        worst = 0.0
        detail_parts = []
        for i, name in enumerate(names):
            numeric, analytic = parity[2 * i], parity[2 * i + 1]
            err = rel_error(numeric, analytic)
            worst = max(worst, err)
            detail_parts.append(f"{name}={err:.2e}")
        check(
            f"N3 FiniteDifferenceGradientCheck: max relative error < {FINITE_DIFFERENCE_TOL:.0e}",
            worst < FINITE_DIFFERENCE_TOL,
            ", ".join(detail_parts),
        )
    else:
        check("N3 FiniteDifferenceGradientCheck", False, f"missing/malformed calculation: {calcs}")

    train_metrics = calcs.get("Train")
    if train_metrics is not None and len(train_metrics) == 4:
        test_accuracy = train_metrics[3]
        check(
            f"N3 Train (CNN): test accuracy >= {CNN_TEST_ACC_MIN}",
            test_accuracy >= CNN_TEST_ACC_MIN,
            f"test_accuracy={test_accuracy:.4f}",
        )
        if baseline_accuracy is not None:
            improved = (test_accuracy - baseline_accuracy) >= BASELINE_IMPROVEMENT_MIN
            check(
                "N3 Train (CNN): trained accuracy improves over untrained baseline",
                improved,
                f"baseline={baseline_accuracy:.4f} trained={test_accuracy:.4f} delta={test_accuracy - baseline_accuracy:.4f}",
            )
    else:
        check(f"N3 Train (CNN): test accuracy >= {CNN_TEST_ACC_MIN}", False, f"missing/malformed Train calculation: {calcs}")


def main() -> None:
    gate_dataset_determinism()
    reference = gate_reference_accuracy()
    gate_tensor_exports()
    calcs = gate_train_run(reference)
    gate_minibatch(calcs)
    gate_determinism(calcs)
    gate_cnn()

    width = max(len(name) for name, _, _ in results)
    all_passed = True
    for name, passed, detail in results:
        mark = "PASS" if passed else "FAIL"
        all_passed = all_passed and passed
        print(f"[{mark}] {name:<{width}}  {detail}")

    print()
    print("ALL GATES PASSED" if all_passed else "GATE FAILURES PRESENT")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
