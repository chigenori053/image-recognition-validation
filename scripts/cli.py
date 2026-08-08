#!/usr/bin/env python3
"""
N5 (docs/design.md): experiment CLI for scale/epoch sweeps comparing
ReasonScript's MLP/CNN training against literature figures (see
scripts/literature_reference.py) and deliberately probing for language
limits (docs/design.md C1-C6).

stdlib argparse only -- no click/typer, keeping this project's dependency
footprint (numpy, Pillow) unchanged.

Subcommands: dataset, export, generate, run, sweep, report, predict.

Generated .rsn files MUST live flat at the repo root: tensor.load/save
resolve paths relative to the .rsn file's own directory, ".." is rejected
(TIO-002) with no escape hatch, so a nested generated file can never reach
data/. `generate`/`run` therefore always use _sweep_generated.rsn at the
repo root (gitignored), and sweeps run sequentially so that single file is
never contended.
"""
import argparse
import hashlib
import itertools
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import build_dataset, GRID  # noqa: E402
from common import load_cnn_init_weights, load_init_weights  # noqa: E402
from export_tensors import CNN_TENSORS, TENSORS, export_tensors, reason_tensor_import  # noqa: E402
from literature_reference import render_rows as render_literature_rows  # noqa: E402
from rsn_templates import LoopLimitError, check_loop_limits, cnn_template, mlp_template  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GENERATED_RSN_PATH = ROOT / "_sweep_generated.rsn"

# Matches the canonical dataset's train:test ratio (20:6) when a sweep
# config doesn't specify --test-per-class explicitly.
CANONICAL_TEST_RATIO = 6 / 20

# Calibrated from one real timed run each at train_per_class=20 (n_train=200,
# full-batch, docs/design.md N5): CNN measured 3.8358s/epoch vs MLP's
# 0.2576s/epoch -- conv2d/max_pool2d's unvectorized nested-Python-loop
# implementation (docs/findings.md) makes CNN ~15x slower per epoch at the
# same scale. This is a linear extrapolation (seconds ~ epochs * n_train *
# constant) from a single calibration point per architecture, not
# independently re-verified at multiple N -- adequate for a --dry-run
# order-of-magnitude warning, not a precise scheduler.
SEC_PER_EPOCH_PER_SAMPLE = {"mlp": 0.2576 / 200, "cnn": 3.8358 / 200}


def cmd_dataset(args: argparse.Namespace) -> int:
    build_dataset(
        seed=args.seed,
        noise_sigma=args.noise_sigma,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        out_dir=args.out_dir,
        write_png=not args.no_png,
    )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    dataset = json.loads((args.data_dir / "dataset.json").read_text())
    manifest: dict = {}
    if args.target in ("mlp", "all"):
        manifest.update(export_tensors(TENSORS, dataset, load_init_weights(), args.out_dir))
    if args.target in ("cnn", "all"):
        manifest.update(export_tensors(CNN_TENSORS, dataset, load_cnn_init_weights(), args.out_dir))
    manifest_name = "tensors_manifest.json" if args.target == "mlp" else f"tensors_manifest_{args.target}.json"
    (args.out_dir / manifest_name).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return 0


class PathEscapesRootError(ValueError):
    """Raised when a --data-dir/--init-dir/--artifacts-dir argument would
    resolve outside the repo root. Generated .rsn files always run with
    resource_root=repo root (docs/design.md N5), so any such path would
    fail at runtime with TIO-002 anyway -- this fails fast with a clearer
    message instead of spending a `reason run` invocation to find out."""


def _relative_to_root(path: Path, flag: str) -> str:
    resolved = path if path.is_absolute() else (ROOT / path)
    resolved = resolved.resolve()
    if resolved != ROOT and ROOT not in resolved.parents:
        raise PathEscapesRootError(f"{flag}={path} resolves outside the repo root ({ROOT}); use a path under it")
    return str(resolved.relative_to(ROOT))


def _generate_source(args: argparse.Namespace) -> str:
    template = mlp_template if args.arch == "mlp" else cnn_template
    args.data_dir = _relative_to_root(args.data_dir, "--data-dir")
    args.init_dir = _relative_to_root(args.init_dir, "--init-dir")
    args.artifacts_dir = _relative_to_root(args.artifacts_dir, "--artifacts-dir")
    return template(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        n_train=args.n_train,
        data_dir=str(args.data_dir),
        init_dir=str(args.init_dir),
        artifacts_dir=str(args.artifacts_dir),
    )


def cmd_generate(args: argparse.Namespace) -> int:
    try:
        source = _generate_source(args)
    except (LoopLimitError, PathEscapesRootError) as error:
        print(f"REJECTED: {error}", file=sys.stderr)
        return 1
    GENERATED_RSN_PATH.write_text(source)
    print(f"Wrote {GENERATED_RSN_PATH.relative_to(ROOT)}")
    return 0


def classify_run(rsn_path: Path, *, allow_read: bool = True, allow_write: bool = True, timeout: float | None = None) -> dict:
    """Runs `reason run <rsn_path> --json` and classifies the outcome.

    ReasonScript's `reason run` never crashes on a language/policy
    diagnostic (TSF-*, AD-*, RT-LOOP-001, ...) -- it always prints valid
    JSON with ok:false and a diagnostics list, exit code 1. That is a
    genuinely informative sweep data point ("diagnostic_failure"), not a
    harness bug. Only a non-JSON stdout or a process-level failure
    (timeout, signal, unexpected exit code) counts as "harness_error".
    """
    cmd = ["reason", "run", str(rsn_path.relative_to(ROOT) if rsn_path.is_relative_to(ROOT) else rsn_path), "--json"]
    if allow_read:
        cmd.append("--allow-read")
    if allow_write:
        cmd.append("--allow-write")
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"outcome": "harness_error", "reason": "timeout", "returncode": None}
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {
            "outcome": "harness_error",
            "reason": "non-json stdout",
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-1000:],
            "stderr_tail": proc.stderr[-1000:],
        }
    if parsed.get("ok") is True:
        return {"outcome": "ok", "returncode": proc.returncode, "result": parsed}
    diagnostics = parsed.get("diagnostics", [])
    return {
        "outcome": "diagnostic_failure",
        "returncode": proc.returncode,
        "codes": [d.get("code") for d in diagnostics],
        "result": parsed,
    }


def cmd_run(args: argparse.Namespace) -> int:
    record = classify_run(args.rsn, timeout=args.timeout)
    print(json.dumps(record, indent=1, default=str))
    return 0 if record["outcome"] == "ok" else 1


def cmd_predict(args: argparse.Namespace) -> int:
    """Runs a single arbitrary image through the trained checkpoint
    (predict.rsn for MLP, predict_cnn.rsn for CNN -- both load the
    canonical artifacts/run-n/*_final.rstensor checkpoint, i.e. whatever
    `reason run train.rsn`/`train_cnn.rsn` last saved there). Converts the
    input image to grayscale, resizes to GRIDxGRID (8x8, matching every
    other tensor in this project -- data/glyphs.json's templates are fixed
    at this resolution), and normalizes to [0,1] the same way
    build_dataset.py's synthetic images are: 1.0 = stroke (white),
    0.0 = background (black). A photo of dark ink on paper is the inverse
    of that convention and will predict poorly unless inverted first
    (--invert).
    """
    img = Image.open(args.image).convert("L").resize((GRID, GRID), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float64) / 255.0
    if args.invert:
        arr = 1.0 - arr
    flat = arr.flatten().tolist()

    input_path = ROOT / "data" / "predict_input.rstensor"
    reason_tensor_import([flat], input_path, input_path.parent)

    rsn_path = ROOT / ("predict_cnn.rsn" if args.arch == "cnn" else "predict.rsn")
    record = classify_run(rsn_path, timeout=args.timeout)
    if record["outcome"] != "ok":
        print(f"Prediction failed ({record['outcome']}):")
        print(json.dumps(record, indent=1, default=str))
        return 1

    probs = record["result"]["runtime_result"]["calculations"]["Predict"]
    predicted = max(range(10), key=lambda i: probs[i])
    print(f"predicted digit: {predicted}  (confidence {probs[predicted]:.4f})")
    print("probabilities: " + ", ".join(f"{i}={p:.4f}" for i, p in enumerate(probs)))
    return 0


def _config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def _build_grid(*, archs, train_per_class_list, epochs_list, batch_size, lr, seed, test_per_class) -> list[dict]:
    grid = []
    for arch, train_per_class, epochs in itertools.product(archs, train_per_class_list, epochs_list):
        tpc_test = test_per_class if test_per_class is not None else max(1, round(train_per_class * CANONICAL_TEST_RATIO))
        config = {
            "arch": arch, "train_per_class": train_per_class, "test_per_class": tpc_test,
            "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
        }
        config["config_hash"] = _config_hash(config)
        grid.append(config)
    return grid


def _estimate_seconds(config: dict) -> float:
    n_train = config["train_per_class"] * 10
    return config["epochs"] * n_train * SEC_PER_EPOCH_PER_SAMPLE[config["arch"]]


def cmd_sweep(args: argparse.Namespace) -> int:
    archs = args.arch.split(",")
    train_per_class_list = [int(x) for x in args.train_per_class.split(",")]
    epochs_list = [int(x) for x in args.epochs.split(",")]
    grid = _build_grid(
        archs=archs, train_per_class_list=train_per_class_list, epochs_list=epochs_list,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed, test_per_class=args.test_per_class,
    )

    if len(grid) > args.max_runs:
        print(f"REJECTED: grid has {len(grid)} configs, exceeds --max-runs={args.max_runs}. Raise --max-runs to proceed.", file=sys.stderr)
        return 1

    accepted, rejected = [], []
    for config in grid:
        n_train = config["train_per_class"] * 10
        try:
            check_loop_limits(epochs=config["epochs"], batch_size=config["batch_size"], n_train=n_train)
            accepted.append(config)
        except LoopLimitError as error:
            rejected.append((config, str(error)))

    total_estimate = sum(_estimate_seconds(c) for c in accepted)
    print(f"Grid: {len(grid)} configs ({len(accepted)} runnable, {len(rejected)} rejected by RT-LOOP-001)")
    for config, reason in rejected:
        print(f"  REJECTED {config['config_hash']}: {reason}")
    print(f"Estimated total wall-clock time: {total_estimate:.0f}s (~{total_estimate / 60:.1f} min)")

    sweep_id = f"sweep-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    out_path = args.out or (ROOT / "artifacts" / "experiments" / f"{sweep_id}.jsonl")

    existing_hashes: set[str] = set()
    if args.resume and out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                existing_hashes.add(json.loads(line)["config_hash"])

    if args.dry_run:
        print(f"[dry-run] would write to {out_path}")
        return 0

    if total_estimate > args.max_seconds and not args.yes:
        print(f"REJECTED: estimated {total_estimate:.0f}s exceeds --max-seconds={args.max_seconds}. Pass --yes to proceed anyway.", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_cache: dict[tuple, Path] = {}

    with out_path.open("a") as handle:
        def emit(record: dict) -> None:
            handle.write(json.dumps(record, default=str) + "\n")
            handle.flush()

        for config, reason in rejected:
            if config["config_hash"] in existing_hashes:
                continue
            emit({
                "schema_version": "image-recognition-validation-sweep/0.1", "sweep_id": sweep_id,
                "config_hash": config["config_hash"], "config": config,
                "outcome": "diagnostic_failure", "codes": ["RT-LOOP-001"], "note": reason,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        for config in accepted:
            if config["config_hash"] in existing_hashes:
                print(f"[resume] skipping {config['config_hash']} (already recorded)")
                continue

            scale_key = (config["train_per_class"], config["test_per_class"], config["seed"])
            if scale_key not in data_cache:
                data_dir = ROOT / "data" / "sweep" / hashlib.sha256(str(scale_key).encode()).hexdigest()[:12]
                build_dataset(
                    seed=config["seed"], train_per_class=config["train_per_class"],
                    test_per_class=config["test_per_class"], out_dir=data_dir, write_png=False,
                )
                dataset = json.loads((data_dir / "dataset.json").read_text())
                export_tensors(TENSORS, dataset, load_init_weights(), data_dir, quiet=True)
                export_tensors(CNN_TENSORS, dataset, load_cnn_init_weights(), data_dir, quiet=True)
                data_cache[scale_key] = data_dir
            data_dir = data_cache[scale_key]

            artifacts_dir = ROOT / "artifacts" / "experiments" / sweep_id / config["config_hash"]
            template = mlp_template if config["arch"] == "mlp" else cnn_template
            source = template(
                epochs=config["epochs"], batch_size=config["batch_size"], learning_rate=config["lr"],
                seed=config["seed"], n_train=config["train_per_class"] * 10,
                data_dir=str(data_dir.relative_to(ROOT)), init_dir="data",
                artifacts_dir=str(artifacts_dir.relative_to(ROOT)),
            )
            GENERATED_RSN_PATH.write_text(source)
            t0 = time.time()
            run_record = classify_run(GENERATED_RSN_PATH, timeout=args.timeout)
            elapsed = time.time() - t0

            record = {
                "schema_version": "image-recognition-validation-sweep/0.1", "sweep_id": sweep_id,
                "config_hash": config["config_hash"], "config": config,
                "outcome": run_record["outcome"], "elapsed_seconds": elapsed,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            if run_record["outcome"] == "ok":
                record["calculations"] = run_record["result"].get("runtime_result", {}).get("calculations")
            else:
                record["codes"] = run_record.get("codes")
                record["reason"] = run_record.get("reason")
            emit(record)
            print(f"[{record['outcome']}] {config['arch']:4s} train_per_class={config['train_per_class']:<5d} epochs={config['epochs']:<5d} elapsed={elapsed:.1f}s")

    GENERATED_RSN_PATH.unlink(missing_ok=True)
    print(f"\nWrote {out_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    records = [json.loads(line) for line in args.in_path.read_text().splitlines() if line.strip()]
    if not records:
        print(f"No records in {args.in_path}")
        return 1

    header = f"{'arch':5s} {'train/cls':10s} {'epochs':7s} {'batch':6s} {'outcome':18s} {'test_acc':9s} {'elapsed_s':10s}"
    print(header)
    print("-" * len(header))
    for r in records:
        c = r["config"]
        test_acc = ""
        if r["outcome"] == "ok" and r.get("calculations", {}).get("Train"):
            test_acc = f"{r['calculations']['Train'][3]:.4f}"
        codes = ",".join(r.get("codes", []) or [])
        outcome = r["outcome"] if not codes else f"{r['outcome']}({codes})"
        elapsed = f"{r.get('elapsed_seconds', 0):.1f}" if r.get("elapsed_seconds") is not None else ""
        print(f"{c['arch']:5s} {c['train_per_class']:<10d} {c['epochs']:<7d} {str(c['batch_size']):6s} {outcome:18s} {test_acc:9s} {elapsed:10s}")

    if args.include_literature:
        print("\n".join(render_literature_rows()))
    return 0


def _add_dataset_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--seed", type=int, default=20260805)
    sub.add_argument("--noise-sigma", type=float, default=0.15)
    sub.add_argument("--train-per-class", type=int, default=20)
    sub.add_argument("--test-per-class", type=int, default=6)
    sub.add_argument("--out-dir", type=Path, default=ROOT / "data")
    sub.add_argument("--no-png", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dataset = sub.add_parser("dataset", help="generate a (possibly scale-swept) dataset")
    _add_dataset_args(p_dataset)
    p_dataset.set_defaults(func=cmd_dataset)

    p_export = sub.add_parser("export", help="export dataset/init-weights to .rstensor")
    p_export.add_argument("--target", choices=["mlp", "cnn", "all"], default="mlp")
    p_export.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p_export.add_argument("--out-dir", type=Path, default=ROOT / "data")
    p_export.set_defaults(func=cmd_export)

    p_generate = sub.add_parser("generate", help="generate _sweep_generated.rsn from a template")
    p_generate.add_argument("--arch", choices=["mlp", "cnn"], required=True)
    p_generate.add_argument("--epochs", type=int, required=True)
    p_generate.add_argument("--batch-size", type=int, default=None, help="omit for full-batch")
    p_generate.add_argument("--lr", type=float, default=0.5)
    p_generate.add_argument("--seed", type=int, default=20260807)
    p_generate.add_argument("--n-train", type=int, required=True)
    p_generate.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p_generate.add_argument("--init-dir", type=Path, default=ROOT / "data")
    p_generate.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts" / "experiments")
    p_generate.set_defaults(func=cmd_generate)

    p_run = sub.add_parser("run", help="run an .rsn file and classify the outcome")
    p_run.add_argument("--rsn", type=Path, default=GENERATED_RSN_PATH, dest="rsn")
    p_run.add_argument("--timeout", type=float, default=None)
    p_run.set_defaults(func=cmd_run)

    p_sweep = sub.add_parser("sweep", help="sweep architecture/scale/epoch configs, logging each result")
    p_sweep.add_argument("--arch", default="mlp", help="comma-separated: mlp,cnn")
    p_sweep.add_argument("--train-per-class", required=True, help="comma-separated sample counts per class")
    p_sweep.add_argument("--epochs", required=True, help="comma-separated epoch counts")
    p_sweep.add_argument("--test-per-class", type=int, default=None, help="default: train_per_class * 6/20")
    p_sweep.add_argument("--batch-size", type=int, default=None, help="omit for full-batch")
    p_sweep.add_argument("--lr", type=float, default=0.5)
    p_sweep.add_argument("--seed", type=int, default=20260807)
    p_sweep.add_argument("--max-runs", type=int, default=200)
    p_sweep.add_argument("--max-seconds", type=float, default=3600.0)
    p_sweep.add_argument("--timeout", type=float, default=None, help="per-run subprocess timeout")
    p_sweep.add_argument("--dry-run", action="store_true")
    p_sweep.add_argument("--resume", action="store_true")
    p_sweep.add_argument("--yes", action="store_true")
    p_sweep.add_argument("--out", type=Path, default=None)
    p_sweep.set_defaults(func=cmd_sweep)

    p_report = sub.add_parser("report", help="render a comparison table from a sweep's JSONL log")
    p_report.add_argument("--in", dest="in_path", type=Path, required=True)
    p_report.add_argument("--include-literature", action="store_true")
    p_report.set_defaults(func=cmd_report)

    p_predict = sub.add_parser("predict", help="classify a single image with the trained checkpoint")
    p_predict.add_argument("--image", type=Path, required=True)
    p_predict.add_argument("--arch", choices=["mlp", "cnn"], default="mlp")
    p_predict.add_argument("--invert", action="store_true", help="use for dark-ink-on-light-paper photos (this project's convention is white stroke on black)")
    p_predict.add_argument("--timeout", type=float, default=None)
    p_predict.set_defaults(func=cmd_predict)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
