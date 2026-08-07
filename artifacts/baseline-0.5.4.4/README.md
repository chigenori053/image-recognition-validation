# baseline-0.5.4.4

Frozen snapshot of the v0.1 design (see [`../../docs/design_v0_1.md`](../../docs/design_v0_1.md)),
taken 2026-08-07 during the N0 migration step of
[`docs/design.md`](../../docs/design.md) v0.2, before the v0.1 sources were
retired.

This directory is the only record of the pre-migration state (the repo had
no version control until after N1, so nothing upstream of this snapshot
exists elsewhere).

- `run-a/`, `run-aprime/` — `runtime_result.json` from the last 0.5.4.4 run
  of modes A and A' (copied unchanged from `artifacts/run-a` / `run-aprime`
  at freeze time), minus the `project_state`/`artifacts` fields (compiler
  AST/IR/execution-plan dumps of the now-deleted generated `main.rsn`,
  318MB for run-aprime alone — GitHub rejects anything over 100MB). The
  full untrimmed dumps are kept locally as `runtime_result.full.json`
  (gitignored, not pushed). Everything validate.py or a human would want —
  `ok`, `diagnostics`, `runtime_result.calculations`, `trace`, `knowledge`
  — is preserved in the tracked `runtime_result.json`.
- `reference_report.json` — the NumPy reference report those runs were
  validated against.
- `source/` — the `.rsn` sources that produced those results
  (`main.rsn` = mode A', `model_kernel.rsn` = mode A) and the generator
  scripts that wrote them (`generate_rsn.py`, `generate_mode_a.py`), since
  both were slated for deletion once mode N (`train.rsn`) supersedes them
  (docs/design.md D1).

These results were produced by hand-written backprop, not autograd, and are
bit-exact against the NumPy reference (relative error 0). Mode N's autograd
path is only expected to match within 1e-9 (docs/design.md section 2 C4) —
this snapshot is the reference point for that comparison, not something N1
is expected to reproduce exactly.
