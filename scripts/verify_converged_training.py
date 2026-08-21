"""Smoke test for the converged-baseline training configuration.

Checks the machinery the converged-baseline experiment adds on top of the verified
baseline: the cosine learning-rate schedule, early-stopping bookkeeping, and the extra
checkpoint contents. It is a correctness test, not an experiment.

    .\\.venv\\Scripts\\python.exe scripts\\verify_converged_training.py

Three stages:

1. Pure checks. The schedule, the scheduler-construction dispatch, the stopping rule, and
   the artifact guard are deterministic functions with no data in them, so they are
   verified directly against a closed form, against hand-built metric sequences, and
   against sentinel files under an isolated tag. No GPU, no images, instant.
2. A short end-to-end run of scripts/train_baseline.py on a small stratified subset, in a
   separate process, under a throwaway tag. This exercises the real training path rather
   than a reimplementation of it.
3. Inspection of what that run produced: checkpoint round-trip, scheduler state, history
   columns, finiteness.

Stage 1 imports scripts/train_baseline.py and calls its helpers directly. The alternative
-- asserting the dispatch behaviour from the outside via subprocesses -- would cost a
process per case and could not observe the ValueError, so the failure paths would go
untested. Importing it runs no training: the module does its work under __main__.

The ROC-AUC the smoke run reports is meaningless as a result. It trains on a fraction of
the data for a handful of epochs; it is here to prove the plumbing works.

Artifacts are deleted afterwards unless --keep is passed, so the test leaves no residue
in outputs/ that could be mistaken for an experiment.

Exit codes: 0 all passed, 1 at least one failed.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# scripts/ is not a package, so the entry point under test is imported by directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import train_baseline  # noqa: E402
from src.model import (  # noqa: E402
    RESNET18_BINARY_PARAMETER_COUNT,
    build_model,
    count_parameters,
)
from src.trainer import EarlyStopping, load_checkpoint, save_checkpoint  # noqa: E402
from src.utils import ProjectPaths, get_paths, load_config  # noqa: E402

SMOKE_TAG = "smoke_converged"
SMOKE_EPOCHS = 3
SMOKE_TRAIN = 4000
SMOKE_VAL = 2000

# A second throwaway tag, used only by the artifact-guard probes. Kept distinct from
# SMOKE_TAG so a guard probe can never collide with the end-to-end run's own outputs.
GUARD_TAG = "smoke_guard_probe"
GUARD_SENTINEL = b"sentinel: this file must survive a refused run byte-for-byte\n"

failures: list[str] = []

# Torch warns when lr_scheduler.step() runs before optimizer.step(), because in real
# training that order silently skips the first rate. The probes below deliberately step
# the schedule without training anything, to read the rate trajectory on its own, so the
# warning is expected noise here. It is NOT suppressed for the end-to-end run, where its
# absence is checked as evidence that the real loop orders the two calls correctly.
SCHEDULER_ORDER_WARNING = "Detected call of `lr_scheduler.step()` before `optimizer.step()`"


@contextlib.contextmanager
def _muted_scheduler_order_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*", category=UserWarning)
        yield


def check(name: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(f"{name}: {detail}")
    return bool(condition)


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------------------
# Stage 1: pure checks
# --------------------------------------------------------------------------------------


def check_scheduler(training_cfg: dict) -> None:
    section("SCHEDULE (closed form, no data)")

    scheduler_cfg = training_cfg["scheduler"]
    base_lr = float(training_cfg["learning_rate"])
    eta_min = float(scheduler_cfg["eta_min"])
    t_max = int(scheduler_cfg["t_max"])

    check(
        "scheduler configured as cosine_annealing",
        scheduler_cfg["name"] == "cosine_annealing",
        str(scheduler_cfg["name"]),
    )
    check(
        "t_max equals the epoch budget",
        t_max == int(training_cfg["epochs"]),
        f"t_max={t_max} epochs={training_cfg['epochs']}",
    )

    model = build_model("baseline_cnn")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base_lr, weight_decay=float(training_cfg["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_max, eta_min=eta_min
    )
    check(
        "CosineAnnealingLR constructs",
        isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR),
        type(scheduler).__name__,
    )

    observed = [optimizer.param_groups[0]["lr"]]
    with _muted_scheduler_order_warning():
        for _ in range(t_max):
            scheduler.step()
            observed.append(optimizer.param_groups[0]["lr"])

    def closed_form(step: int) -> float:
        return eta_min + (base_lr - eta_min) * (1 + math.cos(math.pi * step / t_max)) / 2

    worst = max(abs(observed[k] - closed_form(k)) for k in range(t_max + 1))
    check(
        f"rate follows the cosine closed form for all {t_max} steps",
        worst < 1e-12,
        f"max deviation {worst:.3e}",
    )
    check(
        "epoch 1 trains at the configured peak rate",
        math.isclose(observed[0], base_lr, rel_tol=1e-12),
        f"{observed[0]:.6g} vs {base_lr:.6g}",
    )
    check(
        f"rate reaches eta_min after {t_max} steps",
        math.isclose(observed[t_max], eta_min, rel_tol=1e-9),
        f"{observed[t_max]:.6g} vs {eta_min:.6g}",
    )
    check(
        "rate decreases monotonically",
        all(observed[i] > observed[i + 1] for i in range(t_max)),
        f"{observed[0]:.6g} -> {observed[t_max]:.6g}",
    )

    print()
    print("  learning rate by epoch (the rate each epoch is trained at):")
    for epoch in range(1, t_max + 1):
        marker = "  <- smoke run covers" if epoch <= SMOKE_EPOCHS else ""
        print(f"    epoch {epoch:>2}: {observed[epoch - 1]:.8f}{marker}")


def _raises_value_error(call) -> tuple[bool, str]:
    """Run ``call`` and report whether it raised ValueError, plus the message."""
    try:
        call()
    except ValueError as error:
        return True, str(error)
    return False, "no exception raised"


def check_scheduler_dispatch(training_cfg: dict) -> None:
    section("SCHEDULER CONSTRUCTION (dispatch only, no data)")

    def fresh_optimizer() -> torch.optim.Optimizer:
        return torch.optim.AdamW(build_model("baseline_cnn").parameters(), lr=1e-3)

    check(
        "absent scheduler config yields no scheduler",
        train_baseline.build_scheduler(fresh_optimizer(), None, 10) is None,
        "None -> None",
    )
    check(
        "empty scheduler config yields no scheduler",
        train_baseline.build_scheduler(fresh_optimizer(), {}, 10) is None,
        "{} -> None",
    )
    for name in ("none", "constant"):
        check(
            f"name {name!r} yields no scheduler (the constant-rate path)",
            train_baseline.build_scheduler(fresh_optimizer(), {"name": name}, 10) is None,
            f"{name} -> None",
        )

    raised, detail = _raises_value_error(
        lambda: train_baseline.build_scheduler(fresh_optimizer(), {"name": "step_lr"}, 10)
    )
    check("an unknown scheduler name raises ValueError", raised, detail)

    raised, detail = _raises_value_error(
        lambda: train_baseline.build_scheduler(
            fresh_optimizer(),
            {"name": "cosine_annealing", "t_max": 30, "step_per": "batch"},
            30,
        )
    )
    check("an unsupported step_per raises ValueError", raised, detail)

    # The config's t_max must survive a shorter --epochs, otherwise a smoke run would
    # silently compress the schedule instead of walking its opening steps.
    configured_t_max = int(training_cfg["scheduler"]["t_max"])
    scheduler = train_baseline.build_scheduler(
        fresh_optimizer(), dict(training_cfg["scheduler"]), SMOKE_EPOCHS
    )
    check(
        "cosine keeps the config's explicit t_max when --epochs is shorter",
        scheduler is not None and scheduler.T_max == configured_t_max,
        f"T_max={getattr(scheduler, 'T_max', None)} with epochs={SMOKE_EPOCHS}",
    )


def check_artifact_guard(paths: ProjectPaths) -> None:
    section("ARTIFACT GUARD (filesystem only, no data)")

    expected = [
        paths.checkpoints_dir / f"{GUARD_TAG}_best.pt",
        paths.metrics_dir / f"{GUARD_TAG}_history.csv",
        paths.metrics_dir / f"{GUARD_TAG}_summary.json",
        paths.metrics_dir / f"{GUARD_TAG}_evaluation.json",
    ]
    check(
        "the guard covers checkpoint, history, summary, and evaluation",
        train_baseline.protected_artifacts(paths, GUARD_TAG) == expected,
        f"{len(expected)} paths",
    )

    paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    history = paths.metrics_dir / f"{GUARD_TAG}_history.csv"
    summary = paths.metrics_dir / f"{GUARD_TAG}_summary.json"

    try:
        check(
            "a tag with no artifacts is allowed to proceed",
            train_baseline.enforce_artifact_guard(paths, GUARD_TAG, force=False) is True,
            "nothing on disk, nothing to protect",
        )

        # The fresh-clone case: metrics are committed, the checkpoint never is, so these
        # two probes are the ones a checkpoint-only guard used to miss entirely.
        history.write_bytes(GUARD_SENTINEL)
        check(
            "a history-only conflict is refused with no checkpoint present",
            train_baseline.enforce_artifact_guard(paths, GUARD_TAG, force=False) is False,
            "history.csv alone is enough to refuse",
        )
        check(
            "the refusal left the history byte-identical",
            history.read_bytes() == GUARD_SENTINEL,
            "sentinel intact",
        )
        history.unlink()

        summary.write_bytes(GUARD_SENTINEL)
        check(
            "a summary-only conflict is refused with no checkpoint present",
            train_baseline.enforce_artifact_guard(paths, GUARD_TAG, force=False) is False,
            "summary.json alone is enough to refuse",
        )
        check(
            "the refusal left the summary byte-identical",
            summary.read_bytes() == GUARD_SENTINEL,
            "sentinel intact",
        )

        check(
            "--force removes the stale artifact and allows the run",
            train_baseline.enforce_artifact_guard(paths, GUARD_TAG, force=True) is True
            and not summary.exists(),
            "summary.json deleted",
        )
    finally:
        for path in expected:
            path.unlink(missing_ok=True)

    check(
        "the guard probes left nothing behind",
        not any(path.exists() for path in expected),
        f"tag {GUARD_TAG!r} clean",
    )


def check_early_stopping(training_cfg: dict) -> None:
    section("EARLY STOPPING (rule only, no data)")

    early_cfg = training_cfg["early_stopping"]
    check("early stopping enabled in config", bool(early_cfg["enabled"]), str(early_cfg))
    check("monitors val_roc_auc", early_cfg["monitor"] == "val_roc_auc", str(early_cfg["monitor"]))
    check("mode is max", early_cfg["mode"] == "max", str(early_cfg["mode"]))
    check("patience is 7", int(early_cfg["patience"]) == 7, str(early_cfg["patience"]))

    # A rising then flat sequence: stopping must fire exactly `patience` epochs after the
    # last record, not before.
    stopper = EarlyStopping(patience=3)
    trace = []
    for epoch, value in enumerate([0.50, 0.60, 0.55, 0.58, 0.57], start=1):
        improved = stopper.update(value, epoch)
        trace.append((epoch, value, improved, stopper.num_bad_epochs, stopper.should_stop))

    check(
        "first two epochs recognised as improvements",
        trace[0][2] and trace[1][2],
        f"epoch1={trace[0][2]} epoch2={trace[1][2]}",
    )
    check(
        "best tracks the maximum, not the last value",
        math.isclose(stopper.best, 0.60) and stopper.best_epoch == 2,
        f"best={stopper.best} at epoch {stopper.best_epoch}",
    )
    check(
        "does not stop before patience is exhausted",
        not trace[3][4],
        f"after 2 bad epochs should_stop={trace[3][4]}",
    )
    check(
        "stops exactly when patience is reached",
        trace[4][4] and trace[4][3] == 3,
        f"bad_epochs={trace[4][3]} should_stop={trace[4][4]}",
    )

    # An improvement must clear the counter, otherwise a slow climb would be cut off.
    resetting = EarlyStopping(patience=3)
    for epoch, value in enumerate([0.50, 0.40, 0.45, 0.70], start=1):
        resetting.update(value, epoch)
    check(
        "a new best resets the counter",
        resetting.num_bad_epochs == 0 and not resetting.should_stop,
        f"bad_epochs={resetting.num_bad_epochs} best={resetting.best} "
        f"at epoch {resetting.best_epoch}",
    )

    nan_case = EarlyStopping(patience=2)
    nan_case.update(0.9, 1)
    nan_case.update(float("nan"), 2)
    check(
        "a NaN metric counts as no improvement",
        nan_case.num_bad_epochs == 1 and math.isclose(nan_case.best, 0.9),
        f"bad_epochs={nan_case.num_bad_epochs} best={nan_case.best}",
    )

    check(
        "state() is plain data",
        all(isinstance(v, (int, float)) for v in stopper.state().values()),
        str(stopper.state()),
    )


def check_scheduler_state_roundtrip(paths, training_cfg: dict) -> None:
    section("SCHEDULER STATE SURVIVES weights_only=True")

    scheduler_cfg = training_cfg["scheduler"]
    model = build_model("baseline_cnn")
    # Production weight decay, so the optimizer state that round-trips is the shape the
    # real run writes rather than AdamW's 0.01 default.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(scheduler_cfg["t_max"]),
        eta_min=float(scheduler_cfg["eta_min"]),
    )
    with _muted_scheduler_order_warning():
        for _ in range(4):
            scheduler.step()

    tmp = paths.checkpoints_dir / "_scheduler_roundtrip.pt"
    save_checkpoint(
        tmp, model=model, optimizer=optimizer, scheduler=scheduler, epoch=4,
        val_roc_auc=0.5, config={"probe": True}, seed=42,
    )
    try:
        loaded = load_checkpoint(tmp)
        state = loaded["scheduler_state_dict"]
        check("checkpoint with scheduler loads under weights_only=True", state is not None)
        check(
            "scheduler state round-trips exactly",
            state == scheduler.state_dict(),
            f"last_epoch={state.get('last_epoch')}",
        )

        restored = torch.optim.lr_scheduler.CosineAnnealingLR(
            torch.optim.AdamW(build_model("baseline_cnn").parameters(),
                              lr=float(training_cfg["learning_rate"])),
            T_max=int(scheduler_cfg["t_max"]),
            eta_min=float(scheduler_cfg["eta_min"]),
        )
        restored.load_state_dict(state)
        check(
            "restored scheduler resumes at the same point",
            restored.last_epoch == scheduler.last_epoch,
            f"last_epoch={restored.last_epoch}",
        )
    finally:
        tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------------------
# Stage 2 and 3: end-to-end short run, then inspect what it wrote
# --------------------------------------------------------------------------------------


def run_short_training(paths) -> bool:
    section(f"END-TO-END SHORT RUN  ({SMOKE_EPOCHS} epochs, {SMOKE_TRAIN:,} train / "
            f"{SMOKE_VAL:,} val)")

    command = [
        sys.executable,
        str(paths.root / "scripts" / "train_baseline.py"),
        "--epochs", str(SMOKE_EPOCHS),
        "--limit-train", str(SMOKE_TRAIN),
        "--limit-val", str(SMOKE_VAL),
        "--tag", SMOKE_TAG,
        "--log-every", "0",
        "--force",
    ]
    print(f"  $ {' '.join(command[1:])}")
    print()
    completed = subprocess.run(command, cwd=paths.root, capture_output=True, text=True)
    for line in completed.stdout.splitlines():
        print(f"    | {line}")
    if completed.returncode != 0:
        print(completed.stderr)

    print()
    ok = check("training run exits 0", completed.returncode == 0, f"exit={completed.returncode}")
    check(
        "ran on the GPU",
        "device        : cuda" in completed.stdout,
        "cuda device line present in output",
    )
    check(
        "scheduler was active",
        "cosine_annealing" in completed.stdout,
        "scheduler line present in output",
    )
    check(
        "early stopping was armed",
        "early stopping: patience 7" in completed.stdout,
        "early stopping line present in output",
    )
    # The real loop must call optimizer.step() before scheduler.step(); torch warns if it
    # does not, and that mistake would silently skip the schedule's first learning rate.
    check(
        "no scheduler-ordering warning from the training loop",
        SCHEDULER_ORDER_WARNING not in completed.stderr,
        "optimizer.step() precedes scheduler.step()",
    )
    check(
        "training loop produced no warnings at all",
        not completed.stderr.strip(),
        completed.stderr.strip()[:160] or "stderr empty",
    )
    return ok


def inspect_artifacts(paths) -> None:
    section("ARTIFACTS PRODUCED BY THE SHORT RUN")

    checkpoint_path = paths.checkpoints_dir / f"{SMOKE_TAG}_best.pt"
    history_path = paths.metrics_dir / f"{SMOKE_TAG}_history.csv"
    summary_path = paths.metrics_dir / f"{SMOKE_TAG}_summary.json"

    if not check("checkpoint written", checkpoint_path.is_file(), str(checkpoint_path.name)):
        return
    check("history CSV written", history_path.is_file(), str(history_path.name))
    check("summary JSON written", summary_path.is_file(), str(summary_path.name))

    checkpoint = load_checkpoint(checkpoint_path)
    check("checkpoint loads with weights_only=True", isinstance(checkpoint, dict))

    required = [
        "experiment", "model_class", "model_kwargs", "epoch", "val_roc_auc",
        "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
        "config", "seed", "torch_version", "metrics", "early_stopping_state",
    ]
    missing = [key for key in required if key not in checkpoint]
    check("checkpoint carries every required key", not missing, f"missing={missing}")

    check(
        "torch_version stored as a plain string",
        isinstance(checkpoint.get("torch_version"), str),
        repr(checkpoint.get("torch_version")),
    )
    check(
        "scheduler state present and advanced",
        checkpoint["scheduler_state_dict"] is not None
        and checkpoint["scheduler_state_dict"].get("T_max") is not None,
        f"T_max={checkpoint['scheduler_state_dict'].get('T_max')} "
        f"last_epoch={checkpoint['scheduler_state_dict'].get('last_epoch')}",
    )
    determinism = checkpoint["config"].get("determinism", {})
    check(
        "training determinism configuration recorded",
        "cudnn_benchmark" in determinism and "cudnn_deterministic" in determinism,
        str(determinism),
    )
    check(
        "training kept cudnn.benchmark enabled",
        determinism.get("cudnn_benchmark") is True,
        f"cudnn_benchmark={determinism.get('cudnn_benchmark')}",
    )
    check(
        "early stopping state recorded",
        isinstance(checkpoint["early_stopping_state"], dict)
        and checkpoint["early_stopping_state"].get("patience") == 7,
        str(checkpoint["early_stopping_state"]),
    )

    # Rebuild from the recorded kwargs alone, exactly as an inference script would.
    model = build_model(checkpoint["config"]["model"]["name"], **checkpoint["model_kwargs"])
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    check(
        "state_dict loads strict=True with no missing or unexpected keys",
        not result.missing_keys and not result.unexpected_keys,
        f"missing={list(result.missing_keys)} unexpected={list(result.unexpected_keys)}",
    )
    trainable, _ = count_parameters(model)
    recorded = int(checkpoint["config"]["trainable_parameters"])
    check(
        "rebuilt model parameter count matches the recorded run",
        trainable == recorded,
        f"{trainable:,} vs recorded {recorded:,}",
    )
    model_name = str(checkpoint["config"]["model"]["name"])
    if model_name == "resnet18":
        init = checkpoint.get("initialization") or checkpoint["config"].get(
            "initialization"
        )
        check(
            "resnet18 records imagenet_pretrained initialization provenance",
            isinstance(init, dict) and init.get("scheme") == "imagenet_pretrained",
            str(init),
        )
        check(
            "resnet18 model_kwargs contain only architecture rebuild keys",
            set(checkpoint["model_kwargs"]) == {"num_classes"},
            str(checkpoint["model_kwargs"]),
        )
        check(
            "resnet18 1-logit parameter count matches the architecture constant",
            trainable == RESNET18_BINARY_PARAMETER_COUNT,
            f"{trainable:,} vs {RESNET18_BINARY_PARAMETER_COUNT:,}",
        )
    finite = all(torch.isfinite(t).all() for t in checkpoint["model_state_dict"].values())
    check("all saved weights are finite", bool(finite), "no NaN or Inf in the state_dict")

    with open(history_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    check("history has one row per epoch", len(rows) == SMOKE_EPOCHS, f"{len(rows)} rows")
    check(
        "history records a learning rate column",
        "learning_rate" in (rows[0] if rows else {}),
        "learning_rate present",
    )
    check(
        "history records early-stopping bookkeeping",
        "epochs_without_improvement" in (rows[0] if rows else {}),
        "epochs_without_improvement present",
    )

    rates = [float(row["learning_rate"]) for row in rows]
    check(
        "recorded rate decreases across epochs",
        all(rates[i] > rates[i + 1] for i in range(len(rates) - 1)),
        " -> ".join(f"{r:.8f}" for r in rates),
    )

    training_cfg = load_config(paths.config_file)["training"]
    base_lr = float(training_cfg["learning_rate"])
    check(
        "epoch 1 recorded the full peak rate, not a stepped one",
        math.isclose(rates[0], base_lr, rel_tol=1e-12),
        f"{rates[0]:.8f} vs {base_lr:.8f}",
    )

    numeric = [
        float(row[col]) for row in rows
        for col in ("train_loss", "val_loss", "val_roc_auc", "val_accuracy")
    ]
    check(
        "every recorded metric is finite",
        all(math.isfinite(v) for v in numeric),
        f"{len(numeric)} values checked, no NaN or Inf",
    )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    check(
        "summary records the stopping bookkeeping",
        summary.get("stopped_early") is False
        and summary.get("epochs_run") == SMOKE_EPOCHS
        and isinstance(summary.get("early_stopping_state"), dict),
        f"epochs_run={summary.get('epochs_run')} stopped_early={summary.get('stopped_early')}",
    )
    print()
    print(f"  (smoke ROC-AUC {summary.get('best_val_roc_auc'):.4f} on {SMOKE_TRAIN:,} images "
          f"is plumbing evidence, not a result)")


def cleanup(paths, keep: bool) -> None:
    section("CLEANUP")
    # The guard probes clean up in their own finally; they are listed again here so a
    # crash between their creation and that finally still cannot leave residue behind.
    targets = [
        paths.checkpoints_dir / f"{SMOKE_TAG}_best.pt",
        paths.metrics_dir / f"{SMOKE_TAG}_history.csv",
        paths.metrics_dir / f"{SMOKE_TAG}_summary.json",
        paths.metrics_dir / f"{SMOKE_TAG}_evaluation.json",
        *train_baseline.protected_artifacts(paths, GUARD_TAG),
    ]
    present = [path for path in targets if path.exists()]
    if keep:
        for path in present:
            print(f"  kept {path.relative_to(paths.root)}")
        if not present:
            print("  nothing to keep: no smoke artifacts were produced")
        return
    for path in present:
        path.unlink()
        print(f"  removed {path.relative_to(paths.root)}")
    print("  outputs/ left free of smoke artifacts")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="store_true", help="Keep the smoke artifacts.")
    args = parser.parse_args()

    paths = get_paths(Path(__file__).parent)
    paths.require_dataset()
    paths.require_split()
    config = load_config(paths.config_file)
    training_cfg = config["training"]

    print("=" * 78)
    print("CONVERGED-BASELINE TRAINING SMOKE TEST")
    print("=" * 78)
    print(f"  experiment : {config['experiment']['name']}")
    print(f"  torch      : {torch.__version__}  CUDA available: {torch.cuda.is_available()}")

    check_scheduler(training_cfg)
    check_scheduler_dispatch(training_cfg)
    check_early_stopping(training_cfg)
    check_artifact_guard(paths)
    check_scheduler_state_roundtrip(paths, training_cfg)

    if run_short_training(paths):
        inspect_artifacts(paths)
    else:
        print("\n  skipping artifact inspection: the training run did not succeed")

    cleanup(paths, args.keep)

    section("RESULT")
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED:")
        for item in failures:
            print("  -", item)
        return 1
    print("All converged-baseline training checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
