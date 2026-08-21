"""Verification gates for the Phase 5 ImageNet-pretrained ResNet18 protocol.

Trains nothing except an optional 3-epoch subset smoke of the real training entry
point, under a throwaway tag. The 30-epoch experiment is not launched here.

    .\\.venv\\Scripts\\python.exe scripts\\verify_resnet18.py
    .\\.venv\\Scripts\\python.exe scripts\\verify_resnet18.py --skip-smoke

Exit codes: 0 all passed, 1 at least one failed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.model import (  # noqa: E402
    RESNET18_BINARY_PARAMETER_COUNT,
    apply_initialization,
    architecture_kwargs,
    build_model,
    count_parameters,
)
from src.trainer import load_checkpoint, save_checkpoint  # noqa: E402
from src.utils import IMAGE_CHANNELS, IMAGE_SIZE, get_paths, load_config  # noqa: E402

BATCH = 8
INPUT_SHAPE = (IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
SMOKE_TAG = "smoke_pretrained_resnet18"
SMOKE_EPOCHS = 3
SMOKE_TRAIN = 4000
SMOKE_VAL = 2000

CANONICAL_RELATIVE = [
    "outputs/metrics/baseline_cnn_history.csv",
    "outputs/metrics/baseline_cnn_summary.json",
    "outputs/metrics/baseline_cnn_evaluation.json",
    "outputs/metrics/converged_baseline_cnn_history.csv",
    "outputs/metrics/converged_baseline_cnn_summary.json",
    "outputs/metrics/converged_baseline_cnn_evaluation.json",
    "outputs/metrics/dataset_normalized_baseline_cnn_history.csv",
    "outputs/metrics/dataset_normalized_baseline_cnn_summary.json",
    "outputs/metrics/dataset_normalized_baseline_cnn_evaluation.json",
    "data/train_normalization_stats.json",
]
CANONICAL_CHECKPOINTS = [
    "outputs/checkpoints/baseline_cnn_best.pt",
    "outputs/checkpoints/converged_baseline_cnn_best.pt",
    "outputs/checkpoints/dataset_normalized_baseline_cnn_best.pt",
]

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(f"{name}: {detail}")
    return bool(condition)


def section(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_canonical(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in (*CANONICAL_RELATIVE, *CANONICAL_CHECKPOINTS):
        path = root / relative
        if path.is_file():
            hashes[relative] = sha256_file(path)
    return hashes


def _download_boom(*args, **kwargs):
    raise AssertionError("architecture rebuild attempted to download weights")


def check_registry_and_shapes() -> nn.Module:
    section("REGISTRY AND ARCHITECTURE")
    baseline = build_model("baseline_cnn")
    trainable_b, total_b = count_parameters(baseline)
    check("baseline_cnn still instantiates", isinstance(baseline, nn.Module))
    check(
        "baseline_cnn parameter count unchanged",
        trainable_b == total_b == 93_601,
        f"{trainable_b:,}",
    )

    raised = False
    try:
        build_model("not_a_model")
    except KeyError:
        raised = True
    check("unknown model name raises KeyError", raised)

    raised = False
    try:
        build_model("resnet18", num_classes=1, weights="IMAGENET1K_V1")
    except TypeError:
        raised = True
    check("build_model(resnet18, weights=...) raises TypeError", raised)

    model = build_model("resnet18", num_classes=1)
    trainable, total = count_parameters(model)
    print(f"  trainable parameters: {trainable:,}")
    print(f"  total parameters    : {total:,}")
    check(
        "resnet18 1-logit parameter count",
        trainable == total == RESNET18_BINARY_PARAMETER_COUNT,
        f"{trainable:,} of {total:,}",
    )
    check(
        "all parameters are trainable (full fine-tune)",
        trainable == total,
        f"{trainable:,} of {total:,}",
    )
    has_sigmoid = any(isinstance(m, (nn.Sigmoid, nn.LogSigmoid)) for m in model.modules())
    check("model contains no sigmoid (returns raw logits)", not has_sigmoid)
    check("head is nn.Linear", isinstance(model.fc, nn.Linear), type(model.fc).__name__)
    check(
        "fc maps 512 -> 1",
        int(model.fc.in_features) == 512 and int(model.fc.out_features) == 1,
        f"in={model.fc.in_features} out={model.fc.out_features}",
    )

    cfg = {"name": "resnet18", "num_classes": 1, "initialization": {"scheme": "x"}}
    kwargs = architecture_kwargs("resnet18", cfg)
    check(
        "architecture_kwargs exclude initialization",
        kwargs == {"num_classes": 1},
        str(kwargs),
    )
    return model


def check_no_download_on_rebuild() -> None:
    section("REBUILD DOES NOT DOWNLOAD")
    with patch("torch.hub.load_state_dict_from_url", side_effect=_download_boom):
        model = build_model("resnet18", num_classes=1)
        x = torch.randn(2, *INPUT_SHAPE)
        logits = model(x)
    check(
        "build_model + forward with hub download patched out",
        tuple(logits.shape) == (2, 1) and bool(torch.isfinite(logits).all()),
        f"shape={tuple(logits.shape)}",
    )


def check_pretrained_init(model: nn.Module) -> dict:
    section("PRETRAINED INITIALIZATION (may download IMAGENET1K_V1 once)")
    model_cfg = {
        "name": "resnet18",
        "num_classes": 1,
        "initialization": {
            "scheme": "imagenet_pretrained",
            "weights_enum": "IMAGENET1K_V1",
        },
    }
    provenance = apply_initialization(model, name="resnet18", model_cfg=model_cfg)
    check(
        "initialization scheme is imagenet_pretrained",
        provenance.get("scheme") == "imagenet_pretrained",
        str(provenance.get("scheme")),
    )
    check(
        "weights enum is pinned IMAGENET1K_V1",
        provenance.get("weights_enum") == "IMAGENET1K_V1",
        str(provenance.get("weights_enum")),
    )
    check(
        "weights_name is the explicit enum, not DEFAULT",
        provenance.get("weights_name") == "ResNet18_Weights.IMAGENET1K_V1",
        str(provenance.get("weights_name")),
    )
    check("provenance records a URL", isinstance(provenance.get("url"), str) and "resnet18" in str(
        provenance.get("url")
    ).lower())
    check(
        "cache SHA-256 recorded",
        isinstance(provenance.get("cache_sha256"), str) and len(provenance["cache_sha256"]) == 64,
        str(provenance.get("cache_sha256"))[:16] + "...",
    )
    check(
        "only fc keys were missing from the ImageNet state_dict",
        set(provenance.get("missing_keys", [])) == {"fc.weight", "fc.bias"},
        str(provenance.get("missing_keys")),
    )
    check(
        "no unexpected ImageNet keys",
        provenance.get("unexpected_keys") == [],
        str(provenance.get("unexpected_keys")),
    )
    check(
        "replaced fc is still 512 -> 1 after loading the backbone",
        int(model.fc.in_features) == 512 and int(model.fc.out_features) == 1,
        f"out_features={model.fc.out_features}",
    )

    raised = False
    try:
        apply_initialization(
            model,
            name="resnet18",
            model_cfg={"initialization": {"scheme": "random"}},
        )
    except ValueError:
        raised = True
    check("resnet18 rejects random/from-scratch initialization", raised)

    raised = False
    try:
        apply_initialization(
            model,
            name="resnet18",
            model_cfg={
                "initialization": {
                    "scheme": "imagenet_pretrained",
                    "weights_enum": "IMAGENET1K_V2",
                }
            },
        )
    except ValueError:
        raised = True
    check("IMAGENET1K_V2 is rejected", raised)
    return provenance


def check_checkpoint_roundtrip(model: nn.Module, provenance: dict, tmp: Path) -> None:
    section("CHECKPOINT ROUND-TRIP")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    save_checkpoint(
        tmp,
        model=model,
        optimizer=optimizer,
        epoch=1,
        val_roc_auc=0.5,
        config={
            "model": {"name": "resnet18", "num_classes": 1},
            "model_kwargs": {"num_classes": 1},
            "initialization": provenance,
        },
        seed=42,
        extra={
            "model_kwargs": {"num_classes": 1},
            "initialization": provenance,
        },
    )
    loaded = load_checkpoint(tmp)
    check("loads with weights_only=True", isinstance(loaded, dict))
    check("torch_version is a plain string", isinstance(loaded.get("torch_version"), str))
    check(
        "initialization provenance survived the round-trip",
        loaded.get("initialization", {}).get("weights_enum") == "IMAGENET1K_V1",
        str(loaded.get("initialization", {}).get("weights_enum")),
    )
    with patch("torch.hub.load_state_dict_from_url", side_effect=_download_boom):
        rebuilt = build_model("resnet18", **loaded["model_kwargs"])
        result = rebuilt.load_state_dict(loaded["model_state_dict"], strict=True)
    check(
        "strict rebuild with hub download patched out",
        not result.missing_keys and not result.unexpected_keys,
        f"missing={list(result.missing_keys)} unexpected={list(result.unexpected_keys)}",
    )
    trainable, _ = count_parameters(rebuilt)
    check(
        "rebuilt parameter count",
        trainable == RESNET18_BINARY_PARAMETER_COUNT,
        f"{trainable:,}",
    )
    finite = all(torch.isfinite(t).all() for t in loaded["model_state_dict"].values())
    check("all saved weights are finite", bool(finite))


def run_device_checks(device: torch.device) -> None:
    label = str(device)
    model = build_model("resnet18", num_classes=1).to(device)
    model.train()
    x = torch.randn(BATCH, *INPUT_SHAPE, device=device)
    target = torch.randint(0, 2, (BATCH, 1), device=device).float()
    logits = model(x)
    check(
        f"[{label}] forward: [B,3,96,96] -> [B,1]",
        tuple(logits.shape) == (BATCH, 1),
        f"got {tuple(logits.shape)}",
    )
    check(
        f"[{label}] output is finite",
        bool(torch.isfinite(logits).all()),
        f"range [{logits.min().item():.4f}, {logits.max().item():.4f}]",
    )
    check(f"[{label}] output dtype is float32", logits.dtype == torch.float32, str(logits.dtype))
    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(logits, target)
    check(
        f"[{label}] BCEWithLogitsLoss accepts [B,1] vs [B,1]",
        loss.ndim == 0 and torch.isfinite(loss),
        f"loss={loss.item():.6f}",
    )
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    check(
        f"[{label}] backward populates gradients",
        len(grads) == sum(1 for _ in model.parameters()),
        f"{len(grads)} tensors have gradients",
    )
    check(
        f"[{label}] all gradients are finite",
        all(bool(torch.isfinite(g).all()) for g in grads),
        f"max |grad| = {max(g.abs().max().item() for g in grads):.6f}",
    )
    check(
        f"[{label}] gradients are not all zero",
        any(bool((g != 0).any()) for g in grads),
        "at least one non-zero gradient",
    )


def probe_memory(batch_size: int) -> dict:
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model("resnet18", num_classes=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(2):
        x = torch.randn(batch_size, *INPUT_SHAPE, device=device)
        target = torch.randint(0, 2, (batch_size, 1), device=device).float()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), target)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    del model, optimizer, x, target, loss
    torch.cuda.empty_cache()
    return {"batch_size": batch_size, "peak_allocated": peak, "peak_reserved": reserved}


def check_evaluate_source(paths) -> None:
    section("EVALUATION SOURCE CONTRACT")
    eval_src = (paths.root / "scripts" / "evaluate_baseline.py").read_text(encoding="utf-8")
    train_src = (paths.root / "scripts" / "train_baseline.py").read_text(encoding="utf-8")
    check(
        "evaluate_baseline.py does not import or call apply_initialization",
        "apply_initialization" not in eval_src,
    )
    check(
        "evaluate_baseline.py rebuilds from checkpoint model_kwargs",
        "model_kwargs" in eval_src and "build_model" in eval_src,
    )
    check(
        "train_baseline.py calls apply_initialization",
        "apply_initialization" in train_src,
    )


def run_smoke(paths) -> bool:
    section(f"SUBSET SMOKE ({SMOKE_EPOCHS} epochs, {SMOKE_TRAIN:,}/{SMOKE_VAL:,})")
    command = [
        sys.executable,
        str(paths.root / "scripts" / "train_baseline.py"),
        "--epochs",
        str(SMOKE_EPOCHS),
        "--limit-train",
        str(SMOKE_TRAIN),
        "--limit-val",
        str(SMOKE_VAL),
        "--tag",
        SMOKE_TAG,
        "--log-every",
        "0",
        "--force",
    ]
    print(f"  $ {' '.join(command[1:])}")
    print()
    completed = subprocess.run(command, cwd=paths.root, capture_output=True, text=True)
    for line in completed.stdout.splitlines():
        print(f"    | {line}")
    if completed.returncode != 0:
        print(completed.stderr)
    ok = check("smoke training exits 0", completed.returncode == 0, f"exit={completed.returncode}")
    check("ran on the GPU", "device        : cuda" in completed.stdout)
    check("printed IMAGENET1K_V1 initialization", "IMAGENET1K_V1" in completed.stdout)
    check(
        "no scheduler-ordering warning",
        "lr_scheduler.step" not in completed.stderr,
        completed.stderr.strip()[:160] or "stderr empty",
    )
    check(
        "training subprocess stderr empty",
        not completed.stderr.strip(),
        completed.stderr.strip()[:160] or "stderr empty",
    )
    return ok


def inspect_smoke(paths) -> None:
    section("SMOKE ARTIFACT INSPECTION")
    checkpoint_path = paths.checkpoints_dir / f"{SMOKE_TAG}_best.pt"
    history_path = paths.metrics_dir / f"{SMOKE_TAG}_history.csv"
    summary_path = paths.metrics_dir / f"{SMOKE_TAG}_summary.json"
    if not check("checkpoint written", checkpoint_path.is_file()):
        return
    checkpoint = load_checkpoint(checkpoint_path)
    with patch("torch.hub.load_state_dict_from_url", side_effect=_download_boom):
        model = build_model(checkpoint["config"]["model"]["name"], **checkpoint["model_kwargs"])
        result = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    check(
        "smoke checkpoint rebuilds without download, strict=True",
        not result.missing_keys and not result.unexpected_keys,
        f"missing={list(result.missing_keys)} unexpected={list(result.unexpected_keys)}",
    )
    trainable, _ = count_parameters(model)
    check(
        "smoke model has the 1-logit ResNet18 parameter count",
        trainable == RESNET18_BINARY_PARAMETER_COUNT,
        f"{trainable:,}",
    )
    init = checkpoint.get("initialization") or {}
    check("smoke checkpoint records IMAGENET1K_V1", init.get("weights_enum") == "IMAGENET1K_V1")
    sched_state = checkpoint["scheduler_state_dict"]
    t_max = sched_state.get("T_max") if sched_state is not None else None
    check(
        "T_max stayed 30 during the 3-epoch smoke",
        sched_state is not None and int(t_max) == 30,
        str(t_max),
    )

    with open(history_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rates = [float(row["learning_rate"]) for row in rows]
    config = load_config(paths.config_file)
    peak = float(config["training"]["learning_rate"])
    check("history has one row per smoke epoch", len(rows) == SMOKE_EPOCHS, f"{len(rows)} rows")
    check(
        "epoch 1 recorded the 1e-4 peak rate",
        math.isclose(rates[0], peak, rel_tol=1e-12),
        f"{rates[0]:.8f} vs {peak:.8f}",
    )
    check(
        "recorded rate decreases across smoke epochs",
        all(rates[i] > rates[i + 1] for i in range(len(rates) - 1)),
        " -> ".join(f"{r:.8f}" for r in rates),
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print()
    print(
        f"  (smoke ROC-AUC {summary.get('best_val_roc_auc'):.4f} on {SMOKE_TRAIN:,} images "
        "is plumbing evidence, not a result)"
    )

    eval_cmd = [
        sys.executable,
        str(paths.root / "scripts" / "evaluate_baseline.py"),
        "--tag",
        SMOKE_TAG,
        "--limit-val",
        str(SMOKE_VAL),
    ]
    print(f"\n  $ {' '.join(eval_cmd[1:])}")
    evaluated = subprocess.run(eval_cmd, cwd=paths.root, capture_output=True, text=True)
    for line in evaluated.stdout.splitlines():
        print(f"    | {line}")
    if evaluated.returncode != 0:
        print(evaluated.stderr)
    check("evaluate_baseline on smoke checkpoint exits 0", evaluated.returncode == 0)
    check("evaluation used deterministic cuDNN", "deterministic cuDNN" in evaluated.stdout)


def cleanup_smoke(paths) -> None:
    section("SMOKE CLEANUP")
    targets = [
        paths.checkpoints_dir / f"{SMOKE_TAG}_best.pt",
        paths.metrics_dir / f"{SMOKE_TAG}_history.csv",
        paths.metrics_dir / f"{SMOKE_TAG}_summary.json",
        paths.metrics_dir / f"{SMOKE_TAG}_evaluation.json",
    ]
    for path in targets:
        if path.exists():
            path.unlink()
            print(f"  removed {path.relative_to(paths.root)}")
    leftover = [path for path in targets if path.exists()]
    check("no smoke artifacts remain", not leftover, str(leftover))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip the 3-epoch subset training subprocess.",
    )
    args = parser.parse_args()

    paths = get_paths(Path(__file__).parent)
    before = snapshot_canonical(paths.root)

    print("=" * 74)
    print("RESNET18 PHASE 5 VERIFICATION")
    print("=" * 74)
    print(f"  torch        : {torch.__version__}")
    print(f"  CUDA         : {torch.cuda.is_available()}")
    print(f"  canonical files snapshotted: {len(before)}")

    check_evaluate_source(paths)
    model = check_registry_and_shapes()
    check_no_download_on_rebuild()
    provenance = check_pretrained_init(model)

    tmp = paths.checkpoints_dir / "_resnet18_roundtrip.pt"
    paths.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    try:
        check_checkpoint_roundtrip(model, provenance, tmp)
    finally:
        tmp.unlink(missing_ok=True)

    section("CPU")
    run_device_checks(torch.device("cpu"))

    vram_ok = False
    if torch.cuda.is_available():
        section("CUDA")
        run_device_checks(torch.device("cuda:0"))
        section("GPU MEMORY PROBE (batch 64 must fit)")
        props = torch.cuda.get_device_properties(0)
        total_vram = props.total_memory
        print(f"  device     : {props.name}")
        print(f"  total VRAM : {total_vram / 1024**3:.2f} GiB")
        print()
        for batch_size in (32, 64, 128):
            try:
                stats = probe_memory(batch_size)
            except torch.cuda.OutOfMemoryError:
                print(f"  batch={batch_size:<4} OOM")
                if batch_size == 64:
                    check("batch_size=64 fits in VRAM", False, "CUDA OOM")
                continue
            pct = stats["peak_reserved"] / total_vram * 100
            print(
                f"  batch={batch_size:<4} peak allocated "
                f"{stats['peak_allocated'] / 1024**2:7.1f} MiB   peak reserved "
                f"{stats['peak_reserved'] / 1024**2:7.1f} MiB   ({pct:.1f}% of VRAM)"
            )
            if batch_size == 64:
                vram_ok = check(
                    "batch_size=64 fits comfortably in VRAM",
                    pct < 50,
                    f"{pct:.1f}% of VRAM reserved at peak",
                )
    else:
        print("\nCUDA not available; GPU checks skipped.")
        failures.append("CUDA unavailable")

    if not args.skip_smoke:
        if not torch.cuda.is_available() or not vram_ok:
            print("\nSkipping subset smoke: CUDA/VRAM gate did not pass.")
            failures.append("smoke skipped because the VRAM/CUDA gate failed")
        else:
            paths.require_dataset()
            paths.require_split()
            if run_smoke(paths):
                inspect_smoke(paths)
            cleanup_smoke(paths)

    section("CANONICAL ARTIFACTS UNCHANGED")
    after = snapshot_canonical(paths.root)
    check(
        "same canonical files present",
        set(before) == set(after),
        f"before={len(before)} after={len(after)}",
    )
    changed = [rel for rel, digest in before.items() if after.get(rel) != digest]
    check("canonical SHA-256 unchanged", not changed, f"changed={changed}")

    section("RESULT")
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED:")
        for item in failures:
            print("  -", item)
        return 1
    print("All ResNet18 verification checks passed.")
    print("Full 30-epoch training is NOT launched by this script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
