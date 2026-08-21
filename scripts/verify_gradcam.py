"""Verify Phase 10 Grad-CAM implementation without launching the canonical CAM run.

The verifier performs analytical unit checks, offline checkpoint reconstruction, locked
128-ID replay checks, and two independent eight-sample temporary smoke generations.
Every temporary artifact is removed even if a gate fails.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch import nn  # noqa: E402

import generate_gradcam as generator  # noqa: E402
from src.error_analysis import (  # noqa: E402
    DEFAULT_ANALYSIS_BATCH_SIZE,
    SENTINEL_SAME_SHAPE_TOLERANCE,
    batch_window,
    pixel_sha256,
    rank_gallery,
    read_predictions_csv,
)
from src.gradcam import cam_sha256, describe_cam, generate_gradcam  # noqa: E402
from src.model import RESNET18_BINARY_PARAMETER_COUNT, count_parameters  # noqa: E402
from src.split import load_split  # noqa: E402
from src.trainer import load_checkpoint, resolve_device  # noqa: E402
from src.transforms import build_val_transform  # noqa: E402
from src.utils import deterministic_cudnn, get_paths, sha256_file  # noqa: E402

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"  {status}  {name}" + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(f"{name}: {detail}")
    return bool(condition)


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


class TinyCAMNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.feature = nn.Conv2d(1, 1, kernel_size=1, bias=False)
        self.head = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.feature.weight.fill_(1.0)
            self.head.weight.fill_(2.0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        activation = self.feature(inputs)
        pooled = activation.mean(dim=(-2, -1))
        return self.head(pooled)


class RaisingNet(TinyCAMNet):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _ = self.feature(inputs)
        raise RuntimeError("intentional hook-cleanup test")


def check_synthetic_primitive() -> None:
    section("GATE 1-4: SYNTHETIC CAM, HOOKS, AND STATE")
    model = TinyCAMNet()
    model.train()
    inputs = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    state_before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    flags_before = [module.training for module in model.modules()]
    hooks_before = len(model.feature._forward_hooks)
    result = generate_gradcam(model, model.feature, inputs, 0)
    expected_low = inputs[0, 0] / 4.0
    expected = F.interpolate(
        expected_low[None, None],
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    check("analytical normalized CAM", np.array_equal(result.cam, expected))
    check("target score is raw scalar logit", abs(result.score - 5.0) < 1e-7, str(result.score))
    check("activation shape captured", result.activation_shape == (1, 1, 2, 2))
    check("gradient shape captured", result.gradient_shape == (1, 1, 2, 2))
    check("synthetic CAM is nonzero", result.cam_zero is False)
    check("forward hook removed", len(model.feature._forward_hooks) == hooks_before)
    check("no module backward hooks registered", len(model.feature._backward_hooks) == 0)
    _ = generate_gradcam(model, model.feature, inputs, 0)
    check("repeated call does not accumulate hooks", len(model.feature._forward_hooks) == hooks_before)

    raising = RaisingNet()
    raising_hooks = len(raising.feature._forward_hooks)
    try:
        generate_gradcam(raising, raising.feature, inputs, 0)
    except RuntimeError as exc:
        check("intentional forward exception observed", "intentional" in str(exc))
    else:
        check("intentional forward exception observed", False, "no exception")
    check(
        "hook removed after exception",
        len(raising.feature._forward_hooks) == raising_hooks,
    )
    check(
        "state_dict tensors unchanged",
        all(torch.equal(state_before[key], value) for key, value in model.state_dict().items()),
    )
    check(
        "model training/eval flags restored",
        [module.training for module in model.modules()] == flags_before,
    )
    check("all parameter gradients cleared", all(p.grad is None for p in model.parameters()))

    first_peak = np.zeros((96, 96), dtype=np.float32)
    first_peak[10, 20] = 1.0
    first_peak[11, 10] = 1.0
    descriptor = describe_cam(first_peak)
    check(
        "peak is deterministic row-major first maximum",
        (descriptor.peak_y, descriptor.peak_x) == (10, 20),
    )
    zero = describe_cam(np.zeros((96, 96), dtype=np.float32))
    check(
        "zero CAM descriptors are undefined",
        zero.cam_zero
        and zero.center_mass_fraction is None
        and zero.peak_y is None
        and zero.peak_in_center is None,
    )
    zero_frame = pd.DataFrame([zero.to_dict()])
    with tempfile.TemporaryDirectory(prefix="phase10_zero_cam_") as temp:
        csv_path = Path(temp) / "zero_cam.csv"
        zero_frame.to_csv(csv_path, index=False, lineterminator="\n")
        reloaded = pd.read_csv(csv_path)
    check(
        "zero CAM mass/peak fields reload as empty/NaN, not zero",
        reloaded[
            [
                "center_mass_fraction",
                "border_mass_fraction",
                "center_mass_enrichment",
                "peak_y",
                "peak_x",
                "peak_in_center",
            ]
        ]
        .isna()
        .all()
        .all()
        and bool(reloaded.loc[0, "cam_zero"]),
    )
    little_endian = np.ascontiguousarray(first_peak, dtype=np.dtype("<f4")).tobytes(order="C")
    import hashlib

    check(
        "CAM hash uses explicit little-endian float32 bytes",
        cam_sha256(first_peak) == hashlib.sha256(little_endian).hexdigest(),
    )


def protected_inputs(paths: Any, checkpoint_path: Path) -> list[Path]:
    files = [
        checkpoint_path,
        paths.metrics_dir / f"{generator.CANONICAL_TAG}_evaluation.json",
        paths.metrics_dir / f"{generator.CANONICAL_TAG}_predictions.csv",
        paths.metrics_dir / f"{generator.CANONICAL_TAG}_error_summary.json",
    ]
    files.extend(
        sorted(paths.figures_dir.glob(f"{generator.CANONICAL_TAG}_error_*.png"))
    )
    return files


def hash_files(files: list[Path]) -> dict[Path, str]:
    return {path: sha256_file(path) for path in files}


def canonical_gradcam_paths(paths: Any) -> tuple[Path, ...]:
    return generator.resolve_artifacts(
        paths,
        mode="canonical",
        tag=generator.CANONICAL_TAG,
        output_dir=None,
    ).all()


def check_rebuild_and_locked_replay(
    paths: Any,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, nn.Module]:
    section("GATE 5-8: OFFLINE REBUILD, LOCKED IDS, REPLAY, AND PROPERTIES")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model, kwargs = generator.rebuild_model(checkpoint)
    _, total = count_parameters(model)
    check("exact architecture kwargs", kwargs == {"num_classes": 1}, str(kwargs))
    check(
        "exact ResNet18 binary parameter count",
        total == RESNET18_BINARY_PARAMETER_COUNT == 11_177_025,
        str(total),
    )
    generate_source = (paths.root / "scripts" / "generate_gradcam.py").read_text(encoding="utf-8")
    check("generator never calls apply_initialization", "apply_initialization" not in generate_source)
    check("generator has no optimizer", "optim." not in generate_source and "Optimizer" not in generate_source)
    check("generator pins Matplotlib Agg", 'matplotlib.use("Agg")' in generate_source)

    predictions_path = paths.metrics_dir / f"{generator.CANONICAL_TAG}_predictions.csv"
    check(
        "locked predictions SHA",
        sha256_file(predictions_path) == generator.LOCKED_PREDICTIONS_SHA256,
        sha256_file(predictions_path),
    )
    check(
        "locked checkpoint SHA",
        sha256_file(checkpoint_path) == generator.LOCKED_CHECKPOINT_SHA256,
        sha256_file(checkpoint_path),
    )
    check(
        "locked validation split SHA",
        sha256_file(paths.val_split) == generator.LOCKED_SPLIT_SHA256,
        sha256_file(paths.val_split),
    )
    predictions = read_predictions_csv(predictions_path)
    selected = generator.derive_selections(predictions)
    check("canonical selection has 128 rows", len(selected) == 128, str(len(selected)))
    check("canonical selection has 128 unique IDs", selected["id"].nunique() == 128)
    check(
        "eight groups each contain 16 IDs",
        selected.groupby("group", sort=False).size().eq(16).all(),
        str(selected.groupby("group", sort=False).size().to_dict()),
    )
    error_ids_locked = True
    for group, error, descending in generator.GROUP_SPECS[:4]:
        locked = rank_gallery(predictions, error, descending_margin=descending)
        got = selected.loc[selected["group"] == group, "id"].tolist()
        error_ids_locked = error_ids_locked and got == locked["id"].tolist()
    check(
        "four error groups are the exact Phase 9 rank_gallery prefixes",
        error_ids_locked,
    )
    control_ids_locked = True
    for group, error, descending in generator.GROUP_SPECS[4:]:
        expected = (
            predictions.loc[predictions["error_type"] == error]
            .sort_values(
                ["margin", "id"],
                ascending=[not descending, True],
                kind="mergesort",
            )
            .head(16)["id"]
            .tolist()
        )
        got = selected.loc[selected["group"] == group, "id"].tolist()
        control_ids_locked = control_ids_locked and got == expected
    check("TP/TN controls follow the locked margin/id mergesort rule", control_ids_locked)
    source_rows = predictions.set_index("id").loc[selected["id"]].reset_index()
    locked_columns = ["id", "label", "prediction", "error_type", "margin", "pixel_sha256"]
    check(
        "selected locked fields including margin are exact",
        selected[locked_columns].reset_index(drop=True).equals(source_rows[locked_columns]),
    )

    _, val_df = load_split(paths.train_split, paths.val_split)
    split_ids = val_df["id"].astype(str)
    check("validation split IDs unique", not split_ids.duplicated().any())
    split_index = {image_id: index for index, image_id in enumerate(split_ids)}
    check(
        "all selected IDs occur exactly once in split",
        all(image_id in split_index for image_id in selected["id"]),
    )
    model.to(device)
    model.eval()
    transform = build_val_transform(checkpoint["config"]["data"]["normalization"])
    by_id = selected.set_index("id", drop=False)
    windows: dict[int, list[str]] = {}
    replay_sizes: set[int] = set()
    position_ok = True
    for image_id in selected["id"]:
        index = split_index[str(image_id)]
        start, position, size = batch_window(
            index, len(val_df), DEFAULT_ANALYSIS_BATCH_SIZE
        )
        windows.setdefault(start, []).append(str(image_id))
        replay_sizes.add(size)
        position_ok = position_ok and 0 <= position < size
    check(
        "selected replay windows are only batch 64 or final 37",
        replay_sizes <= {37, 64} and 1 not in replay_sizes,
        str(sorted(replay_sizes)),
    )
    check("in-batch positions lie inside the reconstructed window", position_ok)

    max_logit_delta = 0.0
    max_probability_delta = 0.0
    exact_fields = True
    pixel_ok = True
    image_once = True
    layer_shapes: dict[str, tuple[int, int]] = {}
    shape_handles = []
    for _, layer_path, _ in generator.LAYER_SPECS:
        layer = generator.resolve_target_layer(model, layer_path)

        def capture(
            _module: nn.Module,
            _args: tuple[torch.Tensor, ...],
            output: torch.Tensor,
            *,
            name: str = layer_path,
        ) -> None:
            layer_shapes[name] = (int(output.shape[-2]), int(output.shape[-1]))

        shape_handles.append(layer.register_forward_hook(capture))
    try:
        with deterministic_cudnn(), torch.no_grad():
            for start, selected_ids in sorted(windows.items()):
                replay_size = min(DEFAULT_ANALYSIS_BATCH_SIZE, len(val_df) - start)
                ids, batch, arrays, labels = generator._load_window(
                    val_df,
                    paths.train_images,
                    transform,
                    start=start,
                    size=replay_size,
                )
                logits = model(batch.to(device)).detach().float().cpu().reshape(-1)
                probabilities = torch.sigmoid(logits)
                for image_id in selected_ids:
                    position = ids.index(image_id)
                    row = by_id.loc[image_id]
                    max_logit_delta = max(
                        max_logit_delta, abs(float(logits[position]) - float(row["logit"]))
                    )
                    max_probability_delta = max(
                        max_probability_delta,
                        abs(float(probabilities[position]) - float(row["probability"])),
                    )
                    exact_fields = exact_fields and (
                        labels[position] == int(row["label"])
                        and int(probabilities[position] >= 0.5) == int(row["prediction"])
                        and str(row["error_type"])
                        == generator.GROUP_SPECS[
                            [spec[0] for spec in generator.GROUP_SPECS].index(str(row["group"]))
                        ][1]
                    )
                    pixel_ok = pixel_ok and (
                        pixel_sha256(arrays[position]) == str(row["pixel_sha256"])
                    )
                    image_once = image_once and (
                        sum(
                            1
                            for candidate in paths.train_images.glob(
                                f"{image_id}{generator.IMAGE_EXTENSION}"
                            )
                        )
                        == 1
                    )
    finally:
        for handle in shape_handles:
            handle.remove()
    check(
        "layer3 and layer4 shapes are 6x6 and 3x3",
        layer_shapes
        == {"layer3[-1].conv2": (6, 6), "layer4[-1].conv2": (3, 3)},
        str(layer_shapes),
    )
    check(
        "all selected logits match locked CSV within 1e-7",
        max_logit_delta <= SENTINEL_SAME_SHAPE_TOLERANCE,
        f"{max_logit_delta:.3e}",
    )
    check(
        "all selected probabilities match locked CSV within 1e-7",
        max_probability_delta <= SENTINEL_SAME_SHAPE_TOLERANCE,
        f"{max_probability_delta:.3e}",
    )
    check("labels, predictions, and error types exact", exact_fields)
    check("decoded pixel hashes exact", pixel_ok)
    check("every selected TIFF found exactly once", image_once)
    check("parameter gradients remain clear", all(p.grad is None for p in model.parameters()))
    return selected, model


def check_metrics_properties(metrics: pd.DataFrame) -> None:
    finite_columns = [
        "target_logit",
        "center_area_baseline",
    ]
    check(
        "required metric floats are finite",
        np.isfinite(metrics[finite_columns].to_numpy(dtype=float)).all(),
    )
    nonzero = metrics.loc[metrics["cam_zero"] == 0]
    zero = metrics.loc[metrics["cam_zero"] == 1]
    mass = nonzero["center_mass_fraction"].to_numpy(dtype=float)
    border = nonzero["border_mass_fraction"].to_numpy(dtype=float)
    check("nonzero center mass bounded", ((0.0 <= mass) & (mass <= 1.0)).all())
    check("center plus border mass equals one", np.allclose(mass + border, 1.0, atol=1e-12))
    check(
        "center_area_baseline is 1/9 on every row",
        np.allclose(metrics["center_area_baseline"].to_numpy(dtype=float), 1.0 / 9.0),
    )
    if len(nonzero):
        expected_enrichment = nonzero["center_mass_fraction"].to_numpy(dtype=float) / (
            1.0 / 9.0
        )
        check(
            "center enrichment is mass / (1/9)",
            np.allclose(
                nonzero["center_mass_enrichment"].to_numpy(dtype=float),
                expected_enrichment,
                atol=1e-12,
            ),
        )
    check(
        "nonzero peaks bounded",
        nonzero["peak_y"].between(0, 95).all() and nonzero["peak_x"].between(0, 95).all(),
    )
    check(
        "zero CAM fields reload as empty/NaN",
        zero[
            [
                "center_mass_fraction",
                "border_mass_fraction",
                "center_mass_enrichment",
                "peak_y",
                "peak_x",
                "peak_in_center",
            ]
        ]
        .isna()
        .all()
        .all(),
    )
    check("all CAM hashes are 64 hex characters", metrics["cam_sha256"].str.len().eq(64).all())


def run_smoke_twice(paths: Any) -> None:
    section("GATE 9 AND 11: TWO INDEPENDENT TEMPORARY SMOKE RUNS")
    canonical_before = {
        path: sha256_file(path) if path.is_file() else None
        for path in canonical_gradcam_paths(paths)
    }
    smoke_tag = "verify_gradcam_smoke"
    with tempfile.TemporaryDirectory(prefix="phase10_gradcam_") as temp:
        root = Path(temp)
        run_dirs = [root / "run1", root / "run2"]
        outputs: list[str] = []
        for run_dir in run_dirs:
            command = [
                sys.executable,
                str(paths.root / "scripts" / "generate_gradcam.py"),
                "--mode",
                "smoke",
                "--tag",
                smoke_tag,
                "--output-dir",
                str(run_dir),
                "--limit-per-group",
                "1",
                "--device",
                "auto",
            ]
            print("  $", " ".join(command[1:]))
            completed = subprocess.run(
                command, cwd=paths.root, capture_output=True, text=True
            )
            outputs.append(completed.stdout + completed.stderr)
            if completed.returncode != 0:
                print(completed.stdout)
                print(completed.stderr)
            check(
                f"{run_dir.name} smoke exits 0",
                completed.returncode == 0,
                str(completed.returncode),
            )

        relative_files = sorted(
            path.relative_to(run_dirs[0]) for path in run_dirs[0].glob("*") if path.is_file()
        )
        check("smoke writes exactly seven approved artifact types", len(relative_files) == 7, str(relative_files))
        byte_equal = all(
            (run_dirs[0] / relative).read_bytes() == (run_dirs[1] / relative).read_bytes()
            for relative in relative_files
        )
        check("two-run CSV/JSON/PNG bytes are identical", byte_equal)
        metrics_path = run_dirs[0] / f"{smoke_tag}_gradcam_metrics.csv"
        summary_path = run_dirs[0] / f"{smoke_tag}_gradcam_summary.json"
        metrics = pd.read_csv(metrics_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        check("smoke metrics has 8 samples x 2 layers", len(metrics) == 16, str(len(metrics)))
        check(
            "smoke replay_batch_size is 64 or 37, never 1",
            metrics["replay_batch_size"].isin({37, 64}).all()
            and not metrics["replay_batch_size"].eq(1).any(),
            str(sorted(metrics["replay_batch_size"].unique().tolist())),
        )
        check(
            "smoke in-batch position is inside the replay window",
            (metrics["in_batch_position"] >= 0).all()
            and (metrics["in_batch_position"] < metrics["replay_batch_size"]).all(),
        )
        check("smoke summary marks noncanonical mode", summary["mode"] == "smoke" and not summary["canonical"])
        check("summary has no timestamp", "timestamp" not in summary and "created_at" not in summary)
        check(
            "per-CAM hashes equal across runs",
            pd.read_csv(run_dirs[0] / metrics_path.name)["cam_sha256"].tolist()
            == pd.read_csv(run_dirs[1] / metrics_path.name)["cam_sha256"].tolist(),
        )
        check_metrics_properties(metrics)
    check("temporary smoke directory cleaned", not Path(temp).exists())
    canonical_after = {
        path: sha256_file(path) if path.is_file() else None
        for path in canonical_gradcam_paths(paths)
    }
    check(
        "smoke creates or changes no canonical Grad-CAM artifact",
        canonical_after == canonical_before,
        str(canonical_after),
    )


def check_cli_guards(paths: Any) -> None:
    section("ARTIFACT AND MODE GUARDS")
    command = [
        sys.executable,
        str(paths.root / "scripts" / "generate_gradcam.py"),
        "--mode",
        "canonical",
        "--limit-per-group",
        "1",
    ]
    completed = subprocess.run(command, cwd=paths.root, capture_output=True, text=True)
    check(
        "canonical subset is refused before generation",
        completed.returncode != 0 and "cannot use --limit-per-group" in completed.stderr,
    )
    command = [
        sys.executable,
        str(paths.root / "scripts" / "generate_gradcam.py"),
        "--mode",
        "smoke",
        "--tag",
        generator.CANONICAL_TAG,
        "--output-dir",
        str(paths.root / "_forbidden_smoke"),
        "--limit-per-group",
        "1",
    ]
    completed = subprocess.run(command, cwd=paths.root, capture_output=True, text=True)
    check(
        "smoke canonical tag is refused",
        completed.returncode != 0 and "noncanonical" in completed.stderr,
    )
    check("guard test creates no output", not (paths.root / "_forbidden_smoke").exists())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    paths = get_paths(Path(__file__).parent)
    checkpoint_path = paths.checkpoints_dir / f"{generator.CANONICAL_TAG}_best.pt"
    protected = protected_inputs(paths, checkpoint_path)
    before = hash_files(protected)

    print("=" * 78)
    print("PHASE 10 GRAD-CAM IMPLEMENTATION VERIFICATION")
    print("=" * 78)
    try:
        check_synthetic_primitive()
        device = resolve_device(args.device)
        check_rebuild_and_locked_replay(paths, checkpoint_path, device)
        check_cli_guards(paths)
        if args.skip_smoke:
            print("\nSmoke verification skipped by explicit flag.")
        else:
            run_smoke_twice(paths)
    finally:
        section("GATE 10: LOCKED PHASE 9 ARTIFACT PRESERVATION")
        after = hash_files(protected)
        check("checkpoint/evaluation/predictions/error-summary/figures unchanged", after == before)

    section("RESULT")
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("All Phase 10 implementation verification gates passed.")
    print("Canonical 128 x 2 Grad-CAM analysis was NOT launched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
