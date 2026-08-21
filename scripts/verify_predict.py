"""Verification gates for Phase 8 standalone inference.

Trains nothing. Does not write production artifacts. Does not read the Kaggle test set.

    .\\.venv\\Scripts\\python.exe scripts\\verify_predict.py

Exit codes: 0 all passed, 1 at least one failed.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.error_analysis import (  # noqa: E402
    DEFAULT_ANALYSIS_BATCH_SIZE,
    SENTINEL_BATCH1_LOGIT_SANITY,
    SENTINEL_BATCH1_PROB_SANITY,
    SENTINEL_SAME_SHAPE_TOLERANCE,
    batch_window,
    read_predictions_csv,
    sentinel_indices,
)
from src.model import RESNET18_BINARY_PARAMETER_COUNT  # noqa: E402
from src.predict import (  # noqa: E402
    BATCH_SIZE,
    EXPECTED_BCHW,
    EXPECTED_CHW,
    RESULT_JSON_KEYS,
    LoadedInference,
    PredictionError,
    classify_logit,
    classify_probability,
    load_image_tensor,
    load_inference,
    predict_image,
    result_disclaimers,
    result_to_dict,
    result_to_json,
    run_inference,
)
from src.split import load_split  # noqa: E402
from src.trainer import resolve_device  # noqa: E402
from src.transforms import IMAGENET_MEAN, IMAGENET_STD, build_val_transform  # noqa: E402
from src.utils import deterministic_cudnn, get_paths, sha256_file  # noqa: E402

CANONICAL_TAG = "pretrained_resnet18"
CANONICAL_CHECKPOINT_SHA256 = (
    "f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf"
)
CANONICAL_MODEL_KWARGS = {"num_classes": 1}
CANONICAL_THRESHOLD_DISCLAIMER = (
    "Threshold 0.5 is taken from the checkpoint and is not claimed optimal."
)
PRODUCTION_SOURCES = ("src/predict.py", "scripts/predict.py")
PROVENANCE = {
    "model_name": "unit",
    "epoch": 0,
    "normalization": "imagenet",
    "device": "cpu",
    "checkpoint_sha256": "0" * 64,
}

failures: list[str] = []
batch1_max_logit_delta = 0.0
batch1_max_prob_delta = 0.0
shape_max_logit_delta = 0.0
shape_max_prob_delta = 0.0
cli_json_byte_identical = False
opened_image_paths: list[Path] = []
_original_image_open = Image.open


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


def _download_boom(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("standalone inference attempted to download weights")


def _init_boom(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("standalone inference called apply_initialization")


def _tracked_image_open(fp: Any, *args: Any, **kwargs: Any) -> Any:
    if isinstance(fp, (str, Path)):
        opened_image_paths.append(Path(fp).resolve())
    return _original_image_open(fp, *args, **kwargs)


def is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def raises_prediction_error(action: Callable[[], Any]) -> bool:
    try:
        action()
    except PredictionError:
        return True
    except Exception as exc:
        failures.append(f"expected PredictionError, got {type(exc).__name__}: {exc}")
        return False
    return False


def snapshot_protected(paths: Any) -> dict[str, str]:
    files = [
        paths.checkpoints_dir / f"{CANONICAL_TAG}_best.pt",
        paths.metrics_dir / f"{CANONICAL_TAG}_evaluation.json",
        paths.metrics_dir / f"{CANONICAL_TAG}_predictions.csv",
        paths.metrics_dir / f"{CANONICAL_TAG}_error_summary.json",
        paths.metrics_dir / f"{CANONICAL_TAG}_gradcam_metrics.csv",
        paths.metrics_dir / f"{CANONICAL_TAG}_gradcam_summary.json",
        paths.figures_dir / f"{CANONICAL_TAG}_gradcam_gallery_fn_confident.png",
        paths.figures_dir / f"{CANONICAL_TAG}_gradcam_gallery_fn_boundary.png",
        paths.figures_dir / f"{CANONICAL_TAG}_gradcam_gallery_fp_confident.png",
        paths.figures_dir / f"{CANONICAL_TAG}_gradcam_gallery_fp_boundary.png",
        paths.figures_dir / f"{CANONICAL_TAG}_gradcam_presentation_rank1.png",
    ]
    hashes: dict[str, str] = {}
    for path in files:
        rel = str(path.relative_to(paths.root)).replace("\\", "/")
        if not path.is_file():
            hashes[rel] = "MISSING"
            continue
        hashes[rel] = sha256_file(path)
    return hashes


def clone_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: tensor.detach().cpu().clone()
        for key, tensor in model.state_dict().items()
    }


def save_rgb_tif(
    path: Path,
    color: tuple[int, int, int],
    size: tuple[int, int] = (96, 96),
) -> None:
    Image.new("RGB", size, color).save(path, format="TIFF")


def load_checkpoint_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise AssertionError(f"checkpoint {path} is not a mapping")
    return payload


def write_mutated_checkpoint(
    source: Path,
    dest: Path,
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    payload = load_checkpoint_payload(source)
    mutate(payload)
    torch.save(payload, dest)


def expect_load_failure(checkpoint_path: Path, device: torch.device, label: str) -> None:
    failed = raises_prediction_error(
        lambda: load_inference(checkpoint_path, device=device)
    )
    check(f"{label} raises PredictionError", failed)


def check_line_lengths() -> None:
    root = Path(__file__).resolve().parents[1]
    files = [
        root / "src" / "predict.py",
        root / "scripts" / "predict.py",
        root / "scripts" / "verify_predict.py",
    ]
    offenders: list[str] = []
    for path in files:
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if len(line) > 100:
                offenders.append(f"{path.name}:{index}:{len(line)}")
    check(
        "no line exceeds 100 characters in predict files",
        not offenders,
        ", ".join(offenders[:8]),
    )


def gate_a() -> None:
    section("GATE A: PURE UNITS")
    negative = classify_probability(0.10, 0.5, logit=-2.1972245773362196, **PROVENANCE)
    equal = classify_probability(0.5, 0.5, logit=0.0, **PROVENANCE)
    positive = classify_probability(0.90, 0.5, logit=2.1972245773362196, **PROVENANCE)
    check("synthetic negative prediction is 0", negative.prediction == 0, str(negative.prediction))
    check("synthetic negative name", negative.prediction_name == "negative")
    check(
        "synthetic negative predicted-class score is 1-p",
        abs(negative.predicted_class_score - 0.90) < 1e-12,
        str(negative.predicted_class_score),
    )
    check("synthetic negative margin", abs(negative.margin - 0.40) < 1e-12, str(negative.margin))
    check("p >= threshold at equality predicts positive", equal.prediction == 1)
    check("threshold-equal predicted-class score is p", equal.predicted_class_score == 0.5)
    check("threshold-equal margin is 0", equal.margin == 0.0)
    check("synthetic positive prediction is 1", positive.prediction == 1)
    check(
        "synthetic positive predicted-class score is p",
        abs(positive.predicted_class_score - 0.90) < 1e-12,
    )
    check("batch_size is 1", negative.batch_size == 1)

    nan_rejected = False
    try:
        classify_logit(float("nan"), 0.5, **PROVENANCE)
    except PredictionError:
        nan_rejected = True
    inf_rejected = False
    try:
        classify_logit(float("inf"), 0.5, **PROVENANCE)
    except PredictionError:
        inf_rejected = True
    check("non-finite nan logit is rejected", nan_rejected)
    check("non-finite inf logit is rejected", inf_rejected)

    payload = result_to_dict(equal)
    generated = result_disclaimers(equal.threshold)
    check("JSON schema key set", set(payload) == set(RESULT_JSON_KEYS), str(sorted(payload)))
    check("JSON has no timestamp", "timestamp" not in payload)
    check("JSON has no confidence field", "confidence" not in payload)
    check("JSON disclaimers match generated list", payload["disclaimers"] == generated)
    check("canonical 0.5 disclaimer wording", generated[1] == CANONICAL_THRESHOLD_DISCLAIMER)
    check("JSON omits untuned-convention wording", "untuned" not in generated[1].lower())
    other = classify_probability(0.90, 0.25, logit=2.1972245773362196, **PROVENANCE)
    other_line = result_disclaimers(other.threshold)[1]
    expected_other = (
        f"Threshold {format(0.25, '.17g')} is taken from the checkpoint "
        "and is not claimed optimal."
    )
    check("disclaimer uses .17g of the actual threshold", other_line == expected_other)
    encoded = result_to_json(equal)
    encoded_again = result_to_json(equal)
    check("JSON serialization is deterministic", encoded == encoded_again)
    check("JSON text is sorted-key object", encoded.startswith("{") and '"batch_size"' in encoded)
    parsed = json.loads(encoded)
    check("JSON parses to the same schema", set(parsed) == set(RESULT_JSON_KEYS))
    check(
        "library JSON keys match sorted insertion order",
        list(parsed.keys()) == sorted(parsed.keys()),
    )

    from_logit = classify_logit(0.0, 0.5, **PROVENANCE)
    check("logit 0 classifies as threshold-equal positive", from_logit.prediction == 1)
    check("sigmoid(0) is 0.5", abs(from_logit.positive_probability - 0.5) < 1e-12)
    check_line_lengths()


def gate_b() -> None:
    section("GATE B: IMAGE INPUT")
    transform = build_val_transform("imagenet")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rgb_path = root / "rgb.tif"
        gray_path = root / "gray.tif"
        rgba_path = root / "rgba.tif"
        upper_path = root / "upper.TIF"
        tiff_path = root / "lower.tiff"
        small_path = root / "small.tif"
        corrupt_path = root / "corrupt.tif"
        png_path = root / "readable.png"
        missing_path = root / "missing.tif"

        save_rgb_tif(rgb_path, (12, 34, 56))
        Image.new("L", (96, 96), 128).save(gray_path, format="TIFF")
        Image.new("RGBA", (96, 96), (10, 20, 30, 255)).save(rgba_path, format="TIFF")
        save_rgb_tif(upper_path, (1, 2, 3))
        save_rgb_tif(tiff_path, (4, 5, 6))
        save_rgb_tif(small_path, (1, 2, 3), size=(32, 32))
        corrupt_path.write_bytes(b"this is not a tiff")
        Image.new("RGB", (96, 96), (9, 8, 7)).save(png_path, format="PNG")
        save_rgb_tif(root / "red.tif", (255, 0, 0))

        rgb = load_image_tensor(rgb_path, transform)
        check(
            "valid 96x96 RGB TIFF passes",
            tuple(rgb.shape) == (3, 96, 96) and rgb.dtype == torch.float32,
        )

        gray = load_image_tensor(gray_path, transform)
        check("96x96 grayscale TIFF converts to RGB CHW", tuple(gray.shape) == (3, 96, 96))

        rgba = load_image_tensor(rgba_path, transform)
        check("96x96 RGBA TIFF converts to RGB CHW", tuple(rgba.shape) == (3, 96, 96))

        upper = load_image_tensor(upper_path, transform)
        check("uppercase .TIF passes", tuple(upper.shape) == (3, 96, 96))

        tiff = load_image_tensor(tiff_path, transform)
        check("lowercase .tiff passes", tuple(tiff.shape) == (3, 96, 96))

        size_failed = False
        try:
            load_image_tensor(small_path, transform)
        except PredictionError as exc:
            size_failed = "32" in str(exc) or "size" in str(exc).lower()
        check("wrong size fails", size_failed)

        corrupt_failed = False
        try:
            load_image_tensor(corrupt_path, transform)
        except PredictionError:
            corrupt_failed = True
        check("corrupt TIFF fails", corrupt_failed)

        ext_failed = False
        try:
            load_image_tensor(png_path, transform)
        except PredictionError as exc:
            ext_failed = "extension" in str(exc).lower()
        check("unsupported extension fails even if PIL-readable", ext_failed)

        missing_failed = False
        try:
            load_image_tensor(missing_path, transform)
        except PredictionError as exc:
            missing_failed = "not found" in str(exc).lower()
        check("missing file fails", missing_failed)

        red = load_image_tensor(root / "red.tif", transform)
        expected_r = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        expected_g = (0.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
        expected_b = (0.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]
        check(
            "ImageNet normalization on known red pixel",
            torch.allclose(
                red[:, 0, 0],
                torch.tensor([expected_r, expected_g, expected_b], dtype=torch.float32),
                rtol=1e-5,
                atol=1e-5,
            ),
            str(red[:, 0, 0].tolist()),
        )
        check(
            "transformed tensor is float32 [3,96,96]",
            red.dtype == torch.float32 and tuple(red.shape) == (3, 96, 96),
        )


def load_canonical(device: torch.device) -> LoadedInference:
    paths = get_paths(Path(__file__).parent)
    checkpoint = paths.checkpoints_dir / f"{CANONICAL_TAG}_best.pt"
    with (
        patch("torch.hub.load_state_dict_from_url", side_effect=_download_boom),
        patch("src.model.apply_initialization", side_effect=_init_boom),
    ):
        return load_inference(checkpoint, device=device)


def gate_c(loaded: LoadedInference) -> None:
    section("GATE C: STRICT OFFLINE CANONICAL REBUILD")
    source = Path(__file__).resolve().parents[1] / "src" / "predict.py"
    text = source.read_text(encoding="utf-8")
    check("library does not import apply_initialization", "apply_initialization" not in text)
    check("library does not call set_seed", "set_seed" not in text)
    check("library does not load config YAML", "load_config" not in text)
    check(
        "canonical checkpoint SHA-256",
        loaded.checkpoint_sha256 == CANONICAL_CHECKPOINT_SHA256,
        loaded.checkpoint_sha256,
    )
    check("model name is resnet18", loaded.model_name == "resnet18")
    check("model_kwargs == {num_classes: 1}", dict(loaded.model_kwargs) == CANONICAL_MODEL_KWARGS)
    check(
        "parameter count is 11,177,025",
        loaded.n_parameters == RESNET18_BINARY_PARAMETER_COUNT,
        f"{loaded.n_parameters:,}",
    )
    check(
        "threshold is finite and in [0, 1]",
        math.isfinite(loaded.threshold) and 0.0 <= loaded.threshold <= 1.0,
    )
    check("canonical threshold is 0.5", loaded.threshold == 0.5, str(loaded.threshold))
    check("canonical normalization is imagenet", loaded.normalization == "imagenet")
    check("model is in eval mode", not loaded.model.training)

    paths = get_paths(Path(__file__).parent)
    _, val_df = load_split(paths.train_split, paths.val_split)
    image_id = str(val_df.iloc[0]["id"])
    image_path = paths.train_images / f"{image_id}.tif"
    before = clone_state(loaded.model)
    predict_image(loaded, image_path)
    after = loaded.model.state_dict()
    state_ok = all(torch.equal(before[key], after[key].detach().cpu()) for key in before)
    check("model state values unchanged by inference", state_ok)
    grads_none = all(parameter.grad is None for parameter in loaded.model.parameters())
    check("parameter gradients remain None", grads_none)

    canonical = paths.checkpoints_dir / f"{CANONICAL_TAG}_best.pt"
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bad_epoch = root / "bad_epoch.pt"
        bad_seed = root / "bad_seed.pt"
        bad_state = root / "bad_state.pt"
        empty_state = root / "empty_state.pt"
        bad_norm = root / "bad_norm.pt"
        corrupt = root / "corrupt.pt"
        sample = root / "sample.tif"
        save_rgb_tif(sample, (8, 9, 10))

        write_mutated_checkpoint(
            canonical,
            bad_epoch,
            lambda payload: payload.__setitem__("epoch", "not-an-epoch"),
        )
        write_mutated_checkpoint(
            canonical,
            bad_seed,
            lambda payload: payload.__setitem__("seed", "not-a-seed"),
        )
        write_mutated_checkpoint(
            canonical,
            bad_state,
            lambda payload: payload.__setitem__("model_state_dict", ["not", "mapping"]),
        )
        write_mutated_checkpoint(
            canonical,
            empty_state,
            lambda payload: payload.__setitem__("model_state_dict", {}),
        )

        def _break_normalization(payload: dict[str, Any]) -> None:
            config = dict(payload["config"])
            data = dict(config["data"])
            data["normalization"] = "not_a_real_preset"
            config["data"] = data
            payload["config"] = config

        write_mutated_checkpoint(canonical, bad_norm, _break_normalization)
        corrupt.write_bytes(b"this is not a torch checkpoint")

        expect_load_failure(bad_epoch, device, "invalid epoch")
        expect_load_failure(bad_seed, device, "invalid seed")
        expect_load_failure(bad_state, device, "non-mapping state_dict")
        expect_load_failure(empty_state, device, "empty state_dict")
        expect_load_failure(corrupt, device, "corrupt checkpoint bytes")

        loaded_bad_norm = load_inference(bad_norm, device=device)
        check(
            "unknown normalization still loads architecture",
            loaded_bad_norm.normalization == "not_a_real_preset",
        )
        norm_failed = raises_prediction_error(
            lambda: predict_image(loaded_bad_norm, sample)
        )
        check("unknown normalization raises PredictionError", norm_failed)

    chw = load_image_tensor(image_path, build_val_transform(loaded.normalization))
    check("canonical CHW contract", tuple(chw.shape) == EXPECTED_CHW)
    dtype_failed = raises_prediction_error(lambda: run_inference(loaded, chw.double()))
    check("run_inference rejects non-float32 input", dtype_failed)
    nan_tensor = chw.clone()
    nan_tensor[0, 0, 0] = float("nan")
    nan_failed = raises_prediction_error(lambda: run_inference(loaded, nan_tensor))
    check("run_inference rejects non-finite input", nan_failed)
    shape_failed = raises_prediction_error(lambda: run_inference(loaded, chw[:, :32, :32]))
    check("run_inference rejects wrong shape", shape_failed)
    ok_result = run_inference(loaded, chw)
    check("run_inference accepts float32 [3,96,96]", ok_result.batch_size == BATCH_SIZE)


def sentinel_rows(paths: Any) -> tuple[Any, list[dict[str, Any]]]:
    _, val_df = load_split(paths.train_split, paths.val_split)
    predictions = read_predictions_csv(paths.metrics_dir / f"{CANONICAL_TAG}_predictions.csv")
    by_id = predictions.set_index("id", drop=False)
    n = len(val_df)
    rows: list[dict[str, Any]] = []
    for index in sentinel_indices(n):
        image_id = str(val_df.iloc[index]["id"])
        start, position, this_size = batch_window(index, n, DEFAULT_ANALYSIS_BATCH_SIZE)
        rows.append(
            {
                "split_index": int(index),
                "id": image_id,
                "path": paths.train_images / f"{image_id}.tif",
                "start": int(start),
                "position": int(position),
                "this_size": int(this_size),
                "reference": by_id.loc[image_id],
            }
        )
    return val_df, rows


def gate_d(loaded: LoadedInference) -> None:
    global batch1_max_logit_delta, batch1_max_prob_delta, cli_json_byte_identical
    section("GATE D: BATCH-SIZE-1 REGRESSION")
    paths = get_paths(Path(__file__).parent)
    _, rows = sentinel_rows(paths)
    check("three Phase 6 sentinels", len(rows) == 3, str(len(rows)))
    expected_sizes = (64, 64, 37)
    for row, expected in zip(rows, expected_sizes, strict=True):
        check(
            f"sentinel {row['split_index']} original window size {expected}",
            row["this_size"] == expected,
            str(row["this_size"]),
        )

    max_logit = 0.0
    max_prob = 0.0
    for row in rows:
        first = predict_image(loaded, row["path"])
        second = predict_image(loaded, row["path"])
        check(
            f"repeated library call equal for {row['id'][:8]}",
            first == second,
        )
        ref_logit = float(row["reference"]["logit"])
        ref_prob = float(row["reference"]["probability"])
        logit_delta = abs(first.logit - ref_logit)
        prob_delta = abs(first.positive_probability - ref_prob)
        max_logit = max(max_logit, logit_delta)
        max_prob = max(max_prob, prob_delta)
        check(
            f"batch-1 logit sanity {row['id'][:8]} <= 1e-2",
            logit_delta <= SENTINEL_BATCH1_LOGIT_SANITY,
            f"{logit_delta:.8g}",
        )
        check(
            f"batch-1 probability sanity {row['id'][:8]} <= 1e-4",
            prob_delta <= SENTINEL_BATCH1_PROB_SANITY,
            f"{prob_delta:.8g}",
        )
        print(
            f"  INFO  batch-1 vs CSV {row['id'][:8]} is not claimed exact parity "
            f"(logit_delta={logit_delta:.8g} prob_delta={prob_delta:.8g})"
        )
    batch1_max_logit_delta = max_logit
    batch1_max_prob_delta = max_prob
    print(f"  INFO  batch-size-1 max |logit| delta: {max_logit:.8g}")
    print(f"  INFO  batch-size-1 max |probability| delta: {max_prob:.8g}")

    script = Path(__file__).resolve().parent / "predict.py"
    sentinel_path = rows[0]["path"]
    command = [
        sys.executable,
        str(script),
        str(sentinel_path),
        "--json",
        "--device",
        "cpu",
    ]
    first_cli = subprocess.run(command, capture_output=True, check=False)
    second_cli = subprocess.run(command, capture_output=True, check=False)
    first_err = first_cli.stderr.decode("utf-8", "replace")[:300]
    second_err = second_cli.stderr.decode("utf-8", "replace")[:300]
    check("first CLI --json exit 0", first_cli.returncode == 0, first_err)
    check("second CLI --json exit 0", second_cli.returncode == 0, second_err)
    cli_json_byte_identical = first_cli.stdout == second_cli.stdout and first_cli.returncode == 0
    check("two independent CLI --json byte-identical stdout", cli_json_byte_identical)
    check("CLI JSON stdout has no banner", first_cli.stdout.startswith(b"{"))


def gate_e(loaded: LoadedInference) -> None:
    global shape_max_logit_delta, shape_max_prob_delta
    section("GATE E: VALIDATION BATCH-SHAPE PARITY")
    from src.dataset import HistopathologyDataset

    paths = get_paths(Path(__file__).parent)
    val_df, rows = sentinel_rows(paths)
    transform = build_val_transform(loaded.normalization)
    dataset = HistopathologyDataset(val_df, paths.train_images, transform)
    max_logit = 0.0
    max_prob = 0.0
    loaded.model.eval()
    with deterministic_cudnn(), torch.inference_mode():
        for row in rows:
            tensors = [dataset[row["start"] + offset][0] for offset in range(row["this_size"])]
            stacked = torch.stack(tensors).to(loaded.device)
            logits = loaded.model(stacked)
            probs = torch.sigmoid(logits)
            position = row["position"]
            replay_logit = float(logits[position, 0].item())
            replay_prob = float(probs[position, 0].item())
            ref_logit = float(row["reference"]["logit"])
            ref_prob = float(row["reference"]["probability"])
            logit_delta = abs(replay_logit - ref_logit)
            prob_delta = abs(replay_prob - ref_prob)
            max_logit = max(max_logit, logit_delta)
            max_prob = max(max_prob, prob_delta)
            check(
                f"same-shape logit |delta| <= 1e-7 window={row['this_size']}",
                logit_delta <= SENTINEL_SAME_SHAPE_TOLERANCE,
                f"{logit_delta:.8g}",
            )
            check(
                f"same-shape probability |delta| <= 1e-7 window={row['this_size']}",
                prob_delta <= SENTINEL_SAME_SHAPE_TOLERANCE,
                f"{prob_delta:.8g}",
            )
    shape_max_logit_delta = max_logit
    shape_max_prob_delta = max_prob
    print(f"  INFO  batch-shape replay max |logit| delta: {max_logit:.8g}")
    print(f"  INFO  batch-shape replay max |probability| delta: {max_prob:.8g}")
    check("production BATCH_SIZE remains 1", BATCH_SIZE == 1)
    check("production EXPECTED_BCHW remains (1, 3, 96, 96)", EXPECTED_BCHW == (1, 3, 96, 96))
    production = predict_image(loaded, rows[0]["path"])
    check("production API still reports batch_size 1", production.batch_size == 1)


def run_cli(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[bytes]:
    script = Path(__file__).resolve().parent / "predict.py"
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        check=False,
        cwd=cwd,
    )


def gate_f(loaded: LoadedInference) -> None:
    section("GATE F: CLI AND FAILURES")
    paths = get_paths(Path(__file__).parent)
    _, rows = sentinel_rows(paths)
    image_path = rows[0]["path"]
    checkpoint = paths.checkpoints_dir / f"{CANONICAL_TAG}_best.pt"
    expected_disclaimers = result_disclaimers(loaded.threshold)

    default_run = run_cli([str(image_path), "--device", "cpu"])
    default_err = default_run.stderr.decode("utf-8", "replace")[:300]
    check("default checkpoint path works", default_run.returncode == 0, default_err)
    human = default_run.stdout.decode("utf-8")
    human_l = human.lower()
    check("human output includes image path meaning", "image" in human_l)
    check("human output includes checkpoint path meaning", "checkpoint" in human_l)
    check("human output includes checkpoint sha", "sha256" in human_l)
    check("human output includes model and epoch", "model" in human_l and "epoch" in human_l)
    check("human output includes normalization", "normalization" in human_l)
    check(
        "human output includes device and batch size",
        "device" in human_l and "batch size" in human_l,
    )
    check("human output includes raw logit", "logit" in human_l)
    check(
        "human output includes positive-class model score",
        "positive-class model score" in human_l,
    )
    check("human output includes threshold", "threshold" in human_l)
    check("human output includes prediction name", "prediction" in human_l)
    check("human output includes metastatic-tissue description", "metastatic tissue" in human_l)
    check(
        "human output labels predicted-class score uncalibrated",
        "predicted-class score (uncalibrated)" in human_l,
    )
    check("human output includes margin", "margin" in human_l)
    check(
        "human output includes generated disclaimers",
        all(item in human for item in expected_disclaimers),
    )
    check(
        "human output does not use untuned-convention wording",
        "untuned reporting convention" not in human_l,
    )
    check(
        "human output does not claim clinical probability",
        "calibrated clinical probabilities" in human,
    )

    explicit = run_cli([str(image_path), "--checkpoint", str(checkpoint), "--device", "cpu"])
    explicit_err = explicit.stderr.decode("utf-8", "replace")[:300]
    check("explicit checkpoint path works", explicit.returncode == 0, explicit_err)

    cpu_run = run_cli([str(image_path), "--device", "cpu", "--json"])
    check("explicit CPU works", cpu_run.returncode == 0)
    if torch.cuda.is_available():
        cuda_run = run_cli([str(image_path), "--device", "cuda"])
        cuda_err = cuda_run.stderr.decode("utf-8", "replace")[:300]
        check("CUDA path works", cuda_run.returncode == 0, cuda_err)
    else:
        print("  SKIP  CUDA path (torch.cuda.is_available() is False)")

    raw_json = cpu_run.stdout.decode("utf-8")
    payload = json.loads(raw_json)
    check("CLI JSON has no timestamp", "timestamp" not in payload)
    check("CLI JSON has no confidence field", "confidence" not in payload)
    check("CLI JSON includes image and checkpoint", "image" in payload and "checkpoint" in payload)
    check(
        "CLI JSON includes generated disclaimers",
        payload.get("disclaimers") == expected_disclaimers,
    )
    check(
        "CLI JSON keys are sorted in object",
        list(payload.keys()) == sorted(payload.keys()),
    )

    invalid_device = run_cli([str(image_path), "--device", "gpu"])
    invalid_err = invalid_device.stderr.decode("utf-8", "replace")
    check("invalid --device exits nonzero", invalid_device.returncode != 0)
    check(
        "invalid --device is argparse, not a traceback",
        "invalid choice" in invalid_err.lower() and "traceback" not in invalid_err.lower(),
        invalid_err[:200],
    )

    missing_image = run_cli([str(paths.root / "does_not_exist.tif"), "--device", "cpu"])
    check("missing image exits nonzero", missing_image.returncode != 0)
    missing_err = missing_image.stderr.lower()
    check(
        "missing image error goes to stderr",
        b"predictionerror" in missing_err or b"not found" in missing_err,
    )

    missing_ckpt = run_cli(
        [
            str(image_path),
            "--checkpoint",
            str(paths.root / "missing_checkpoint.pt"),
            "--device",
            "cpu",
        ]
    )
    check("missing checkpoint exits nonzero", missing_ckpt.returncode != 0)

    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        corrupt = cwd / "corrupt.pt"
        corrupt.write_bytes(b"not a torch checkpoint")
        corrupt_run = run_cli(
            [str(image_path), "--checkpoint", str(corrupt), "--device", "cpu"]
        )
        check("corrupt checkpoint exits nonzero", corrupt_run.returncode != 0)
        check("corrupt checkpoint error goes to stderr", bool(corrupt_run.stderr))

        before = {p.name for p in cwd.iterdir()}
        wrote = run_cli([str(image_path), "--json", "--device", "cpu"], cwd=cwd)
        after = {p.name for p in cwd.iterdir()}
        check(
            "CLI --json from empty cwd writes no files",
            wrote.returncode == 0 and before == after,
            str(after - before),
        )


def gate_g(
    before: dict[str, str],
    after: dict[str, str],
    paths: Any,
    sentinel_paths: list[Path],
) -> None:
    section("GATE G: PROTECTED ARTIFACT HASHES")
    check("protected snapshot key set unchanged", before.keys() == after.keys())
    for key in sorted(before):
        check(f"unchanged {key}", before[key] == after[key] and before[key] != "MISSING")

    train_root = paths.train_images
    test_root = paths.test_images
    if not sentinel_paths:
        check("production sentinel paths are available", False, "none resolved")
    for path in sentinel_paths:
        check(
            f"sentinel {path.name[:8]} is under train_images",
            is_under(path, train_root),
            str(path),
        )
        check(
            f"sentinel {path.name[:8]} is not under test_images",
            not is_under(path, test_root),
            str(path),
        )

    for rel in PRODUCTION_SOURCES:
        text = (paths.root / rel).read_text(encoding="utf-8")
        check(f"{rel} contains no test_images reference", "test_images" not in text)

    leaked = [path for path in opened_image_paths if is_under(path, test_root)]
    check(
        "in-process Image.open stayed off test_images",
        not leaked,
        ", ".join(str(path) for path in leaked[:4]),
    )
    print(
        "  INFO  subprocess CLI image opens are not instrumented. Coverage for CLI "
        "is production-source inspection plus verifier-constructed arguments that "
        "point at train_images sentinels or synthetic temp files only."
    )


def main() -> int:
    print("PHASE 8 STANDALONE INFERENCE VERIFICATION")
    paths = get_paths(Path(__file__).parent)
    before = snapshot_protected(paths)
    unexpected: BaseException | None = None
    Image.open = _tracked_image_open
    try:
        gate_a()
        gate_b()
        device = resolve_device("auto")
        print(f"canonical library device: {device}")
        loaded = load_canonical(device)
        gate_c(loaded)
        gate_d(loaded)
        gate_e(loaded)
        gate_f(loaded)
    except BaseException as exc:
        unexpected = exc
        failures.append(f"unexpected exception: {type(exc).__name__}: {exc}")
        print(f"  FAIL  unexpected exception in {type(exc).__name__}: {exc}")
        traceback.print_exc()
        if isinstance(exc, KeyboardInterrupt):
            raise
    finally:
        Image.open = _original_image_open
        try:
            after = snapshot_protected(paths)
            sentinel_paths: list[Path] = []
            try:
                _, rows = sentinel_rows(paths)
                sentinel_paths = [row["path"] for row in rows]
            except Exception as exc:
                failures.append(f"could not resolve sentinels for Gate G: {exc}")
                print(f"  FAIL  could not resolve sentinels for Gate G: {exc}")
            gate_g(before, after, paths, sentinel_paths)
        except BaseException as exc:
            failures.append(f"Gate G unexpected exception: {type(exc).__name__}: {exc}")
            print(f"  FAIL  Gate G unexpected exception: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            if unexpected is None:
                unexpected = exc
            if isinstance(exc, KeyboardInterrupt):
                raise

    print()
    print("=" * 78)
    if unexpected is not None or failures:
        print(f"{len(failures)} CHECK(S) FAILED:")
        for item in failures:
            print("  -", item)
        return 1
    print("All Phase 8 standalone inference verification gates passed.")
    print(f"batch-size-1 max |logit| delta: {batch1_max_logit_delta:.8g}")
    print(f"batch-size-1 max |probability| delta: {batch1_max_prob_delta:.8g}")
    print(f"batch-shape replay max |logit| delta: {shape_max_logit_delta:.8g}")
    print(f"batch-shape replay max |probability| delta: {shape_max_prob_delta:.8g}")
    print(f"two CLI --json stdout byte-identical: {cli_json_byte_identical}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
