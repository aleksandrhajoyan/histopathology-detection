"""Verification gates for Phase 9 error analysis.

Trains nothing. Does not launch the canonical 44,005-patch run.

    .\\.venv\\Scripts\\python.exe scripts\\verify_error_analysis.py
    .\\.venv\\Scripts\\python.exe scripts\\verify_error_analysis.py --skip-smoke
    .\\.venv\\Scripts\\python.exe scripts\\verify_error_analysis.py --skip-eval-regression

Exit codes: 0 all passed, 1 at least one failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.error_analysis import (  # noqa: E402
    CANONICAL_TAG,
    DEFAULT_ANALYSIS_BATCH_SIZE,
    PIXEL_STD_BINS,
    PREDICTION_COLUMNS,
    assign_columns,
    batch_window,
    compare_gate0,
    error_type,
    low_texture_negative_rates,
    predicted_class_score,
    rank_gallery,
    raw_pixel_stats,
    read_predictions_csv,
    sentinel_indices,
    write_predictions_csv,
)
from src.metrics import compute_binary_metrics  # noqa: E402
from src.utils import deterministic_cudnn, get_paths, sha256_file  # noqa: E402

SMOKE_TAG = "smoke_error_analysis"
SMOKE_LIMIT = 257
CANONICAL_EVAL_SHA256 = "2bc97976f852dd719b7ed3236e968951bb8c73d42bb69ddfef30adecf9429579"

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


def synthetic_frame() -> pd.DataFrame:
    # Mix of error types, including low-texture negatives (std < 20) that are TN.
    rows = []
    # TN low texture
    rows.append(_row("a" * 40, 0, logit=-4.0, pixel_std=5.0, err_hint="TN"))
    # TN not low texture
    rows.append(_row("b" * 40, 0, logit=-3.0, pixel_std=40.0, err_hint="TN"))
    # FP not low texture
    rows.append(_row("c" * 40, 0, logit=3.0, pixel_std=45.0, err_hint="FP"))
    # TP
    rows.append(_row("d" * 40, 1, logit=4.0, pixel_std=50.0, err_hint="TP"))
    # FN
    rows.append(_row("e" * 40, 1, logit=-3.0, pixel_std=48.0, err_hint="FN"))
    frame = pd.DataFrame(rows)
    return assign_columns(frame)


def _row(image_id: str, label: int, *, logit: float, pixel_std: float, err_hint: str) -> dict:
    probability = float(1.0 / (1.0 + np.exp(-logit)))
    return {
        "id": image_id,
        "label": label,
        "logit": logit,
        "probability": probability,
        "pixel_mean": 100.0,
        "pixel_std": pixel_std,
        "center_mean": 101.0,
        "center_std": pixel_std,
        "border_mean": 99.0,
        "border_std": pixel_std,
        "low_texture": int(pixel_std < 20),
        "pixel_sha256": hashlib.sha256(image_id.encode()).hexdigest(),
        "err_hint": err_hint,
    }


def check_units() -> None:
    section("SYNTHETIC UNITS")
    check("TN mapping", error_type(0, 0) == "TN")
    check("FP mapping", error_type(0, 1) == "FP")
    check("FN mapping", error_type(1, 0) == "FN")
    check("TP mapping", error_type(1, 1) == "TP")
    score = predicted_class_score(0.2)
    check("predicted_class_score is max(p, 1-p)", abs(score - 0.8) < 1e-12, str(score))
    check("confidence is not a column name", "confidence" not in PREDICTION_COLUMNS)
    check("predicted_class_score is a column", "predicted_class_score" in PREDICTION_COLUMNS)

    rgb = np.zeros((96, 96, 3), dtype=np.uint8)
    rgb[32:64, 32:64] = 10
    stats = raw_pixel_stats(rgb)
    check("low_texture on near-blank patch", stats["low_texture"] is True, str(stats["pixel_std"]))
    check("pixel_sha256 is 64 hex chars", len(stats["pixel_sha256"]) == 64)

    check("sentinel n=5", sentinel_indices(5) == (0, 2, 4), str(sentinel_indices(5)))
    check("sentinel n=44005 middle", sentinel_indices(44005)[1] == 22002)
    check(
        "batch window first of 44005",
        batch_window(0, 44005, DEFAULT_ANALYSIS_BATCH_SIZE) == (0, 0, 64),
        str(batch_window(0, 44005)),
    )
    check(
        "batch window middle of 44005",
        batch_window(22002, 44005, DEFAULT_ANALYSIS_BATCH_SIZE) == (21952, 50, 64),
        str(batch_window(22002, 44005)),
    )
    check(
        "batch window last of 44005 is remainder 37, not batch=1",
        batch_window(44004, 44005, DEFAULT_ANALYSIS_BATCH_SIZE) == (43968, 36, 37),
        str(batch_window(44004, 44005)),
    )
    check(
        "batch window last of 257 is remainder 1",
        batch_window(256, 257, DEFAULT_ANALYSIS_BATCH_SIZE) == (256, 0, 1),
        str(batch_window(256, 257)),
    )

    frame = synthetic_frame()
    check("synthetic error types", set(frame["error_type"]) == {"TN", "FP", "FN", "TP"})
    rates = low_texture_negative_rates(frame)
    check(
        "FP rate among LT negatives is 0",
        rates["fp_rate_given_low_texture"] == 0.0,
        str(rates["fp_rate_given_low_texture"]),
    )
    check(
        "FP rate among not-LT negatives is 0.5",
        abs(rates["fp_rate_given_not_low_texture"] - 0.5) < 1e-12,
        str(rates["fp_rate_given_not_low_texture"]),
    )
    check("finite risk ratio", rates["fp_risk_ratio_kind"] == "finite")
    check(
        "synthetic LT positives total is 0, not an FN alias",
        rates["n_low_texture_positives"] == 0
        and rates["fn_low_texture"] == 0
        and rates["tp_low_texture"] == 0,
        str(
            {
                "n": rates["n_low_texture_positives"],
                "fn": rates["fn_low_texture"],
                "tp": rates["tp_low_texture"],
            }
        ),
    )
    check(
        "synthetic not-LT positives are 2 = 1 FN + 1 TP",
        rates["n_not_low_texture_positives"] == 2
        and rates["fn_not_low_texture"] == 1
        and rates["tp_not_low_texture"] == 1
        and rates["fn_low_texture"] + rates["fn_not_low_texture"] == 1
        and rates["tp_low_texture"] + rates["tp_not_low_texture"] == 1,
        str(
            {
                "n_not": rates["n_not_low_texture_positives"],
                "fn_not": rates["fn_not_low_texture"],
                "tp_not": rates["tp_not_low_texture"],
            }
        ),
    )
    check(
        "zero LT positives leaves FN RR undefined, not a crash",
        rates["fn_risk_ratio_kind"] == "undefined" and rates["fn_risk_ratio"] is None,
        rates["fn_risk_ratio_note"],
    )
    check(
        "positive FN rates marked descriptive follow-up",
        "Not a significance test" in rates["positive_fn_rates_note"]
        and "not proof of shortcut" in rates["positive_fn_rates_note"],
    )

    mixed = frame.copy()
    mixed.loc[mixed["id"] == "d" * 40, "low_texture"] = 1  # TP
    mixed.loc[mixed["id"] == "e" * 40, "low_texture"] = 1  # FN
    mixed_rates = low_texture_negative_rates(mixed)
    check(
        "LT positives split into FN and TP",
        mixed_rates["n_low_texture_positives"] == 2
        and mixed_rates["fn_low_texture"] == 1
        and mixed_rates["tp_low_texture"] == 1
        and mixed_rates["fn_low_texture"] + mixed_rates["tp_low_texture"]
        == mixed_rates["n_low_texture_positives"],
        str(
            {
                "n": mixed_rates["n_low_texture_positives"],
                "fn": mixed_rates["fn_low_texture"],
                "tp": mixed_rates["tp_low_texture"],
            }
        ),
    )
    check(
        "mixed not-LT positives are zero",
        mixed_rates["n_not_low_texture_positives"] == 0
        and mixed_rates["fn_not_low_texture"] == 0
        and mixed_rates["tp_not_low_texture"] == 0,
    )
    check(
        "zero not-LT positives leaves FN RR undefined",
        mixed_rates["fn_risk_ratio_kind"] == "undefined" and mixed_rates["fn_risk_ratio"] is None,
        mixed_rates["fn_risk_ratio_note"],
    )

    finite_fn = frame.copy()
    finite_fn.loc[finite_fn["id"] == "e" * 40, "low_texture"] = 1  # FN, LT
    finite_fn.loc[finite_fn["id"] == "d" * 40, "probability"] = 0.1  # TP -> FN, not LT
    finite_fn = assign_columns(finite_fn)
    finite_fn_rates = low_texture_negative_rates(finite_fn)
    check(
        "finite positive FN RR when both groups have positives",
        finite_fn_rates["fn_rate_given_low_texture_positive"] == 1.0
        and finite_fn_rates["fn_rate_given_not_low_texture_positive"] == 1.0
        and finite_fn_rates["fn_risk_ratio_kind"] == "finite"
        and abs(finite_fn_rates["fn_risk_ratio"] - 1.0) < 1e-12
        and finite_fn_rates["fn_low_texture"] + finite_fn_rates["fn_not_low_texture"] == 2,
        str(finite_fn_rates),
    )

    empty_lt = frame.copy()
    empty_lt.loc[empty_lt["low_texture"] == 1, "label"] = 1
    empty_lt = assign_columns(empty_lt)
    # Force zero LT negatives
    empty_lt["low_texture"] = 0
    empty_lt.loc[empty_lt["label"] == 0, "error_type"] = "TN"
    rates_undef = low_texture_negative_rates(empty_lt)
    check(
        "zero LT negatives is not a crash",
        rates_undef["fp_risk_ratio_kind"] == "undefined",
        rates_undef["fp_risk_ratio_note"],
    )
    check("RR is JSON null (None)", rates_undef["fp_risk_ratio"] is None)

    infinite = frame.copy()
    infinite["low_texture"] = 0
    infinite.loc[infinite["id"] == "a" * 40, "low_texture"] = 1
    infinite.loc[infinite["id"] == "a" * 40, "label"] = 0
    infinite.loc[infinite["id"] == "a" * 40, "probability"] = 0.9
    infinite = assign_columns(infinite)
    # Make all not-LT negatives TN (no FP)
    infinite.loc[(infinite["label"] == 0) & (infinite["low_texture"] == 0), "probability"] = 0.1
    infinite = assign_columns(infinite)
    rates_inf = low_texture_negative_rates(infinite)
    check(
        "zero denominator FP rate records infinite, does not raise",
        rates_inf["fp_risk_ratio_kind"] == "infinite" and rates_inf["fp_risk_ratio"] is None,
        str(rates_inf),
    )

    ranked = rank_gallery(frame, "FN", descending_margin=True)
    check("gallery ranks only the requested error type", set(ranked["error_type"]) <= {"FN"})
    weights = np.full(4, 0.25)
    hist, _edges = np.histogram(
        np.array([5.0, 10.0, 40.0, 50.0]),
        bins=PIXEL_STD_BINS,
        range=(0.0, 80.0),
        weights=weights,
    )
    check("within-group pixel_std bin fractions sum to 1", abs(float(hist.sum()) - 1.0) < 1e-12, str(hist.sum()))
    check("pixel_std figure keeps 30 bins", PIXEL_STD_BINS == 30)


def check_csv_roundtrip(tmp_dir: Path) -> None:
    section("CSV ROUND-TRIP")
    frame = synthetic_frame()[list(PREDICTION_COLUMNS)]
    path = tmp_dir / "roundtrip.csv"
    write_predictions_csv(frame, path)
    text = path.read_text(encoding="utf-8")
    check("CSV has no # preamble", not text.lstrip().startswith("#"))
    loaded = read_predictions_csv(path)
    check("columns match the locked list", list(loaded.columns) == list(PREDICTION_COLUMNS))
    check("id values remain hex strings", loaded["id"].map(len).eq(40).all())
    check("no confidence column after reload", "confidence" not in loaded.columns)
    original = frame.sort_values("id", kind="mergesort").reset_index(drop=True)
    loaded = loaded.reset_index(drop=True)
    logit_delta = (original["logit"].to_numpy() - loaded["logit"].to_numpy()).max()
    check(".17g logit round-trip within 1e-15", float(abs(logit_delta)) < 1e-15, str(logit_delta))


def check_gate0_helper() -> None:
    section("GATE 0 HELPER")
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])
    metrics = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    reference = {
        "metrics": metrics.to_dict(),
        "val_loss": 0.5,
        "predicted_positive_rate": float((y_prob >= 0.5).mean()),
    }
    ok = compare_gate0(
        reference=reference,
        metrics=metrics,
        val_loss=0.5,
        predicted_positive_rate=float((y_prob >= 0.5).mean()),
        loss_tolerance=1e-10,
        metric_tolerance=1e-12,
    )
    check("identical metrics pass Gate 0", ok == [], str(ok))
    bad = compare_gate0(
        reference=reference,
        metrics=metrics,
        val_loss=0.5 + 1e-6,
        predicted_positive_rate=float((y_prob >= 0.5).mean()),
        loss_tolerance=1e-10,
        metric_tolerance=1e-12,
    )
    check("loss mismatch is reported", any("val_loss" in item for item in bad), str(bad))


def check_imports(paths) -> None:
    section("IMPORT CONTRACTS")
    eval_src = (paths.root / "scripts" / "evaluate_baseline.py").read_text(encoding="utf-8")
    analyze_src = (paths.root / "scripts" / "analyze_errors.py").read_text(encoding="utf-8")
    lib_src = (paths.root / "src" / "error_analysis.py").read_text(encoding="utf-8")
    utils_src = (paths.root / "src" / "utils.py").read_text(encoding="utf-8")
    check(
        "evaluate_baseline.py does not define deterministic_cudnn",
        "def deterministic_cudnn" not in eval_src,
    )
    check(
        "evaluate_baseline.py imports deterministic_cudnn from src.utils",
        "from src.utils import deterministic_cudnn" in eval_src,
    )
    check(
        "analyze_errors.py imports deterministic_cudnn from src.utils",
        "deterministic_cudnn" in analyze_src and "src.utils" in analyze_src,
    )
    check("src.utils defines deterministic_cudnn", "def deterministic_cudnn" in utils_src)
    check("analyze_errors.py does not call apply_initialization", "apply_initialization" not in analyze_src)
    check("analyze_errors.py does not emit inference_batch_size", '"inference_batch_size"' not in analyze_src)
    check("src/error_analysis.py does not call apply_initialization", "apply_initialization" not in lib_src)
    check("same context manager object", deterministic_cudnn.__module__ == "src.utils")

    sys.path.insert(0, str(paths.root / "scripts"))
    import evaluate_baseline as eval_mod  # noqa: E402

    check(
        "evaluator uses the src.utils context manager",
        eval_mod.deterministic_cudnn is deterministic_cudnn,
    )


def check_eval_regression(paths) -> None:
    section("EVALUATOR REGRESSION (pretrained_resnet18 SHA)")
    eval_path = paths.metrics_dir / f"{CANONICAL_TAG}_evaluation.json"
    before = sha256_file(eval_path) if eval_path.is_file() else None
    check(
        "committed evaluation SHA is the recorded canonical hash",
        before == CANONICAL_EVAL_SHA256,
        str(before),
    )
    command = [
        sys.executable,
        str(paths.root / "scripts" / "evaluate_baseline.py"),
        "--tag",
        CANONICAL_TAG,
    ]
    print(f"  $ {' '.join(command[1:])}")
    completed = subprocess.run(command, cwd=paths.root, capture_output=True, text=True)
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr)
    check("evaluate_baseline.py exits 0", completed.returncode == 0, str(completed.returncode))
    after = sha256_file(eval_path)
    check("evaluation JSON SHA-256 unchanged", after == CANONICAL_EVAL_SHA256, after)


def check_cli_refusals(paths) -> None:
    section("CLI REFUSALS")
    command = [
        sys.executable,
        str(paths.root / "scripts" / "analyze_errors.py"),
        "--tag",
        CANONICAL_TAG,
        "--limit-val",
        "8",
    ]
    completed = subprocess.run(command, cwd=paths.root, capture_output=True, text=True)
    check(
        "canonical tag + --limit-val is refused",
        completed.returncode != 0 and "Refusing --limit-val" in completed.stderr + completed.stdout,
        completed.stderr[-200:] + completed.stdout[-200:],
    )
    command = [
        sys.executable,
        str(paths.root / "scripts" / "analyze_errors.py"),
        "--tag",
        "other_tag",
    ]
    completed = subprocess.run(command, cwd=paths.root, capture_output=True, text=True)
    check(
        "full val under a non-canonical tag is refused",
        completed.returncode != 0 and "pretrained_resnet18" in completed.stderr + completed.stdout,
        completed.stderr[-200:],
    )


def canonical_artifact_hashes(paths) -> dict[str, str | None]:
    csv = paths.metrics_dir / f"{CANONICAL_TAG}_predictions.csv"
    summary = paths.metrics_dir / f"{CANONICAL_TAG}_error_summary.json"
    return {
        "csv": sha256_file(csv) if csv.is_file() else None,
        "summary": sha256_file(summary) if summary.is_file() else None,
    }


def run_smoke(paths, *, canonical_before: dict[str, str | None]) -> None:
    section(f"PARTIAL SMOKE ({SMOKE_LIMIT} val rows, tag {SMOKE_TAG})")
    command = [
        sys.executable,
        str(paths.root / "scripts" / "analyze_errors.py"),
        "--tag",
        SMOKE_TAG,
        "--limit-val",
        str(SMOKE_LIMIT),
        "--force",
        "--num-workers",
        "0",
    ]
    print(f"  $ {' '.join(command[1:])}")
    completed = subprocess.run(command, cwd=paths.root, capture_output=True, text=True)
    combined = completed.stdout + completed.stderr
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr)
    check("smoke exits 0", completed.returncode == 0, str(completed.returncode))
    check("smoke marks Gate 0 skipped", "NON-CANONICAL: Gate 0 skipped" in combined)
    check("smoke does not claim Gate 0 PASS", "Gate 0 PASS" not in completed.stdout)
    csv_path = paths.metrics_dir / f"{SMOKE_TAG}_predictions.csv"
    summary_path = paths.metrics_dir / f"{SMOKE_TAG}_error_summary.json"
    check("smoke wrote predictions CSV", csv_path.is_file())
    check("smoke wrote summary JSON", summary_path.is_file())
    after_canonical = canonical_artifact_hashes(paths)
    check(
        "smoke did not alter canonical predictions CSV",
        after_canonical["csv"] == canonical_before["csv"],
        f"{canonical_before['csv']} -> {after_canonical['csv']}",
    )
    check(
        "smoke did not alter canonical error summary",
        after_canonical["summary"] == canonical_before["summary"],
        f"{canonical_before['summary']} -> {after_canonical['summary']}",
    )
    if csv_path.is_file():
        loaded = read_predictions_csv(csv_path)
        check("smoke CSV has 257 rows", len(loaded) == SMOKE_LIMIT, str(len(loaded)))
        check("smoke CSV has no confidence column", "confidence" not in loaded.columns)
        text = csv_path.read_text(encoding="utf-8")
        check("smoke CSV has no # preamble", not text.startswith("#"))
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        check("summary mode is smoke", summary.get("mode") == "smoke")
        check("provenance includes CSV SHA", len(summary["provenance"]["predictions_csv_sha256"]) == 64)
        check("summary has no timestamp key", "timestamp" not in summary and "created_at" not in summary)
        check(
            "Gate 0 recorded as skipped",
            summary["provenance"]["gate0"]["ran"] is False,
        )
        check("Gate S ran on the subset", summary["provenance"]["gate_s"]["passed"] is True)
        records = summary["provenance"]["gate_s"]["records"]
        check("Gate S recorded three sentinels", len(records) == 3, str(len(records)))
        last = records[-1]
        remainder = SMOKE_LIMIT % DEFAULT_ANALYSIS_BATCH_SIZE
        check(
            "last smoke sentinel replays the remainder batch, not a dedicated batch=1 gate",
            last["replay_batch_size"] == remainder,
            str(last.get("replay_batch_size")),
        )
        check(
            "last original_inference_batch_size equals remainder",
            last.get("original_inference_batch_size") == remainder,
            str(last.get("original_inference_batch_size")),
        )
        check(
            "last original_inference_batch_size equals replay_batch_size",
            last.get("original_inference_batch_size") == last.get("replay_batch_size"),
        )
        check(
            "last configured_batch_size is 64",
            last.get("configured_batch_size") == DEFAULT_ANALYSIS_BATCH_SIZE,
            str(last.get("configured_batch_size")),
        )
        check("inference_batch_size field is absent", "inference_batch_size" not in last)
        check("first smoke sentinel replays a full batch of 64", records[0]["replay_batch_size"] == 64)
        check(
            "first original_inference_batch_size is 64",
            records[0].get("original_inference_batch_size") == DEFAULT_ANALYSIS_BATCH_SIZE,
            str(records[0].get("original_inference_batch_size")),
        )
        check(
            "every sentinel original_inference_batch_size equals replay_batch_size",
            all(
                row.get("original_inference_batch_size") == row.get("replay_batch_size")
                for row in records
            ),
        )
        check(
            "batch=1 is diagnostic only",
            all(row.get("batch1_is_diagnostic_only") is True for row in records),
        )
        check(
            "acceptance uses same-shape deltas",
            all("same_shape_probability_delta" in row for row in records),
        )
        lt = summary["low_texture"]
        check(
            "smoke LT positives partition FN+TP",
            lt["fn_low_texture"] + lt["tp_low_texture"] == lt["n_low_texture_positives"],
            str(
                {
                    "n": lt["n_low_texture_positives"],
                    "fn": lt["fn_low_texture"],
                    "tp": lt["tp_low_texture"],
                }
            ),
        )
        n_fn = int((loaded["error_type"] == "FN").sum())
        n_tp = int((loaded["error_type"] == "TP").sum())
        check(
            "smoke LT split recovers total FN and TP",
            lt["fn_low_texture"] + lt["fn_not_low_texture"] == n_fn
            and lt["tp_low_texture"] + lt["tp_not_low_texture"] == n_tp
            and lt["n_low_texture_positives"] + lt["n_not_low_texture_positives"] == n_fn + n_tp,
            str(
                {
                    "fn": n_fn,
                    "tp": n_tp,
                    "lt_pos": lt["n_low_texture_positives"],
                    "not_lt_pos": lt["n_not_low_texture_positives"],
                }
            ),
        )
        check(
            "smoke records descriptive-follow-up FN rates",
            "fn_rate_given_low_texture_positive" in lt
            and "Not a significance test" in lt["positive_fn_rates_note"],
        )


def cleanup_smoke(paths, *, canonical_before: dict[str, str | None]) -> None:
    section("SMOKE CLEANUP")
    from src.error_analysis import protected_analysis_artifacts

    leftover = []
    for path in protected_analysis_artifacts(paths, SMOKE_TAG):
        if path.exists():
            path.unlink()
            print(f"  removed {path.relative_to(paths.root)}")
        if path.exists():
            leftover.append(path)
    check("no smoke error-analysis artifacts remain", not leftover, str(leftover))
    after_cleanup = canonical_artifact_hashes(paths)
    check(
        "smoke cleanup did not alter canonical predictions CSV",
        after_cleanup["csv"] == canonical_before["csv"],
        f"{canonical_before['csv']} -> {after_cleanup['csv']}",
    )
    check(
        "smoke cleanup did not alter canonical error summary",
        after_cleanup["summary"] == canonical_before["summary"],
        f"{canonical_before['summary']} -> {after_cleanup['summary']}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--skip-eval-regression", action="store_true")
    args = parser.parse_args()
    paths = get_paths(Path(__file__).parent)

    print("=" * 74)
    print("PHASE 9 ERROR ANALYSIS VERIFICATION")
    print("=" * 74)

    check_units()
    tmp = paths.metrics_dir / "_error_analysis_roundtrip.csv"
    paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    try:
        check_csv_roundtrip(paths.metrics_dir)
    finally:
        tmp.unlink(missing_ok=True)
        leftover = paths.metrics_dir / "roundtrip.csv"
        leftover.unlink(missing_ok=True)
    check_gate0_helper()
    check_imports(paths)
    check_cli_refusals(paths)

    if not args.skip_eval_regression:
        check_eval_regression(paths)
    else:
        print("\nSkipping evaluator regression.")

    if not args.skip_smoke:
        canonical_before = canonical_artifact_hashes(paths)
        run_smoke(paths, canonical_before=canonical_before)
        cleanup_smoke(paths, canonical_before=canonical_before)
    else:
        print("\nSkipping partial smoke.")

    section("RESULT")
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED:")
        for item in failures:
            print("  -", item)
        return 1
    print("All Phase 9 verification checks passed.")
    print("Canonical 44,005-patch error analysis is NOT launched by this script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
