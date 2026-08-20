"""Smoke test for the baseline CNN, plus a GPU memory probe to choose the batch size.

Trains nothing: it runs single forward/backward steps on synthetic tensors to confirm the
model's shape contract, numerical sanity, and memory footprint.

    .\\.venv\\Scripts\\python.exe scripts\\verify_model.py

Exit codes: 0 all passed, 1 at least one failed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.model import build_model, count_parameters  # noqa: E402
from src.utils import IMAGE_CHANNELS, IMAGE_SIZE  # noqa: E402

BATCH = 8
INPUT_SHAPE = (IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(f"{name}: {detail}")


def section(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def run_device_checks(device: torch.device) -> None:
    label = str(device)
    model = build_model("baseline_cnn").to(device)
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
    check(
        f"[{label}] output dtype is float32",
        logits.dtype == torch.float32,
        str(logits.dtype),
    )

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
    """Run one realistic training step and report peak GPU memory."""
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = build_model("baseline_cnn").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    model.train()

    # Two steps: the first allocates optimizer state, the second is steady state.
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


def main() -> int:
    section("BASELINE CNN SMOKE TEST")
    model = build_model("baseline_cnn")
    trainable, total = count_parameters(model)
    print(model)
    print()
    print(f"  trainable parameters: {trainable:,}")
    print(f"  total parameters    : {total:,}")
    check("model instantiates", isinstance(model, nn.Module), type(model).__name__)
    check("all parameters are trainable", trainable == total, f"{trainable:,} of {total:,}")

    # The head must be a bare Linear: a sigmoid inside the model would double-apply it
    # when combined with BCEWithLogitsLoss and silently distort training.
    has_sigmoid = any(isinstance(m, (nn.Sigmoid, nn.LogSigmoid)) for m in model.modules())
    check("model contains no sigmoid (returns raw logits)", not has_sigmoid,
          "output layer is nn.Linear")

    section("CPU")
    run_device_checks(torch.device("cpu"))

    if torch.cuda.is_available():
        section("CUDA")
        run_device_checks(torch.device("cuda:0"))

        section("GPU MEMORY PROBE (choosing batch size)")
        props = torch.cuda.get_device_properties(0)
        total_vram = props.total_memory
        print(f"  device     : {props.name}")
        print(f"  total VRAM : {total_vram / 1024**3:.2f} GiB")
        print()
        for batch_size in (32, 64, 128):
            stats = probe_memory(batch_size)
            pct = stats["peak_reserved"] / total_vram * 100
            print(f"  batch={batch_size:<4} peak allocated {stats['peak_allocated'] / 1024**2:7.1f} MiB"
                  f"   peak reserved {stats['peak_reserved'] / 1024**2:7.1f} MiB"
                  f"   ({pct:.1f}% of VRAM)")
            if batch_size == 64:
                check(
                    "batch_size=64 fits comfortably in VRAM",
                    pct < 50,
                    f"{pct:.1f}% of VRAM reserved at peak",
                )
    else:
        print("\nCUDA not available; GPU checks skipped.")
        failures.append("CUDA unavailable")

    section("RESULT")
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED:")
        for item in failures:
            print("  -", item)
        return 1
    print("All model checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
