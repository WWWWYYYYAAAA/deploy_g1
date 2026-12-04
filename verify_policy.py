#!/usr/bin/env python3
"""Offline four-thread ONNX check and optional multi-step TorchScript parity.

This script never imports the Unitree SDK or connects to a robot. Run using a
Python environment containing numpy/onnxruntime, and torch for ``--torchscript``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

try:
    from .cane_policy import CanePolicy, ObservationHistory, INPUT_SHAPES
except ImportError:
    from cane_policy import CanePolicy, ObservationHistory, INPUT_SHAPES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    models = Path(__file__).resolve().parent / "models"
    parser.add_argument("model", type=Path, nargs="?", default=models / "policy_model_20000.onnx",
                        help="ONNX model (defaults to bundled models/policy_model_20000.onnx)")
    parser.add_argument("--torchscript", type=Path, nargs="?", const=models / "policy_model_20000.pt",
                        help="Compare TorchScript; defaults to bundled .pt when no path is supplied")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    if args.steps < 100:
        parser.error("--steps must be at least 100 to exercise the full 90-token cache")
    policy = CanePolicy(args.model)
    policy.warmup()
    history = ObservationHistory()
    jit = None
    if args.torchscript:
        import torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        jit = torch.jit.load(str(args.torchscript), map_location="cpu").eval()
        jit.reset()

    rng = np.random.default_rng(123)
    errors = np.zeros(4, dtype=np.float64)
    latency = []
    reset_at = args.steps - 10
    for step in range(args.steps):
        if step == reset_at:
            policy.reset()
            history.reset()
            if jit is not None:
                jit.reset()
        # Repeatable varied sensor-like samples exercise history and all states.
        frame = (rng.standard_normal(97) * 0.1).astype(np.float32)
        frame[5] = -1.0
        frame[9] = 0.0  # The fourth command, desired waist yaw, stays zero.
        obs = history.append(frame)
        started = time.perf_counter_ns()
        action = policy.infer(obs)
        latency.append((time.perf_counter_ns() - started) / 1e6)
        if jit is not None:
            with torch.inference_mode():
                expected = jit(torch.from_numpy(obs)).numpy()[0]
            pairs = ((action, expected), (policy.cache, jit.cache.numpy()),
                     (policy.h_in, jit.hidden_state.numpy()),
                     (policy.height_in, jit.previous_height.numpy()))
            for index, (actual, reference) in enumerate(pairs):
                errors[index] = max(errors[index], float(np.abs(actual - reference).max()))
                np.testing.assert_allclose(actual, reference, atol=2e-4, rtol=2e-4)

    snapshot = policy.snapshot()
    if not np.any(snapshot["cache"]) or not np.any(snapshot["height_in"]):
        raise AssertionError("Policy did not retain populated recurrent state")
    policy.reset()
    for name in ("cache", "h_in", "height_in"):
        if np.count_nonzero(getattr(policy, name)):
            raise AssertionError(f"reset did not clear {name}")
    if not np.any(snapshot["cache"]):
        raise AssertionError("snapshot aliased live state")

    report = {
        "model": str(policy.model_path),
        "model_sha256": policy.model_sha256,
        "steps": args.steps,
        "reset_at": reset_at,
        "input_shapes": INPUT_SHAPES,
        "onnx_threads": {"intra_op": 4, "inter_op": 1, "execution": "sequential"},
        "latency_ms_p50_p95_p99_max": dict(zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(latency[10:], (50, 95, 99, 100)).tolist(),
        )),
        "torchscript_parity": jit is not None,
        "max_absolute_error": dict(zip(
            ("actions", "cache", "hidden", "height"), errors.tolist(),
        )) if jit is not None else None,
        "state_reset_and_snapshot": "passed",
        "note": "Offline host timings; verify deadlines separately on the deployment computer.",
    }
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
