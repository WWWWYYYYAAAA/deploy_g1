"""CPU inference contract for the exported G1 cane V6 policy.

Only the 50 Hz inference worker owns these objects. The 500 Hz command sender
must never run inference, shift observation history, or mutate recurrent state.
The exported model already includes the learned observation normalization.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np


FRAME_DIM = 97
HISTORY_FRAMES = 12
OBSERVATION_DIM = FRAME_DIM * HISTORY_FRAMES
ACTION_DIM = 29
FRAME_LAYOUT = (
    "imu_ang_vel[3],projected_gravity[3],policy_command[4],joint_pos_rel[29],"
    "joint_vel_rel[29],last_action[29]"
)
INPUT_SHAPES = {
    "obs": (1, OBSERVATION_DIM),
    "cache": (1, 90, 55),
    "h_in": (1, 1, 350),
    "height_in": (1, 160),
}
OUTPUT_SHAPES = {
    "actions": (1, ACTION_DIM),
    "cache_out": (1, 90, 55),
    "h_out": (1, 1, 350),
    "height_out": (1, 160),
}


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, received {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return np.ascontiguousarray(result)


def projected_gravity_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Rotate world gravity (0, 0, -1) into this quaternion's body frame.

    Training uses the pelvis quaternion here, even when its gyro sensor is on
    another body. The caller is responsible for providing the pelvis attitude.
    """
    q = _array(quaternion, (4,), "quaternion").astype(np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-6:
        raise ValueError("Quaternion norm is zero")
    w, x, y, z = q / norm
    return np.array((2 * (w * y - x * z), -2 * (w * x + y * z),
                     2 * (x * x + y * y) - 1), dtype=np.float32)


def compose_observation(
    angular_velocity: np.ndarray,
    projected_gravity: np.ndarray,
    command: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    previous_action: np.ndarray,
    default_q: np.ndarray,
) -> np.ndarray:
    """Build one raw physical-unit frame; no training noise or normalization.

    All joint arrays use the model's 29-joint order (the standard G1 SDK order
    for this export). ``previous_action`` is the preceding raw model output,
    before action scaling, joint clipping, and any waist target override.
    The training default joint velocity is zero.
    """
    return np.concatenate((
        _array(angular_velocity, (3,), "angular_velocity"),
        _array(projected_gravity, (3,), "projected_gravity"),
        _array(command, (4,), "command"),
        _array(q, (ACTION_DIM,), "q") - _array(default_q, (ACTION_DIM,), "default_q"),
        _array(dq, (ACTION_DIM,), "dq"),
        _array(previous_action, (ACTION_DIM,), "previous_action"),
    ))


class ObservationHistory:
    """Twelve oldest-to-newest frames, with training's first-frame backfill."""

    def __init__(self) -> None:
        self.frames = np.zeros((HISTORY_FRAMES, FRAME_DIM), dtype=np.float32)
        self.initialized = False

    def reset(self) -> None:
        self.frames.fill(0)
        self.initialized = False

    def append(self, frame: np.ndarray) -> np.ndarray:
        frame = _array(frame, (FRAME_DIM,), "frame")
        if self.initialized:
            self.frames[:-1] = self.frames[1:]
            self.frames[-1] = frame
        else:
            # mjlab CircularBuffer backfills every slot after an episode reset.
            # This differs deliberately from the zero-padded latent cache.
            self.frames[:] = frame
            self.initialized = True
        return self.frames.reshape(1, OBSERVATION_DIM).copy()

    def snapshot(self) -> np.ndarray:
        return self.frames.copy()


class CanePolicy:
    """Stateful ONNX wrapper; call exactly once per new 50 Hz policy sample.

    All three model state outputs are fed back at the next step. Cache stores
    90 complete context tokens; height stores the previous predicted map, never
    an external terrain measurement. Reset when starting a new policy episode,
    including after damping/reinitialization. Snapshots are diagnostic only;
    physical time has advanced after a restart, so there is no restore method.
    """

    def __init__(self, model_path: str | Path) -> None:
        # Keep importing observation helpers possible without ONNX Runtime.
        import onnxruntime as ort

        self.model_path = Path(model_path).expanduser().resolve(strict=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Avoid idle inference workers competing with the 500 Hz sender.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._validate_schema(self.session.get_inputs(), INPUT_SHAPES, "input")
        self._validate_schema(self.session.get_outputs(), OUTPUT_SHAPES, "output")
        self.metadata = dict(self.session.get_modelmeta().custom_metadata_map)
        required = {
            "task_version": "cane_v6",
            "history_frame_order": "oldest_to_newest",
            "observation_frame_layout": FRAME_LAYOUT,
            "policy_state_inputs": "cache,h_in,height_in",
            "policy_state_outputs": "cache_out,h_out,height_out",
        }
        for key, expected in required.items():
            if self.metadata.get(key) != expected:
                raise ValueError(f"Model metadata {key!r} must be {expected!r}")
        if float(self.metadata.get("control_dt", "nan")) != 0.02:
            raise ValueError("Model control_dt must be 0.02 s (50 Hz)")
        digest = hashlib.sha256()
        with self.model_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        self.model_sha256 = digest.hexdigest()
        self.reset()

    @staticmethod
    def _validate_schema(entries: list, expected: dict, kind: str) -> None:
        actual = {entry.name: entry for entry in entries}
        if set(actual) != set(expected):
            raise ValueError(f"Unexpected model {kind} names: {sorted(actual)}")
        for name, shape in expected.items():
            entry = actual[name]
            if tuple(entry.shape) != shape or entry.type != "tensor(float)":
                raise ValueError(
                    f"Model {kind} {name!r} must be float32 {shape}, "
                    f"received {entry.type} {entry.shape}"
                )

    def reset(self) -> None:
        self.cache = np.zeros(INPUT_SHAPES["cache"], dtype=np.float32)
        self.h_in = np.zeros(INPUT_SHAPES["h_in"], dtype=np.float32)
        self.height_in = np.zeros(INPUT_SHAPES["height_in"], dtype=np.float32)
        self.steps = 0

    def infer(self, obs: np.ndarray) -> np.ndarray:
        inputs = {
            "obs": _array(obs, INPUT_SHAPES["obs"], "obs"),
            "cache": self.cache,
            "h_in": self.h_in,
            "height_in": self.height_in,
        }
        values = self.session.run(list(OUTPUT_SHAPES), inputs)
        # Validate the whole transition before committing any recurrent state.
        outputs = {
            name: _array(value, shape, name)
            for (name, shape), value in zip(OUTPUT_SHAPES.items(), values)
        }
        self.cache = outputs["cache_out"]
        self.h_in = outputs["h_out"]
        self.height_in = outputs["height_out"]
        self.steps += 1
        return outputs["actions"][0].copy()

    def warmup(self, steps: int = 5) -> None:
        """Initialize kernels before live control; discard warmup memory."""
        if not isinstance(steps, int) or steps < 0:
            raise ValueError("Warmup steps must be a nonnegative integer")
        self.reset()
        try:
            for _ in range(steps):
                self.infer(np.zeros(INPUT_SHAPES["obs"], dtype=np.float32))
        finally:
            self.reset()

    def snapshot(self) -> dict[str, np.ndarray]:
        """Extract copies of all recurrent tensors without modifying inference."""
        return {
            "cache": self.cache.copy(),
            "h_in": self.h_in.copy(),
            "height_in": self.height_in.copy(),
            "policy_steps": np.array(self.steps, dtype=np.int64),
            "model_sha256": np.array(self.model_sha256),
            "model_path": np.array(str(self.model_path)),
        }

    def save_snapshot(self, path: str | Path, **diagnostics: Any) -> Path:
        """Save diagnostic memory plus optional history/actions in a local NPZ.

        Call outside the timing-critical loop. Load with ``allow_pickle=False``;
        this file is for inspection/replay, not live resume after an interruption.
        """
        payload = self.snapshot()
        overlap = payload.keys() & diagnostics.keys()
        if overlap:
            raise ValueError(f"Diagnostic keys overwrite state: {sorted(overlap)}")
        for key, value in diagnostics.items():
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise ValueError(f"Diagnostic {key!r} cannot contain Python objects")
            payload[key] = array
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as output:
            np.savez_compressed(output, **payload)
        return destination
