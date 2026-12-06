"""98-D G1 velocity policy exported from the 2026-11-20 training run.

This model has no recurrent inputs or observation history. Its normalizer is
inside ONNX; the two gait-phase inputs are generated once per 50 Hz sample.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

FRAME_DIM = 98
OBSERVATION_DIM = 98
ACTION_DIM = 29
OBSERVATION_NAMES = (
    "base_ang_vel", "projected_gravity", "command", "phase", "joint_pos",
    "joint_vel", "actions",
)


def _array(value, shape, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError("Invalid %s: expected finite float32 %s" % (name, shape))
    return value


def gait_phase(step, command, period=.6, control_dt=.02):
    """Match training episode-step phase, including its standing mask.

    The episode clock continues while standing. It resets only when entering
    a new POLICY episode, not whenever the joystick changes or recenters.
    """
    if isinstance(step, bool) or int(step) != step or step < 0:
        raise ValueError("Policy step must be a nonnegative integer")
    if not np.isfinite((period, control_dt)).all() or min(period, control_dt) <= 0:
        raise ValueError("Phase period and control interval must be positive")
    command = _array(command, (3,), "velocity command")
    if np.linalg.norm(command) < .1:
        return np.zeros(2, dtype=np.float32)
    # Torch uses float32 episode_length_buf * step_dt. Preserve that rounding
    # and the sin-then-cos order instead of accumulating floating-point dt.
    elapsed = np.float32(step) * np.float32(control_dt)
    angle = (np.remainder(elapsed, np.float32(period)) / np.float32(period)
             * np.float32(2. * np.pi))
    return np.array((np.sin(angle), np.cos(angle)), dtype=np.float32)


def compose_observation(angular_velocity, projected_gravity, command, q, dq,
                        previous_action, default_q, *, step, period=.6):
    command = _array(command, (3,), "velocity command")
    return np.concatenate((
        _array(angular_velocity, (3,), "angular velocity"),
        _array(projected_gravity, (3,), "projected gravity"),
        command, gait_phase(step, command, period),
        _array(q, (29,), "q") - _array(default_q, (29,), "default q"),
        _array(dq, (29,), "dq"),
        _array(previous_action, (29,), "previous raw action"),
    ))


class SingleObservation:
    """One-frame storage for logging/snapshots; never creates a 12-frame cache."""

    def __init__(self):
        self.frame = np.zeros((1, FRAME_DIM), dtype=np.float32)

    def reset(self):
        self.frame.fill(0.)

    def append(self, frame):
        self.frame[0] = _array(frame, (FRAME_DIM,), "observation frame")
        return self.frame.copy()

    def snapshot(self):
        return self.frame.copy()


class VelocityPolicy:
    """Stateless ONNX actor plus the current POLICY episode's sample counter."""

    def __init__(self, model_path):
        import onnxruntime as ort

        self.model_path = Path(model_path).expanduser().resolve(strict=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        for entries, expected, label in (
            (self.session.get_inputs(), {"obs": (1, 98)}, "inputs"),
            (self.session.get_outputs(), {"actions": (1, 29)}, "outputs"),
        ):
            if {x.name: tuple(x.shape) for x in entries} != expected or any(
                x.type != "tensor(float)" for x in entries
            ):
                raise ValueError("Unexpected velocity ONNX %s" % label)
        self.metadata = dict(self.session.get_modelmeta().custom_metadata_map)
        if self.metadata.get("observation_names", "").split(",") != list(OBSERVATION_NAMES):
            raise ValueError("Unexpected velocity observation order")
        self.model_sha256 = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        self.reset()

    def reset(self):
        self.steps = 0

    def infer(self, observation):
        observation = _array(observation, (1, 98), "velocity observation")
        action = self.session.run(["actions"], {"obs": observation})[0]
        action = _array(action, (1, 29), "velocity action")
        self.steps += 1
        return action[0].copy()

    def snapshot(self):
        return {"policy_steps": np.array(self.steps, dtype=np.int64),
                "model_sha256": np.array(self.model_sha256),
                "model_path": np.array(str(self.model_path)),
                "recurrent_state_present": np.array(False)}

    def save_snapshot(self, path, **diagnostics):
        payload = self.snapshot()
        if payload.keys() & diagnostics.keys():
            raise ValueError("Snapshot diagnostics cannot replace policy fields")
        for key, value in diagnostics.items():
            value = np.asarray(value)
            if value.dtype.hasobject:
                raise ValueError("Object arrays are not allowed in diagnostics")
            payload[key] = value
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(path), **payload)
        return path
