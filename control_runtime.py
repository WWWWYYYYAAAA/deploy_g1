"""50 Hz control/validation and the small, independent send-side guard.

This module never imports DDS. Only the control process creates numeric targets;
the sender accepts completed commands by sequence and otherwise resends them.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import signal
import time

import numpy as np

from g1_cane_controller import (
    ControlCore, DOWN, L2, Mode, POLICY_DT, PolicyResult, joystick_command,
)

_MODE_REASONS = {Mode.DAMPING: "damping", Mode.DEFAULT: "moving to default pose",
                 Mode.POLICY: "policy"}


@dataclass(frozen=True)
class CommandSnapshot:
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    sequence: int = 0
    mode: Mode = Mode.DAMPING
    epoch: int = 0
    generation: int = 0
    sampled: float = 0.
    produced: float = 0.
    model_count: int = 0
    infer_seconds: float = 0.


def _readonly(values):
    result = np.array(values, dtype=np.float32, copy=True)
    result.setflags(write=False)
    return result


class SharedCommands:
    """Single control writer; sender reads without waiting for the writer lock."""

    def __init__(self, context):
        # q/kp/kd (87) followed by eight scalar metadata fields, including seq.
        self.data = context.Array("d", 95)
        self.ready = context.Event()
        self.enabled = context.Event()
        self.stop = context.Event()
        self.failed = context.Value("i", 0, lock=False)
        self.loops = context.Value("Q", 0, lock=False)
        self.errors = context.Queue()
        # The sender is the only writer; the control worker acknowledges it in
        # each command. It must never accept an older generation after damping.
        self.emergency_generation = context.Value("Q", 0, lock=False)

    def publish(self, q, kp, kd, *, mode, epoch, generation, sampled,
                produced=None, model_count=0, infer_seconds=0.):
        """Validate a complete 50 Hz command, publish atomically, return its seq."""
        values = tuple(np.asarray(value, dtype=np.float32) for value in (q, kp, kd))
        if any(value.shape != (29,) or not np.isfinite(value).all() for value in values):
            raise ValueError("Expected 29 finite position/Kp/Kd values")
        mode = Mode(mode)
        produced = time.monotonic() if produced is None else produced
        if not np.isfinite((sampled, produced, infer_seconds)).all() or infer_seconds < 0:
            raise ValueError("Invalid command timing metadata")
        if any(int(value) != value or value < 0 for value in (epoch, generation, model_count)):
            raise ValueError("Invalid command sequence metadata")
        with self.data.get_lock():
            data = np.frombuffer(self.data.get_obj(), dtype=np.float64)
            sequence = int(data[87]) + 1
            data[:29], data[29:58], data[58:87] = values
            data[87:] = (sequence, int(mode), epoch, generation, sampled,
                         produced, model_count, infer_seconds)
        return sequence

    def read(self, previous):
        lock = self.data.get_lock()
        if not lock.acquire(False):
            return previous
        try:
            view = np.frombuffer(self.data.get_obj(), dtype=np.float64)
            if not view[87] or (previous is not None and view[87] == previous.sequence):
                return previous
            data = view.copy()
        finally:
            lock.release()
        return CommandSnapshot(
            _readonly(data[:29]), _readonly(data[29:58]), _readonly(data[58:87]),
            int(data[87]), Mode(int(data[88])), int(data[89]), int(data[90]),
            data[91], data[92], int(data[93]), data[94],
        )


class CommandGuard:
    """Scalar safety checks only; no action conversion or per-joint scans."""

    def __init__(self, commands, damping_kd, state_timeout=.1, target_timeout=.1):
        self.commands = commands
        self.state_timeout, self.target_timeout = state_timeout, target_timeout
        self.inhibited = False
        self.mode, self.reason = Mode.DAMPING, "startup"
        self._damping = CommandSnapshot(
            _readonly(np.zeros(29)), _readonly(np.zeros(29)),
            _readonly(np.full(29, damping_kd)),
        )

    def select(self, now, status, command, worker_ok=True):
        down = status is not None and bool(status.keys & L2 and status.keys & DOWN)
        if down:
            reason = "L2+Down"
        elif status is None or not 0 <= now - status.received <= self.state_timeout:
            reason = "stale LowState"
        elif not worker_ok:
            reason = "control/receiver worker fault"
        elif command is None:
            reason = "no control command"
        elif not (0 <= now - command.sampled <= self.target_timeout
                  and 0 <= now - command.produced <= self.target_timeout):
            reason = "stale control command"
        else:
            reason = None
        if reason is not None:
            if not self.inhibited:
                self.commands.emergency_generation.value += 1
                self._damping = replace(
                    self._damping, generation=int(self.commands.emergency_generation.value))
            self.inhibited = True
            self.mode, self.reason = Mode.DAMPING, reason
            return self._damping
        if command.generation != self.commands.emergency_generation.value:
            self.inhibited = True
            self.mode, self.reason = Mode.DAMPING, "waiting for control acknowledgement"
            return self._damping
        self.inhibited = False
        self.mode = command.mode
        self.reason = _MODE_REASONS[command.mode]
        return command


def _validate_state(state):
    """Keep full numerical state checks in the 50 Hz process."""
    for value, shape in ((state.q, (29,)), (state.dq, (29,)),
                         (state.quaternion, (4,)), (state.gyro, (3,)),
                         (state.axes, (3,))):
        value = np.asarray(value)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Invalid/nonfinite control state")
    if not .5 <= np.linalg.norm(state.quaternion) <= 1.5:
        raise ValueError("Invalid control quaternion")


def control_worker(commands, states, contract, init_seconds, damping_kd, limits,
                   model_path, cache_dir):
    """Own mode transitions, ONNX/cache, validation and q/PD at 50 Hz."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    policy = history = None
    active = False
    policy_epoch = -1
    previous_action = np.zeros(29, dtype=np.float32)

    def save():
        if cache_dir and active:
            destination = Path(cache_dir)
            destination.mkdir(parents=True, exist_ok=True)
            policy.save_snapshot(destination / f"cache_{time.time_ns()}_epoch{policy_epoch}.npz",
                                 previous_action=previous_action,
                                 observation_history=history.snapshot(),
                                 epoch=np.array(policy_epoch))

    def reset_policy(epoch):
        nonlocal active, policy_epoch
        save()
        policy.reset()
        history.reset()
        previous_action.fill(0)
        active, policy_epoch = False, epoch

    try:
        from cane_policy import CanePolicy, ObservationHistory, compose_observation, projected_gravity_wxyz

        core = ControlCore(contract, init_seconds=init_seconds, damping_kd=damping_kd)
        policy, history = CanePolicy(model_path), ObservationHistory()
        policy.infer(np.zeros((1, 1164), dtype=np.float32))
        policy.reset()
        commands.ready.set()
        state, previous_result = None, None
        handled_generation = int(commands.emergency_generation.value)
        model_count = 0
        deadline = time.monotonic()
        while not commands.stop.is_set():
            if commands.enabled.is_set():
                state = states.read(state)
                if state is not None:
                    _validate_state(state)
                    generation = int(commands.emergency_generation.value)
                    interrupted = generation != handled_generation
                    if interrupted:
                        core.damping("sender emergency")
                        handled_generation = generation
                    now = time.monotonic()
                    target, kp, kd = core.tick(now, state, previous_result,
                                               force_damping=interrupted)
                    infer_seconds = 0.
                    if core.mode == Mode.POLICY:
                        if not active or policy_epoch != core.epoch:
                            reset_policy(core.epoch)
                            previous_result = None
                        started = time.monotonic()
                        frame = compose_observation(
                            state.gyro, projected_gravity_wxyz(state.quaternion),
                            joystick_command(state.axes, limits=limits), state.q, state.dq,
                            previous_action, core.default,
                        )
                        actions = policy.infer(history.append(frame))
                        infer_seconds = time.monotonic() - started
                        previous_action = actions.copy()
                        active = True
                        model_count += 1
                        previous_result = PolicyResult(actions, state.received, core.epoch,
                                                       infer_seconds, model_count)
                        generation = int(commands.emergency_generation.value)
                        interrupted = generation != handled_generation
                        if interrupted:
                            core.damping("sender emergency during inference")
                            handled_generation = generation
                        target, kp, kd = core.tick(time.monotonic(), state, previous_result,
                                                   force_damping=interrupted)
                    if core.mode != Mode.POLICY:
                        if active or policy_epoch != core.epoch:
                            reset_policy(core.epoch)
                        previous_result = None
                        infer_seconds = 0.
                    # Also cover an emergency that arrived during a default-pose
                    # update or numeric checks. A later race still carries the
                    # old generation, which the sender refuses to activate.
                    generation = int(commands.emergency_generation.value)
                    if generation != handled_generation:
                        handled_generation = generation
                        core.damping("sender emergency before publish")
                        target, kp, kd = core.tick(time.monotonic(), state,
                                                   force_damping=True)
                        if active or policy_epoch != core.epoch:
                            reset_policy(core.epoch)
                        previous_result, infer_seconds = None, 0.
                    commands.publish(target, kp, kd, mode=core.mode, epoch=core.epoch,
                                     generation=handled_generation, sampled=state.received,
                                     produced=time.monotonic(), model_count=model_count,
                                     infer_seconds=infer_seconds)
            commands.loops.value += 1
            deadline += POLICY_DT
            now = time.monotonic()
            if deadline <= now:
                deadline += (int((now - deadline) / POLICY_DT) + 1) * POLICY_DT
            commands.stop.wait(max(0., deadline - now))
    except BaseException as error:
        commands.failed.value = 1
        commands.errors.put(f"{type(error).__name__}: {error}")
        commands.ready.set()
    finally:
        try:
            save()
        except BaseException as error:
            commands.failed.value = 1
            commands.errors.put(f"Cache extraction failed: {type(error).__name__}: {error}")
