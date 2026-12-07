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
    ControlCore, DOWN, L2, Mode, POLICY_DT, PolicyResult, UP, joystick_command,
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
    entry_up_count: int = -1  # Unknown for legacy commands; fixed per POLICY epoch.


def _readonly(values):
    result = np.array(values, dtype=np.float32, copy=True)
    result.setflags(write=False)
    return result


class SharedCommands:
    """Single control writer; sender reads without waiting for the writer lock."""

    def __init__(self, context):
        # q/kp/kd (87) followed by nine scalar metadata fields, including seq.
        self.data = context.Array("d", 96)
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
                produced=None, model_count=0, infer_seconds=0., entry_up_count=-1):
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
        if int(entry_up_count) != entry_up_count or entry_up_count < -1:
            raise ValueError("Invalid POLICY entry Up count")
        with self.data.get_lock():
            data = np.frombuffer(self.data.get_obj(), dtype=np.float64)
            sequence = int(data[87]) + 1
            data[:29], data[29:58], data[58:87] = values
            data[87:] = (sequence, int(mode), epoch, generation, sampled,
                         produced, model_count, infer_seconds, entry_up_count)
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
            data[91], data[92], int(data[93]), data[94], int(data[95]),
        )


class CommandGuard:
    """Scalar safety checks only; no action conversion or per-joint scans."""

    def __init__(self, commands, damping_kd, state_timeout=.1, target_timeout=.1):
        self.commands = commands
        self.state_timeout, self.target_timeout = state_timeout, target_timeout
        self.inhibited = False
        self.mode, self.reason = Mode.DAMPING, "startup"
        self._up = True  # A held POLICY-entry chord is not a second press.
        self._down_presses = 0
        self._damping = CommandSnapshot(
            _readonly(np.zeros(29)), _readonly(np.zeros(29)),
            _readonly(np.full(29, damping_kd)),
        )

    def select(self, now, status, command, worker_ok=True):
        up = status is not None and bool(status.keys & L2 and status.keys & UP)
        rising = up and not self._up
        if status is not None:
            self._up = up
        down_presses = (int(getattr(status, "down_presses", 0))
                        if status is not None else self._down_presses)
        new_down = down_presses != self._down_presses
        self._down_presses = down_presses
        down = status is not None and bool(status.keys & L2 and status.keys & DOWN)
        up_presses = int(getattr(status, "up_presses", -1))
        counted_policy = (command is not None and command.mode == Mode.POLICY
                          and command.entry_up_count >= 0 and up_presses >= 0)
        # Compare against the actual pending POLICY command, even if this is
        # the sender's first view of that epoch. The Up that entered POLICY is
        # its baseline; any later Up remains a stop after the key is released.
        stop_up = (up_presses > command.entry_up_count if counted_policy
                   else rising and self.mode == Mode.POLICY)
        if down or new_down:
            reason = "L2+Down"
        elif stop_up:
            reason = "L2+Up"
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
            # The worker may already have acknowledged an earlier stop and
            # processed a fresh DEFAULT/POLICY request while this sender was
            # descheduled. A newly observed stop must invalidate that active
            # command, even if the sender never observed the intermediate
            # damping acknowledgement. Repeated stop levels with an older
            # generation (or an acknowledged damping command) remain one stop.
            acknowledged_active = (command is not None
                and command.generation == self.commands.emergency_generation.value
                and command.mode != Mode.DAMPING)
            if not self.inhibited or acknowledged_active or new_down:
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
                   model_path, cache_dir, log_client=None):
    """Own mode transitions, ONNX/cache, validation and q/PD at 50 Hz."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    policy = history = core = None
    active = False
    policy_epoch = -1
    policy_entry_up_count = -1
    previous_action = np.zeros(29, dtype=np.float32)
    model_count = 0
    log_error_reported = False
    velocity_profile = contract.get("policy_type") == "g1_velocity"

    def emit(kind, metadata, arrays=None, timestamp=None):
        """Only encode/copy into the recorder ring; never write or compress here."""
        nonlocal log_error_reported
        if log_client is None:
            return
        try:
            from policy_log import encode_record
            stamp = time.monotonic() if timestamp is None else timestamp
            log_client.emit(kind, encode_record(metadata, arrays or {}),
                            timestamp_ns=int(stamp * 1e9))
        except Exception as error:
            # Recording is observational: failures must not prevent damping or
            # replace the original inference/control exception.
            message = "Control flight recording failed: {}: {}".format(type(error).__name__, error)
            try:
                log_client.record_error(message)
            except Exception:
                pass
            if not log_error_reported:
                commands.errors.put(message)
                log_error_reported = True

    def state_arrays(state, command):
        return {"q": state.q, "dq": state.dq, "quaternion": state.quaternion,
                "gyro": state.gyro, "axes": np.asarray(state.axes), "command": command}

    def memory_arrays(suffix):
        if velocity_profile:
            # The velocity actor is feed-forward. Do not invent recurrent
            # tensors or reuse the cane model's 12-frame/cache state.
            return {}
        return {"cache_" + suffix: policy.cache.copy(),
                "h_" + suffix: policy.h_in.copy(),
                "height_" + suffix: policy.height_in.copy()}

    def save():
        if cache_dir and active:
            destination = Path(cache_dir)
            destination.mkdir(parents=True, exist_ok=True)
            policy.save_snapshot(destination / f"cache_{time.time_ns()}_epoch{policy_epoch}.npz",
                                 previous_action=previous_action,
                                 observation_history=history.snapshot(),
                                 epoch=np.array(policy_epoch))

    def reset_policy(epoch):
        nonlocal active, policy_epoch, policy_entry_up_count
        old_epoch, was_active = policy_epoch, active
        save()
        policy.reset()
        history.reset()
        previous_action.fill(0)
        active, policy_epoch = False, epoch
        policy_entry_up_count = -1
        emit("policy_reset", {"old_epoch": old_epoch, "epoch": epoch,
                              "was_active": was_active, "model_count": model_count,
                              "reason": core.reason, "policy_steps": 0})

    try:
        from cane_policy import CanePolicy, ObservationHistory, compose_observation, projected_gravity_wxyz

        core = ControlCore(contract, init_seconds=init_seconds, damping_kd=damping_kd)
        if velocity_profile:
            from velocity_policy import VelocityPolicy, SingleObservation
            from velocity_policy import compose_observation as compose_velocity_observation
            policy, history = VelocityPolicy(model_path), SingleObservation()
            observation_dim = 98
        else:
            policy, history = CanePolicy(model_path), ObservationHistory()
            observation_dim = 1164
        policy.infer(np.zeros((1, observation_dim), dtype=np.float32))
        policy.reset()
        emit("policy_reset", {"old_epoch": None, "epoch": -1, "was_active": False,
                              "reason": "startup_after_warmup", "model_count": 0,
                              "policy_steps": 0, "warmup_excluded": True})
        commands.ready.set()
        state, previous_result = None, None
        handled_generation = int(commands.emergency_generation.value)
        deadline = time.monotonic()
        while not commands.stop.is_set():
            if commands.enabled.is_set():
                state = states.read(state)
                if state is not None:
                    _validate_state(state)
                    mode_before = core.mode
                    step_metadata = step_arrays = None
                    generation = int(commands.emergency_generation.value)
                    interrupted = generation != handled_generation
                    if interrupted:
                        core.damping("sender emergency")
                        handled_generation = generation
                    now = time.monotonic()
                    target, kp, kd = core.tick(now, state, previous_result,
                                               force_damping=interrupted)
                    infer_seconds = 0.
                    command = joystick_command(state.axes, limits=limits)
                    if core.mode == Mode.POLICY:
                        if not active or policy_epoch != core.epoch:
                            reset_policy(core.epoch)
                            previous_result = None
                            policy_entry_up_count = int(getattr(state, "up_presses", -1))
                        started = time.monotonic()
                        if velocity_profile:
                            frame = compose_velocity_observation(
                                state.gyro, projected_gravity_wxyz(state.quaternion),
                                command[:3], state.q, state.dq, previous_action, core.default,
                                step=policy.steps, period=contract["phase"]["period"],
                            )
                        else:
                            frame = compose_observation(
                                state.gyro, projected_gravity_wxyz(state.quaternion),
                                command, state.q, state.dq,
                                previous_action, core.default,
                            )
                        observation = history.append(frame)
                        if log_client is not None:
                            step_arrays = state_arrays(state, command)
                            step_arrays.update({"obs": observation, "frame": frame,
                                                "previous_action": previous_action.copy()})
                            step_arrays.update(memory_arrays("before"))
                            step_metadata = {"inference_epoch": core.epoch,
                                             "inference_generation": handled_generation,
                                             "inference_entry_up_count": policy_entry_up_count,
                                             "infer_started": started,
                                             "model_started": time.monotonic(),
                                             "policy_steps_before": policy.steps}
                        try:
                            actions = policy.infer(observation)
                        except BaseException as error:
                            if step_metadata is not None:
                                error_finished = time.monotonic()
                                step_metadata.update({"discarded": True,
                                    "error": "{}: {}".format(type(error).__name__, error),
                                    "infer_finished": error_finished, "model_finished": error_finished,
                                    "received": state.received,
                                    "sampled": state.received, "keys": int(state.keys),
                                    "mode": int(core.mode), "epoch": core.epoch,
                                    "generation": int(commands.emergency_generation.value),
                                    "model_count": model_count, "command_sequence": None})
                                step_arrays.update(memory_arrays("after"))
                                emit("policy_error", step_metadata, step_arrays)
                            raise
                        finished = time.monotonic()
                        infer_seconds = finished - started
                        if step_metadata is not None:
                            step_arrays.update(memory_arrays("after"))
                            step_arrays["actions"] = actions.copy()
                            step_metadata.update({"infer_finished": finished,
                                                  "model_finished": finished,
                                                  "policy_steps": policy.steps})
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
                    produced = time.monotonic()
                    sequence = commands.publish(target, kp, kd, mode=core.mode, epoch=core.epoch,
                                                generation=handled_generation, sampled=state.received,
                                                produced=produced, model_count=model_count,
                                                infer_seconds=infer_seconds,
                                                entry_up_count=policy_entry_up_count)
                    if log_client is not None:
                        metadata = {"mode_before": int(mode_before), "mode": int(core.mode),
                                    "reason": core.reason, "epoch": core.epoch,
                                    "generation": handled_generation,
                                    "emergency_generation_at_log": int(commands.emergency_generation.value),
                                    "keys": int(state.keys), "received": state.received,
                                    "up_presses": int(getattr(state, "up_presses", -1)),
                                    "entry_up_count": policy_entry_up_count,
                                    "sampled": state.received, "produced": produced,
                                    "model_count": model_count, "control_loop": int(commands.loops.value),
                                    "command_sequence": sequence, "infer_seconds": infer_seconds}
                        if step_metadata is not None:
                            metadata.update(step_metadata)
                            metadata["discarded"] = (
                                core.mode != Mode.POLICY or core.epoch != metadata["inference_epoch"]
                                or metadata["inference_generation"] != handled_generation
                                or handled_generation != metadata["emergency_generation_at_log"])
                            arrays, kind = step_arrays, "policy_step"
                        else:
                            metadata.update({"infer_started": None, "infer_finished": None,
                                             "model_started": None, "model_finished": None,
                                             "discarded": False, "policy_steps": policy.steps})
                            arrays, kind = state_arrays(state, command), "control_step"
                        arrays.update({"target_q": target, "kp": kp, "kd": kd})
                        emit(kind, metadata, arrays, timestamp=produced)
            commands.loops.value += 1
            deadline += POLICY_DT
            now = time.monotonic()
            if deadline <= now:
                deadline += (int((now - deadline) / POLICY_DT) + 1) * POLICY_DT
            commands.stop.wait(max(0., deadline - now))
    except BaseException as error:
        emit("control_error", {
            "error": "{}: {}".format(type(error).__name__, error),
            "mode": int(core.mode) if core is not None else None,
            "epoch": core.epoch if core is not None else None,
            "generation": int(commands.emergency_generation.value),
            "model_count": model_count,
        })
        commands.failed.value = 1
        commands.errors.put(f"{type(error).__name__}: {error}")
        commands.ready.set()
    finally:
        try:
            save()
        except BaseException as error:
            emit("cache_snapshot_error", {"error": "{}: {}".format(type(error).__name__, error),
                                          "epoch": policy_epoch, "model_count": model_count})
            commands.failed.value = 1
            commands.errors.put(f"Cache extraction failed: {type(error).__name__}: {error}")
        emit("control_stopped", {"epoch": policy_epoch, "active": active,
                                 "model_count": model_count, "failed": bool(commands.failed.value)})
