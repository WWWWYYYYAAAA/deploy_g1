#!/usr/bin/env python3
"""G1 V6 position control: 1 kHz DDS owner, independent 50 Hz ONNX process."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import signal
import struct
import sys
import time

# Keep BLAS pools separate from the explicitly configured four ORT threads.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
from dds_runtime import configure_native_dds
from loop_diagnostics import LatestStatusPrinter, LoopTiming

configure_native_dds()

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "policy_model_20000.onnx"
# The bundled SDK is ordinary Python source; it needs no separate installation.
sys.path.insert(0, str(HERE / "vendor" / "unitree_sdk2_python"))
L2, UP, DOWN = 1 << 5, 1 << 12, 1 << 14
SEND_DT, POLICY_DT = .001, .02


class Mode(IntEnum):
    DAMPING = 0
    DEFAULT = 1
    POLICY = 2


@dataclass(frozen=True)
class RobotState:
    q: np.ndarray
    dq: np.ndarray
    quaternion: np.ndarray
    gyro: np.ndarray
    keys: int
    axes: tuple[float, float, float]  # lx, ly, rx
    received: float
    mode_machine: int = 5


@dataclass(frozen=True)
class PolicyResult:
    actions: np.ndarray
    sampled: float
    epoch: int
    duration: float
    count: int


def parse_remote(remote):
    raw = bytes(remote)
    if len(raw) != 40:
        raise ValueError("Expected 40 wireless_remote bytes")
    keys = struct.unpack_from("<H", raw, 2)[0]
    axes = tuple(struct.unpack_from("<f", raw, offset)[0] for offset in (4, 20, 8))
    if not np.isfinite(axes).all() or max(abs(x) for x in axes) > 1.1:
        raise ValueError("Invalid remote axes")
    return keys, axes


def joystick_command(axes, deadzone=.08, limits=(1., 1., 1.25)):
    def axis(value):
        value = float(np.clip(value, -1., 1.))
        return 0. if abs(value) <= deadzone else np.sign(value) * (abs(value) - deadzone) / (1. - deadzone)
    lx, ly, rx = axes
    # Only the waist command is zero; all 29 action outputs remain active.
    return np.array([axis(ly) * limits[0], -axis(lx) * limits[1],
                     -axis(rx) * limits[2], 0.], dtype=np.float32)


def load_contract(path):
    contract = json.loads(Path(path).read_text())
    for key in ("default_joint_pos", "stiffness", "damping", "action_scale"):
        value = np.asarray(contract[key], dtype=np.float32)
        if value.shape != (29,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid contract {key}")
    if contract["motor_indices"] != list(range(29)):
        raise ValueError("This controller requires the audited SDK joint order")
    if contract["control_dt"] != POLICY_DT or contract["lowcmd_dt"] != SEND_DT:
        raise ValueError("Expected 50 Hz policy and 1000 Hz lowcmd")
    return contract


class ControlCore:
    """No inference or DDS calls here; deterministic button/watchdog state machine."""
    def __init__(self, contract, *, init_seconds=3., damping_kd=3.,
                 state_timeout=.1, policy_timeout=.1):
        self.default = np.array(contract["default_joint_pos"], dtype=np.float32)
        self.kp = np.array(contract["stiffness"], dtype=np.float32)
        self.kd = np.array(contract["damping"], dtype=np.float32)
        self.scale = np.array(contract["action_scale"], dtype=np.float32)
        self.waist_limits = np.array(contract["joint_position_limits"][12]) * .92
        self.init_seconds, self.damping_kd = init_seconds, damping_kd
        self.state_timeout, self.policy_timeout = state_timeout, policy_timeout
        self.mode, self.epoch = Mode.DAMPING, 0
        self.since = 0.
        self.start_q = self.default.copy()
        self._up = True  # Startup with a held button cannot initiate movement.
        self.reason = "startup"
        self.default_kp, self.default_kd = 3. * self.kp, 3. * self.kd
        self.damping_q = np.zeros(29, dtype=np.float32)
        self.damping_kp = np.zeros(29, dtype=np.float32)
        self.damping_gain = np.full(29, self.damping_kd, dtype=np.float32)

    def damping(self, reason):
        if self.mode != Mode.DAMPING:
            self.epoch += 1
        self.mode, self.reason = Mode.DAMPING, reason

    def tick(self, now, state, result=None, *, worker_ok=True, force_damping=False):
        up = bool(state.keys & L2 and state.keys & UP)
        down = bool(state.keys & L2 and state.keys & DOWN)
        rising = up and not self._up
        self._up = up
        fresh = 0 <= now - state.received <= self.state_timeout
        if force_damping or down or not fresh or not worker_ok:
            self.damping("L2+Down" if down else "shutdown" if force_damping else
                         "stale LowState" if not fresh else "inference/receiver worker fault")
        elif rising:
            if self.mode == Mode.DAMPING:
                self.mode, self.since = Mode.DEFAULT, now
                self.start_q = state.q.copy()
                self.epoch += 1
                self.reason = "moving to default pose"
            elif self.mode == Mode.DEFAULT and now - self.since >= self.init_seconds:
                if np.max(np.abs(state.q - self.default)) <= .25:
                    self.mode, self.since = Mode.POLICY, now
                    self.epoch += 1
                    self.reason = "policy"
                else:
                    self.reason = "default pose not reached (max error > 0.25 rad); release and press again"
        if self.mode == Mode.POLICY:
            valid = result is not None and result.epoch == self.epoch
            if valid and (result.actions.shape != (29,) or not np.isfinite(result.actions).all()):
                self.damping("nonfinite/invalid policy action")
            elif valid and (not 0 <= now - result.sampled <= self.policy_timeout):
                self.damping("stale policy output")
            elif not valid and now - self.since > self.policy_timeout:
                self.damping("no first policy output")
            elif valid:
                target = self.default + result.actions * self.scale
                # This is the ONLY target clamp in the training action term.
                target[12] = np.clip(target[12], *self.waist_limits)
                if np.isfinite(target).all():
                    return target, self.kp, self.kd
                self.damping("nonfinite position target")
            else:
                return self.default.copy(), self.kp, self.kd
        if self.mode == Mode.DEFAULT:
            ratio = min(max((now - self.since) / self.init_seconds, 0.), 1.)
            q = (1. - ratio) * self.start_q + ratio * self.default
            return q, self.default_kp, self.default_kd
        return self.damping_q, self.damping_kp, self.damping_gain


class SharedBuffers:
    """Parent never waits for the inference process's locks."""
    def __init__(self, context):
        self.input = context.Array("d", 72)
        self.output = context.Array("d", 33)
        self.ready = context.Event()
        self.stop = context.Event()
        self.failed = context.Value("i", 0, lock=False)
        # One writer (the worker), one reader (the sender); status only. This
        # counter also advances while inference is disabled in damping/default.
        self.worker_loops = context.Value("Q", 0, lock=False)
        self.errors = context.Queue()

    def publish_state(self, state, command, core):
        lock = self.input.get_lock()
        if not lock.acquire(False):
            return False
        try:
            data = np.frombuffer(self.input.get_obj(), dtype=np.float64)
            data[:29], data[29:58] = state.q, state.dq
            data[58:62], data[62:65], data[65:69] = state.quaternion, state.gyro, command
            data[69:] = (state.received, core.epoch, int(core.mode))
        finally:
            lock.release()
        return True

    def read_result(self, previous):
        lock = self.output.get_lock()
        if not lock.acquire(False):
            return previous
        try:
            view = np.frombuffer(self.output.get_obj(), dtype=np.float64)
            if not view[32] or (previous is not None and view[32] == previous.count):
                return previous
            data = view.copy()
        finally:
            lock.release()
        if not data[32]:
            return previous
        return PolicyResult(data[:29].astype(np.float32), data[29], int(data[30]), data[31], int(data[32]))


def policy_worker(shared, model_path, default_q, cache_dir):
    # Spawned process owns ORT and all model memory; DDS is never imported here.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from cane_policy import CanePolicy, ObservationHistory, compose_observation, projected_gravity_wxyz
    try:
        policy, history = CanePolicy(model_path), ObservationHistory()
        policy.infer(np.zeros((1, 1164), dtype=np.float32))  # warmup before motors start
        policy.reset()
        previous_action = np.zeros(29, dtype=np.float32)
        epoch, count, active = -1, 0, False
        shared.ready.set()
        deadline = time.monotonic()

        def save():
            if cache_dir and active:
                destination = Path(cache_dir)
                destination.mkdir(parents=True, exist_ok=True)
                policy.save_snapshot(destination / f"cache_{time.time_ns()}_epoch{epoch}.npz",
                                     previous_action=previous_action,
                                     observation_history=history.snapshot(),
                                     epoch=np.array(epoch))

        while not shared.stop.is_set():
            with shared.input.get_lock():
                data = np.frombuffer(shared.input.get_obj(), dtype=np.float64).copy()
            requested_epoch, mode = int(data[70]), int(data[71])
            if requested_epoch != epoch or mode != int(Mode.POLICY):
                save()
                policy.reset()
                history.reset()
                previous_action.fill(0)
                active = False
                epoch = requested_epoch
            if mode == int(Mode.POLICY):
                started = time.monotonic()
                if not 0 <= started - data[69] <= .1:
                    raise RuntimeError("Policy received stale robot state")
                frame = compose_observation(data[62:65], projected_gravity_wxyz(data[58:62]),
                                            data[65:69], data[:29], data[29:58],
                                            previous_action, default_q)
                observation = history.append(frame)
                actions = policy.infer(observation)
                previous_action = actions.copy()
                active = True
                count += 1
                with shared.output.get_lock():
                    output = np.frombuffer(shared.output.get_obj(), dtype=np.float64)
                    output[:29] = actions
                    output[29:] = (data[69], epoch, time.monotonic() - started, count)
            shared.worker_loops.value += 1
            deadline += POLICY_DT
            now = time.monotonic()
            if deadline <= now:
                deadline += (int((now - deadline) / POLICY_DT) + 1) * POLICY_DT
            shared.stop.wait(max(0., deadline - now))
        save()
    except BaseException as error:
        shared.failed.value = 1
        shared.errors.put(f"{type(error).__name__}: {error}")
        shared.ready.set()


class Deadline:
    """Absolute monotonic scheduling; skip missed slots instead of burst sending."""
    def __init__(self):
        self.next = time.monotonic()
        self.missed = 0
        self.lateness = 0.

    def wait(self):
        self.next += SEND_DT
        now = time.monotonic()
        if now > self.next:
            skipped = int((now - self.next) / SEND_DT) + 1
            self.missed += skipped
            self.next += skipped * SEND_DT
        time.sleep(max(0., self.next - time.monotonic()))
        self.lateness = max(0., time.monotonic() - self.next)


class LoopRateMeter:
    """Completed iterations per actual elapsed second, sampled once a second."""
    def __init__(self, now, send_count=0, worker_count=0, model_count=0):
        self.since = now
        self.counts = (send_count, worker_count, model_count)

    def sample(self, now, send_count, worker_count, model_count):
        elapsed = now - self.since
        if elapsed < 1.:
            return None
        counts = (send_count, worker_count, model_count)
        rates = tuple((current - previous) / elapsed
                      for current, previous in zip(counts, self.counts))
        self.since, self.counts = now, counts
        return rates


class StateDecoder:
    """Validate raw SDK state in the receiver process, never in the sender."""
    def __init__(self):
        from command_transport import FastCRC
        self.latest = None
        self.last_tick = None
        self.bad_states = 0
        self.crc = FastCRC()

    def on_state(self, message):
        received = time.monotonic()
        try:
            if message.tick == self.last_tick:
                return
            if message.mode_machine != 5 or message.mode_pr != 0:
                raise ValueError("Expected unlocked 29-DOF G1 (mode_machine=5), PR coordinates")
            if self.crc.Crc(message) != message.crc:
                raise ValueError("LowState CRC mismatch")
            q = np.array([motor.q for motor in message.motor_state[:29]], dtype=np.float32)
            dq = np.array([motor.dq for motor in message.motor_state[:29]], dtype=np.float32)
            quaternion = np.array(message.imu_state.quaternion, dtype=np.float32)
            gyro = np.array(message.imu_state.gyroscope, dtype=np.float32)
            if not all(np.isfinite(x).all() for x in (q, dq, quaternion, gyro)):
                raise ValueError("Nonfinite state")
            if not .5 <= np.linalg.norm(quaternion) <= 1.5:
                raise ValueError("Invalid IMU quaternion")
            keys, axes = parse_remote(message.wireless_remote)
            self.latest = RobotState(q, dq, quaternion, gyro, keys, axes, received, message.mode_machine)
            self.last_tick = message.tick
        except (ValueError, TypeError, IndexError):
            self.bad_states += 1


class SharedRobotState:
    """Latest validated state only; sender never waits for the receiver lock."""
    def __init__(self, context):
        self.data = context.Array("d", 72)
        self.stop = context.Event()
        self.failed = context.Value("i", 0, lock=False)
        self.bad_states = context.Value("Q", 0, lock=False)
        self.received_count = context.Value("Q", 0, lock=False)
        self.errors = context.Queue()
        self._last_sequence = 0

    def publish(self, state):
        with self.data.get_lock():
            data = np.frombuffer(self.data.get_obj(), dtype=np.float64)
            data[:29], data[29:58] = state.q, state.dq
            data[58:62], data[62:65] = state.quaternion, state.gyro
            data[65:68] = state.axes
            data[68:71] = (state.keys, state.received, state.mode_machine)
            data[71] += 1
        self.received_count.value += 1

    def read(self, previous):
        lock = self.data.get_lock()
        if not lock.acquire(False):
            return previous
        try:
            view = np.frombuffer(self.data.get_obj(), dtype=np.float64)
            if view[71] == self._last_sequence:
                return previous
            data = view.copy()
            self._last_sequence = data[71]
        finally:
            lock.release()
        return RobotState(data[:29].astype(np.float32), data[29:58].astype(np.float32),
                          data[58:62].astype(np.float32), data[62:65].astype(np.float32),
                          int(data[68]), tuple(data[65:68]), data[69], int(data[70]))


def state_receiver_worker(shared, interface, domain=0, topic="rt/lowstate"):
    """Own all high-rate LowState deserialization/CRC in a separate Python GIL."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    subscriber = None
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        ChannelFactoryInitialize(domain, interface)
        decoder = StateDecoder()

        def on_state(message):
            previous = decoder.latest
            decoder.on_state(message)
            shared.bad_states.value = decoder.bad_states
            if decoder.latest is not previous:
                shared.publish(decoder.latest)

        subscriber = ChannelSubscriber(topic, LowState_)
        # No extra Python queue/thread: this process only receives state.
        subscriber.Init(on_state, 0)
        while not shared.stop.wait(.1):
            pass
    except BaseException as error:
        shared.failed.value = 1
        shared.errors.put(f"{type(error).__name__}: {error}")
    finally:
        if subscriber:
            subscriber.Close()


class RobotDDS:
    def __init__(self, interface, *, domain=0, state_topic="rt/lowstate", command_topic="rt/lowcmd"):
        from command_transport import CommandWriter
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        self.released = False
        self._latest = None
        context = mp.get_context("spawn")
        self.receiver = SharedRobotState(context)
        self.receiver_process = context.Process(target=state_receiver_worker,
            args=(self.receiver, interface, domain, state_topic), name="g1-state-receiver", daemon=True)
        self.receiver_process.start()
        self.publisher = None
        try:
            ChannelFactoryInitialize(domain, interface)
            self.publisher = ChannelPublisher(command_topic, LowCmd_)
            self.publisher.Init()
            self.transport = CommandWriter(self.publisher)
        except BaseException:
            self.close()
            raise

    @property
    def latest(self):
        self._latest = self.receiver.read(self._latest)
        return self._latest

    @property
    def bad_states(self):
        return self.receiver.bad_states.value

    @property
    def receiver_ok(self):
        return not self.receiver.failed.value and self.receiver_process.is_alive()

    def release_motion(self, log=print):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        client = MotionSwitcherClient()
        client.SetTimeout(2.)
        client.Init()
        for _ in range(5):
            status, result = client.CheckMode()
            if status != 0 or not isinstance(result, dict) or "name" not in result:
                raise RuntimeError(f"MotionSwitcher.CheckMode failed: {status}, {result}")
            if not result["name"]:
                self.released = True
                log("[MotionSwitcher] 已确认原运动模式为空，开始底层阻尼控制。")
                return
            log(f"[MotionSwitcher] 当前运动模式={result['name']}，请求释放原运动控制。")
            status, _ = client.ReleaseMode()
            if status != 0:
                raise RuntimeError(f"MotionSwitcher.ReleaseMode failed: {status}")
            # A later CheckMode can fail after ReleaseMode has succeeded.
            # Cleanup must still send damping in that case.
            self.released = True
            time.sleep(.2)
        raise RuntimeError("Motion service still active after five release attempts")

    def write(self, state, target, kp, kd):
        self.transport.write(state, target, kp, kd)

    def close(self):
        self.receiver.stop.set()
        self.receiver_process.join(1.)
        if self.receiver_process.is_alive():
            self.receiver_process.terminate()
            self.receiver_process.join(1.)
        if self.publisher:
            self.publisher.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", nargs="?", help="G1 network interface, e.g. enp3s0; enables real DDS control")
    parser.add_argument("--dry-run", action="store_true", help="No DDS; synthetic state with the real ONNX worker")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--contract", type=Path, default=HERE / "policy_contract.json")
    parser.add_argument("--duration", type=float, default=7., help="Dry-run duration in seconds")
    parser.add_argument("--init-seconds", type=float, default=3.)
    parser.add_argument("--damping-kd", type=float, default=3.)
    parser.add_argument("--cache-dir", type=Path, help="Extract cache snapshots on policy exit, for diagnosis only")
    parser.add_argument("--max-vx", type=float, default=1.)
    parser.add_argument("--max-vy", type=float, default=1.)
    parser.add_argument("--max-wz", type=float, default=1.25)
    args = parser.parse_args()
    if args.interface is None and not args.dry_run:
        parser.error("Provide the network interface after the script name (e.g. enp3s0), or use --dry-run")
    if args.interface is not None and args.dry_run:
        parser.error("A network interface cannot be combined with --dry-run")
    if args.interface is not None and not args.interface.strip():
        parser.error("The network interface name must not be empty")
    for value in (args.duration, args.init_seconds, args.damping_kd):
        if not np.isfinite(value) or value <= 0:
            parser.error("Duration, initialization time and damping gain must be positive finite values")
    limits = (args.max_vx, args.max_vy, args.max_wz)
    if any(not np.isfinite(v) or v < 0 or v > cap for v, cap in zip(limits, (1., 1., 1.25))):
        parser.error("Command limits must be within training ranges: vx/vy <= 1, wz <= 1.25")
    contract = load_contract(args.contract)
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    if digest != contract["sources"]["onnx"]["sha256"]:
        parser.error("Model SHA-256 differs from the audited policy_contract.json")
    core = ControlCore(contract, init_seconds=args.init_seconds, damping_kd=args.damping_kd)
    context = mp.get_context("spawn")
    shared = SharedBuffers(context)
    process = context.Process(target=policy_worker, args=(shared, str(args.model), core.default,
                                                         str(args.cache_dir) if args.cache_dir else None),
                              name="g1-policy-50hz", daemon=True)
    process.start()
    robot, last_state, result = None, None, None
    status_printer = LatestStatusPrinter()
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        ready_deadline = time.monotonic() + 30.
        while not shared.ready.wait(.1):
            if stopping or not process.is_alive() or time.monotonic() > ready_deadline:
                raise RuntimeError("Inference worker did not become ready")
        if shared.failed.value:
            raise RuntimeError(shared.errors.get(timeout=2.))
        if stopping:
            return
        if args.interface:
            robot = RobotDDS(args.interface)
            deadline = time.monotonic() + 10.
            while robot.latest is None and time.monotonic() < deadline and not stopping:
                if not robot.receiver_ok:
                    try:
                        detail = robot.receiver.errors.get(timeout=.2)
                    except Empty:
                        detail = "receiver process stopped"
                    raise RuntimeError(f"LowState receiver failed: {detail}")
                time.sleep(.01)
            if robot.latest is None:
                raise RuntimeError(f"No valid PR G1-29 LowState in 10 s (rejected={robot.bad_states})")
            if stopping:
                return
            last_state = robot.latest
            robot.release_motion(log=status_printer.submit_event)
        status_printer.submit_event("Ready: DAMPING. L2+Up -> DEFAULT (3x PD); release + L2+Up -> POLICY; L2+Down -> DAMPING.")
        start = time.monotonic()
        scheduler = Deadline()
        count = 0
        rate_meter = LoopRateMeter(start, worker_count=shared.worker_loops.value)
        timing = LoopTiming()
        rx_report_time = start
        rx_report_count = robot.receiver.received_count.value if robot else 0
        worker_error_reported = False
        receiver_error_reported = False
        last_mode, last_reason = None, None
        synthetic_q = core.default.copy()
        last_target = synthetic_q.copy()
        last_axes, command = None, np.zeros(4, dtype=np.float32)
        while not stopping:
            loop_started = now = time.monotonic()
            elapsed = now - start
            if args.dry_run:
                if elapsed >= args.duration:
                    break
                old_q = synthetic_q.copy()
                synthetic_q += .1 * (last_target - synthetic_q)
                keys = 0
                if .25 <= elapsed < .35 or args.init_seconds + .5 <= elapsed < args.init_seconds + .6:
                    keys = L2 | UP
                if elapsed >= args.duration - .5:
                    keys = L2 | DOWN
                last_state = RobotState(synthetic_q.copy(), (synthetic_q - old_q) / SEND_DT,
                                        np.array([1., 0., 0., 0.]), np.zeros(3), keys, (0., 0., 0.), now)
            else:
                last_state = robot.latest
            result = shared.read_result(result)
            # DDS and worker may publish between reads; timestamp AFTER both
            # snapshots so a new sample is never mistaken for a future one.
            now = time.monotonic()
            target, kp, kd = core.tick(now, last_state, result,
                                       worker_ok=(not shared.failed.value and process.is_alive()
                                                  and (robot is None or robot.receiver_ok)))
            if last_state.axes != last_axes:
                command = joystick_command(last_state.axes, limits=limits)
                last_axes = last_state.axes
            shared.publish_state(last_state, command, core)
            work_seconds = time.monotonic() - loop_started
            if robot:
                robot.write(last_state, target, kp, kd)
            timing.add(work_seconds, robot.transport.last_prepare_seconds if robot else 0.,
                       robot.transport.last_write_seconds if robot else 0., scheduler.lateness)
            if core.mode != Mode.DAMPING:
                last_target = target.copy()
            count += 1
            if (core.mode, core.reason) != (last_mode, last_reason):
                status_printer.submit_event(f"mode={core.mode.name} epoch={core.epoch}: {core.reason}")
                last_mode, last_reason = core.mode, core.reason
            policy_count = result.count if result else 0
            now = time.monotonic()
            rates = rate_meter.sample(now, count, shared.worker_loops.value, policy_count)
            if rates is not None:
                if shared.failed.value and not worker_error_reported:
                    try:
                        detail = shared.errors.get_nowait()
                    except Empty:
                        pass
                    else:
                        status_printer.submit_event(f"Inference worker error: {detail}")
                        worker_error_reported = True
                if robot and robot.receiver.failed.value and not receiver_error_reported:
                    try:
                        detail = robot.receiver.errors.get_nowait()
                    except Empty:
                        pass
                    else:
                        status_printer.submit_event(f"LowState receiver error: {detail}")
                        receiver_error_reported = True
                send_hz, worker_hz, model_hz = rates
                duration_ms = (result.duration * 1000 if result is not None
                               and core.mode == Mode.POLICY and result.epoch == core.epoch else 0.)
                rx_count = robot.receiver.received_count.value if robot else 0
                rx_hz = (rx_count - rx_report_count) / (now - rx_report_time)
                rx_report_count, rx_report_time = rx_count, now
                status_printer.submit(f"mode={core.mode.name} | 发送循环={send_hz:.1f} Hz | "
                      f"推理循环={worker_hz:.1f} Hz | 模型调用={model_hz:.1f} Hz | "
                      f"infer_ms={duration_ms:.3f} | missed_send_slots={scheduler.missed} | "
                      f"state_age_ms={(now-last_state.received)*1000:.1f} | "
                      f"接收={rx_hz:.1f} Hz | {timing.report()}")
            scheduler.wait()
        status_printer.submit_event(f"Stopped: send iterations={count}, missed slots={scheduler.missed}")
    finally:
        # Give the robot damping frames before destroying DDS. No inference join
        # occurs until damping is already sent; SIGKILL cannot run this cleanup.
        if last_state is not None:
            core.damping("shutdown")
            shared.publish_state(last_state, np.zeros(4), core)
            if robot and robot.released:
                end = time.monotonic() + .5
                scheduler = Deadline()
                while time.monotonic() < end:
                    try:
                        state = robot.latest or last_state
                        q, kp, kd = core.tick(time.monotonic(), state, force_damping=True)
                        robot.write(state, q, kp, kd)
                    except Exception as error:
                        status_printer.submit_event(f"Shutdown damping write failed: {error}")
                        break
                    scheduler.wait()
        shared.stop.set()
        process.join(3.)
        if process.is_alive():
            process.terminate()
            process.join(1.)
        if robot:
            robot.close()
        status_printer.close()
        if shared.failed.value:
            print("Inference worker failed; restart after checking its inputs/environment.", flush=True)


if __name__ == "__main__":
    main()
