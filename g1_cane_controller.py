#!/usr/bin/env python3
"""G1 V6 position control: 500 Hz command replay, independent 50 Hz control."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
from queue import Empty
import signal
import struct
import subprocess
import sys
import time

# Keep BLAS pools separate from the explicitly configured four ORT threads.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
from dds_runtime import configure_native_dds
from loop_diagnostics import LatestStatusPrinter, LoopTiming
from runtime_log import (
    encode_send_record, encode_state_record, json_payload, log_json,
    record_log_error, RUNTIME_LOG_SCHEMA,
)

configure_native_dds()

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "policy_model_20000.onnx"
# The bundled SDK is ordinary Python source; it needs no separate installation.
sys.path.insert(0, str(HERE / "vendor" / "unitree_sdk2_python"))
L2, UP, DOWN = 1 << 5, 1 << 12, 1 << 14
SEND_DT, POLICY_DT = .002, .02
SIM_DOMAIN = 195


def connection_settings(interface, *, simulation=False, dry_run=False):
    """Keep the explicit simulator path confined to local DDS domain 195."""
    if simulation:
        if interface is not None or dry_run:
            raise ValueError("--sim cannot be combined with an interface or --dry-run")
        return "lo", SIM_DOMAIN
    if dry_run:
        if interface is not None:
            raise ValueError("A network interface cannot be combined with --dry-run")
        return None, None
    if interface is None:
        raise ValueError("Provide the network interface, or select --sim / --dry-run")
    if not interface.strip():
        raise ValueError("The network interface name must not be empty")
    return interface, 0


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
    up_presses: int = -1  # -1 denotes a legacy state without event counters.


@dataclass(frozen=True)
class RobotStatus:
    keys: int
    received: float
    mode_machine: int
    sequence: int
    down_presses: int = 0
    up_presses: int = -1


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
        raise ValueError("Expected 50 Hz policy and 500 Hz lowcmd")
    return contract


class ControlCore:
    """No inference or DDS calls here; deterministic button/watchdog state machine."""
    def __init__(self, contract, *, init_seconds=3., damping_kd=3.,
                 state_timeout=.1, policy_timeout=.1):
        self.default = np.array(contract["default_joint_pos"], dtype=np.float32)
        self.kp = np.array(contract["stiffness"], dtype=np.float32)
        self.kd = np.array(contract["damping"], dtype=np.float32)
        self.scale = np.array(contract["action_scale"], dtype=np.float32)
        waist_fraction = contract.get("action", {}).get("waist_yaw_target_limit_fraction", .92)
        self.waist_limits = (np.array(contract["joint_position_limits"][12]) * waist_fraction
                             if waist_fraction is not None else None)
        self.init_seconds, self.damping_kd = init_seconds, damping_kd
        self.state_timeout, self.policy_timeout = state_timeout, policy_timeout
        self.mode, self.epoch = Mode.DAMPING, 0
        self.since = 0.
        self.start_q = self.default.copy()
        self._up = True  # Startup with a held button cannot initiate movement.
        self._up_release_after = None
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
        if force_damping:
            # The sender can stop us while inference still owns an older state.
            # That pre-stop packet cannot count as releasing the stop chord.
            self._up = True
            self._up_release_after = now
            rising = False
        else:
            rising = up and not self._up
            if up:
                self._up = True
            elif self._up_release_after is None or state.received > self._up_release_after:
                self._up = False
                self._up_release_after = None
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
            elif self.mode == Mode.POLICY:
                self.damping("L2+Up")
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
                # Each profile retains its own training action semantics.
                if self.waist_limits is not None:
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
    def __init__(self, record_packets=False):
        from command_transport import FastCRC
        self.latest = None
        self.last_tick = None
        self.bad_states = 0
        self.crc = FastCRC()
        self.record_packets = record_packets
        self.last_packet = None
        self.last_received = 0.
        self.last_outcome = 2
        self.last_error = None

    def on_state(self, message):
        received = time.monotonic()
        self.last_received, self.last_packet = received, None
        self.last_outcome, self.last_error = 2, None
        try:
            # Reuse the CRC packing already needed for accepted packets. When
            # recording, also retain rejected/duplicate frames for diagnosis.
            checksum = self.crc.Crc(message) if self.record_packets else None
            if self.record_packets:
                self.last_packet = self.crc.last_packed
            if message.tick == self.last_tick:
                self.last_outcome = 1
                return
            if message.mode_machine != 5 or message.mode_pr != 0:
                raise ValueError("Expected unlocked 29-DOF G1 (mode_machine=5), PR coordinates")
            if (self.crc.Crc(message) if checksum is None else checksum) != message.crc:
                raise ValueError("LowState CRC mismatch")
            if self.last_tick is not None:
                # HG tick is uint32. A small forward delta may cross zero;
                # reverse/replayed packets and the ambiguous half-range delta
                # cannot refresh sensor freshness or overwrite stop buttons.
                # Do not automatically rebase on a robot restart: retain the
                # last valid state so the existing watchdog enters damping.
                tick_delta = (int(message.tick) - self.last_tick) & 0xffffffff
                if tick_delta >= 0x80000000:
                    raise ValueError(
                        "Non-forward LowState tick: current=%d previous=%d delta=%d "
                        "(out-of-order, restart or ambiguous half-range)" %
                        (message.tick, self.last_tick, tick_delta))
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
            self.last_outcome = 0
        except (ValueError, TypeError, IndexError, struct.error, OverflowError) as error:
            self.bad_states += 1
            self.last_error = str(error)


class SharedRobotState:
    """Latest validated state only; sender never waits for the receiver lock."""
    def __init__(self, context):
        self.data = context.Array("d", 74)
        self.stop = context.Event()
        self.failed = context.Value("i", 0, lock=False)
        self.bad_states = context.Value("Q", 0, lock=False)
        self.received_count = context.Value("Q", 0, lock=False)
        self.errors = context.Queue()
        self._last_sequence = 0
        self._last_status_sequence = 0

    def publish(self, state):
        with self.data.get_lock():
            data = np.frombuffer(self.data.get_obj(), dtype=np.float64)
            previous_keys = int(data[68])
            down = bool(state.keys & L2 and state.keys & DOWN)
            was_down = bool(previous_keys & L2 and previous_keys & DOWN)
            # Preserve a received stop edge even if a release packet arrives
            # before the sender next reads this latest-state buffer.
            if down and not was_down:
                data[72] += 1
            up = bool(state.keys & L2 and state.keys & UP)
            was_up = bool(previous_keys & L2 and previous_keys & UP)
            if up and not was_up:
                data[73] += 1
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
                          int(data[68]), tuple(data[65:68]), data[69], int(data[70]),
                          int(data[73]))

    def read_status(self, previous):
        """Sender reads only buttons, timestamp and machine mode, without arrays."""
        lock = self.data.get_lock()
        if not lock.acquire(False):
            return previous
        try:
            data = np.frombuffer(self.data.get_obj(), dtype=np.float64)
            sequence = int(data[71])
            if sequence == self._last_status_sequence:
                return previous
            result = RobotStatus(int(data[68]), data[69], int(data[70]), sequence,
                                 int(data[72]), int(data[73]))
            self._last_status_sequence = sequence
            return result
        finally:
            lock.release()


def state_receiver_worker(shared, interface, domain=0, topic="rt/lowstate", log_client=None):
    """Own all high-rate LowState deserialization/CRC in a separate Python GIL."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    subscriber = None
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        ChannelFactoryInitialize(domain, interface)
        decoder = StateDecoder(record_packets=log_client is not None)

        def on_state(message):
            previous = decoder.latest
            decoder.on_state(message)
            shared.bad_states.value = decoder.bad_states
            if decoder.latest is not previous:
                shared.publish(decoder.latest)
            if log_client is not None:
                record_received_state(log_client, decoder)

        subscriber = ChannelSubscriber(topic, LowState_)
        # No extra Python queue/thread: this process only receives state.
        subscriber.Init(on_state, 0)
        while not shared.stop.wait(.1):
            pass
    except BaseException as error:
        shared.failed.value = 1
        shared.errors.put(f"{type(error).__name__}: {error}")
        log_json(log_client, "receiver_error", {"error": f"{type(error).__name__}: {error}"})
    finally:
        if subscriber:
            subscriber.Close()


def record_received_state(log_client, decoder):
    """Record the full state packet without allowing recorder failure to stop RX."""
    try:
        if decoder.last_packet is not None:
            log_client.emit("state", encode_state_record(
                decoder.last_packet, decoder.last_received, decoder.last_outcome),
                timestamp_ns=int(decoder.last_received * 1e9))
        if decoder.last_error is not None:
            log_client.emit("state_rejected", json_payload({
                "received": decoder.last_received, "reason": decoder.last_error}))
    except Exception as error:
        record_log_error(log_client, "state logging failed: %s" % error)


class RobotDDS:
    def __init__(self, interface, *, domain=0, state_topic="rt/lowstate", command_topic="rt/lowcmd",
                 log_client=None):
        from command_transport import CommandWriter
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        self.released = False
        self._latest = None
        self.receiver_log_client = log_client
        context = mp.get_context("spawn")
        self.receiver = SharedRobotState(context)
        self.receiver_process = context.Process(target=state_receiver_worker,
            args=(self.receiver, interface, domain, state_topic, log_client), name="g1-state-receiver", daemon=True)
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
            record_log_error(self.receiver_log_client,
                             "Receiver required forced termination; tail records may be missing")
        if self.publisher:
            self.publisher.Close()


def publish_frame(robot, status, frame, log_client, scheduler, work_seconds=0.):
    """One actual SDK write, plus a bounded memory copy when logging is enabled."""
    if log_client is None:
        if robot is not None:
            robot.transport.write_versioned(status, frame.q, frame.kp, frame.kd, frame.sequence)
        return
    started = time.monotonic()
    success = False
    try:
        if robot is not None:
            robot.transport.write_versioned(status, frame.q, frame.kp, frame.kd, frame.sequence)
            success = True
    finally:
        finished = time.monotonic()
        transport = robot.transport if robot is not None else None
        try:
            if success and transport.last_attempt_packet is None:
                log_client.record_error("Successful SDK write has no diagnostic packet")
            log_client.emit("send", encode_send_record(
                transport.last_attempt_packet if transport is not None else None,
                write_started=started, write_finished=finished,
                command_sequence=frame.sequence, epoch=frame.epoch, generation=frame.generation,
                mode=frame.mode, success=success, simulated=robot is None,
                state_received=status.received if status is not None else float("nan"),
                command_sampled=frame.sampled, command_produced=frame.produced,
                work_seconds=work_seconds,
                prepare_seconds=transport.last_prepare_seconds if transport is not None else 0.,
                write_seconds=transport.last_write_seconds if transport is not None else 0.,
                wake_lateness=scheduler.lateness, missed_slots=scheduler.missed,
                write_attempted=transport.last_write_attempted if transport is not None else False,
            ), timestamp_ns=int(finished * 1e9))
        except Exception as error:
            # A disk/recorder/encoding problem must not interrupt a motor write.
            record_log_error(log_client, "send logging failed: %s" % error)


def log_metadata(args, contract, model_sha256):
    def git(*arguments):
        try:
            return subprocess.run(["git", "-C", str(HERE)] + list(arguments),
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                timeout=2.).stdout
        except (OSError, subprocess.SubprocessError):
            return None
    revision = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    from raw_sdk_log import PACKET_SCHEMAS
    files = ("g1_cane_controller.py", "control_runtime.py", "cane_policy.py",
             "command_transport.py", "flight_recorder.py", "policy_log.py", "runtime_log.py",
             "velocity_policy.py", "g1_velocity_controller.py", "raw_sdk_log.py")
    return {
        "git_commit": revision.decode().strip() if revision else None,
        "git_tracked_files_dirty": bool(dirty) if dirty is not None else None,
        "python": sys.version, "architecture": platform.machine(),
        "wall_time_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
        "model_sha256": model_sha256, "contract": contract,
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "source_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                          for name in files},
        "send_hz": 1. / SEND_DT, "policy_hz": 1. / POLICY_DT,
        "runtime_log_schema": RUNTIME_LOG_SCHEMA, "sdk_packet_schemas": PACKET_SCHEMAS,
        "scope": "All received LowState fields, each SDK Write attempt, each control/policy step and recurrent states. No camera/audio/network-pcap capture.",
        "simulated": args.dry_run or args.sim,
        "backend": "mujoco_dds" if args.sim else "dry_run" if args.dry_run else "robot_dds",
        "policy_profile": args.policy,
        "dds_domain": SIM_DOMAIN if args.sim else 0 if args.interface else None,
    }


def main(policy_profile="cane"):
    if policy_profile not in ("cane", "velocity"):
        raise ValueError("Unknown deployment entry point")
    parser = argparse.ArgumentParser(description="G1 %s: independent 500 Hz position commands and 50 Hz policy" % policy_profile)
    parser.add_argument("interface", nargs="?", help="G1 network interface, e.g. enp3s0; enables real DDS control")
    parser.add_argument("--dry-run", action="store_true", help="No DDS; synthetic state with the real ONNX worker")
    parser.add_argument("--sim", action="store_true", help="MuJoCo DDS only: fixed lo/domain195, no robot MotionSwitcher")
    parser.add_argument("--sim-duration", type=float, default=0., help="Stop simulation control after N seconds; 0 waits for Ctrl+C")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--duration", type=float, default=7., help="Dry-run duration in seconds")
    parser.add_argument("--init-seconds", type=float, default=3.)
    parser.add_argument("--damping-kd", type=float, default=3.)
    parser.add_argument("--cache-dir", type=Path, help="Extract cache snapshots on policy exit, for diagnosis only")
    parser.add_argument("--log-dir", type=Path, default=HERE / "logs",
                        help="Parent for a unique run directory; complete logging is enabled by default")
    parser.add_argument("--no-log", action="store_true", help="Explicitly disable diagnostic recording")
    parser.add_argument("--max-vx", type=float, default=1.)
    parser.add_argument("--max-vy", type=float, default=1.)
    parser.add_argument("--max-wz", type=float)
    args = parser.parse_args()
    args.policy = policy_profile
    try:
        interface, domain = connection_settings(args.interface, simulation=args.sim, dry_run=args.dry_run)
    except ValueError as error:
        parser.error(str(error))
    if not np.isfinite(args.sim_duration) or args.sim_duration < 0 or (args.sim_duration and not args.sim):
        parser.error("--sim-duration must be nonnegative and is only available with --sim")
    velocity = args.policy == "velocity"
    if args.model is None:
        args.model = HERE / "models" / "g1_velocity.onnx" if velocity else MODEL
    if args.contract is None:
        args.contract = HERE / ("policy_contract_velocity.json" if velocity else "policy_contract.json")
    if args.max_wz is None:
        args.max_wz = 1. if velocity else 1.25
    for value in (args.duration, args.init_seconds, args.damping_kd):
        if not np.isfinite(value) or value <= 0:
            parser.error("Duration, initialization time and damping gain must be positive finite values")
    limits = (args.max_vx, args.max_vy, args.max_wz)
    if any(not np.isfinite(v) or v < 0 or v > cap for v, cap in zip(limits, (1., 1., 1. if velocity else 1.25))):
        parser.error("Command limits exceed this profile's symmetric training ranges")
    contract = load_contract(args.contract)
    expected_type = "g1_velocity" if velocity else "cane_v6"
    if contract.get("policy_type", "cane_v6") != expected_type:
        parser.error("Deployment entry point and contract policy_type do not match")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    if digest != contract["sources"]["onnx"]["sha256"]:
        parser.error("Model SHA-256 differs from the audited policy_contract.json")
    from control_runtime import CommandGuard, SharedCommands, control_worker
    context = mp.get_context("spawn")
    commands = SharedCommands(context)
    guard = CommandGuard(commands, damping_kd=args.damping_kd)
    robot, process, status, command = None, None, None, None
    states = None
    stopping = False
    status_printer = LatestStatusPrinter()
    recorder, send_log = None, None
    log_clients = {}

    def log_event(message):
        status_printer.submit_event(message)
        log_json(send_log, "event", {"message": message})

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        if not args.no_log:
            from flight_recorder import Recorder
            run_name = time.strftime("%Y%m%d_%H%M%S") + "_%d_%d" % (time.time_ns() % 1000000000, os.getpid())
            run_directory = args.log_dir.expanduser().resolve() / run_name
            recorder = Recorder(context, run_directory, log_metadata(args, contract, digest))
            log_clients = recorder.start()
            send_log = log_clients["send"]
            log_event("[Log] 完整日志目录：%s" % run_directory)
        if interface:
            robot = RobotDDS(interface, domain=domain, log_client=log_clients.get("state"))
            states = robot.receiver
        else:
            states = SharedRobotState(context)
        process = context.Process(target=control_worker,
            args=(commands, states, contract, args.init_seconds, args.damping_kd, limits,
                  str(args.model), str(args.cache_dir) if args.cache_dir else None,
                  log_clients.get("policy")),
            name="g1-control-50hz", daemon=True)
        process.start()
        ready_deadline = time.monotonic() + 30.
        while not commands.ready.wait(.1):
            if stopping or not process.is_alive() or time.monotonic() > ready_deadline:
                raise RuntimeError("Control worker did not become ready")
        if commands.failed.value:
            raise RuntimeError(commands.errors.get(timeout=2.))
        if stopping:
            return
        if robot:
            deadline = time.monotonic() + 10.
            while status is None and time.monotonic() < deadline and not stopping:
                if not robot.receiver_ok:
                    try:
                        detail = states.errors.get(timeout=.2)
                    except Empty:
                        detail = "receiver process stopped"
                    raise RuntimeError(f"LowState receiver failed: {detail}")
                status = states.read_status(status)
                if status is None:
                    time.sleep(.01)
            if status is None:
                raise RuntimeError(f"No valid PR G1-29 LowState in 10 s (rejected={robot.bad_states})")
            if stopping:
                return
            if args.sim:
                # Only reachable through fixed loopback/domain195. Hardware
                # startup still requires successful MotionSwitcher release.
                robot.released = True
                log_event("[Simulation] lo/domain195；使用模拟LowState，未调用实机运动控制服务。")
            else:
                robot.release_motion(log=log_event)
        commands.enabled.set()
        log_event("Ready: DAMPING. L2+Up -> DEFAULT (3x PD); release + L2+Up -> POLICY; in POLICY, release + L2+Up -> DAMPING; L2+Down -> DAMPING anytime.")
        start = time.monotonic()
        scheduler, timing = Deadline(), LoopTiming()
        rate_meter = LoopRateMeter(start, worker_count=commands.loops.value)
        rx_report_time, rx_report_count = start, states.received_count.value
        count = 0
        worker_error_reported = receiver_error_reported = False
        last_mode, last_reason = None, None
        synthetic_q = np.array(contract["default_joint_pos"], dtype=np.float32)
        last_frame = None
        while not stopping:
            loop_started = time.monotonic()
            elapsed = loop_started - start
            if args.sim and args.sim_duration and elapsed >= args.sim_duration:
                break
            if args.dry_run:
                if elapsed >= args.duration:
                    break
                old_q = synthetic_q.copy()
                if last_frame is not None and guard.mode != Mode.DAMPING:
                    synthetic_q += .1 * (last_frame.q - synthetic_q)
                keys = 0
                if .25 <= elapsed < .35 or args.init_seconds + .5 <= elapsed < args.init_seconds + .6:
                    keys = L2 | UP
                if elapsed >= args.duration - .5:
                    keys = L2 | DOWN
                states.publish(RobotState(synthetic_q.copy(), (synthetic_q-old_q)/SEND_DT,
                    np.array([1., 0., 0., 0.]), np.zeros(3), keys, (0., 0., 0.), loop_started))
            # The sender reads scalar status and the latest finalized command.
            # Observation, joystick, interpolation and target checks live at 50 Hz.
            status = states.read_status(status)
            command = commands.read(command)
            now = time.monotonic()
            frame = guard.select(now, status, command,
                worker_ok=(not commands.failed.value and process.is_alive()
                           and (robot is None or robot.receiver_ok)))
            work_seconds = time.monotonic() - loop_started
            publish_frame(robot, status, frame, send_log, scheduler, work_seconds)
            last_frame = frame
            timing.add(work_seconds, robot.transport.last_prepare_seconds if robot else 0.,
                       robot.transport.last_write_seconds if robot else 0., scheduler.lateness)
            count += 1
            if (guard.mode, guard.reason) != (last_mode, last_reason):
                log_event(f"mode={guard.mode.name}: {guard.reason}")
                last_mode, last_reason = guard.mode, guard.reason
            now = time.monotonic()
            policy_count = command.model_count if command is not None else 0
            rates = rate_meter.sample(now, count, commands.loops.value, policy_count)
            if rates is not None:
                if commands.failed.value and not worker_error_reported:
                    try:
                        detail = commands.errors.get_nowait()
                    except Empty:
                        pass
                    else:
                        log_event(f"Control worker error: {detail}")
                        worker_error_reported = True
                if robot and states.failed.value and not receiver_error_reported:
                    try:
                        detail = states.errors.get_nowait()
                    except Empty:
                        pass
                    else:
                        log_event(f"LowState receiver error: {detail}")
                        receiver_error_reported = True
                send_hz, worker_hz, model_hz = rates
                infer_ms = command.infer_seconds * 1000 if command is not None and guard.mode == Mode.POLICY else 0.
                rx_count = states.received_count.value
                rx_hz = (rx_count-rx_report_count)/(now-rx_report_time)
                rx_report_count, rx_report_time = rx_count, now
                state_age_ms = (now-status.received)*1000 if status is not None else float("inf")
                timing_report = timing.report()
                log_dropped = sum(client.dropped for client in log_clients.values())
                log_failed = recorder.failed if recorder is not None else False
                if send_log is not None:
                    log_json(send_log, "rates", {
                        "mode": guard.mode.name, "send_hz": send_hz,
                        "control_hz": worker_hz, "model_hz": model_hz, "infer_ms": infer_ms,
                        "missed_send_slots": scheduler.missed,
                        "state_age_ms": state_age_ms if np.isfinite(state_age_ms) else None,
                        "receive_hz": rx_hz, "timing": timing_report,
                        "log_dropped": log_dropped, "log_failed": log_failed,
                        "log_error": recorder.error if log_failed else None,
                    })
                status_printer.submit(f"mode={guard.mode.name} | 发送循环={send_hz:.1f} Hz | "
                    f"推理循环={worker_hz:.1f} Hz | 模型调用={model_hz:.1f} Hz | "
                    f"infer_ms={infer_ms:.3f} | missed_send_slots={scheduler.missed} | "
                    f"state_age_ms={state_age_ms:.1f} | 接收={rx_hz:.1f} Hz | {timing_report} | "
                    f"log_drop={log_dropped} | log_error={recorder.error if log_failed else 'none'}")
            scheduler.wait()
        log_event(f"Stopped: send iterations={count}, missed slots={scheduler.missed}")
    except BaseException as error:
        log_event(f"Controller exception: {type(error).__name__}: {error}")
        raise
    finally:
        commands.enabled.clear()
        # The sender's prebuilt damping command never waits for the control worker.
        if robot and robot.released and status is not None:
            end = time.monotonic() + .5
            scheduler = Deadline()
            while time.monotonic() < end:
                try:
                    status = states.read_status(status)
                    frame = guard.select(time.monotonic(), status, command, worker_ok=False)
                    publish_frame(robot, status, frame, send_log, scheduler)
                except Exception as error:
                    log_event(f"Shutdown damping write failed: {error}")
                    break
                scheduler.wait()
        try:
            commands.stop.set()
            if process is not None:
                process.join(3.)
                if process.is_alive():
                    log_event("Control worker did not exit; terminating after damping")
                    process.terminate()
                    process.join(1.)
                    record_log_error(log_clients.get("policy"),
                                     "Control worker required forced termination; tail records may be missing")
            if robot:
                robot.close()
        finally:
            try:
                if recorder is not None:
                    summary = recorder.close(timeout=10.)
                    status_printer.submit_event("[Log] 完整=%s，错误=%s" % (
                        summary.get("healthy", False), summary.get("errors", [])))
            finally:
                status_printer.close()


if __name__ == "__main__":
    main()
