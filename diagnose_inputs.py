#!/usr/bin/env python3
"""Read-only G1 input recording: LowState subscriber only, no model or commands."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time

import numpy as np

from g1_cane_controller import HERE, MODEL, StateDecoder, joystick_command
from cane_policy import projected_gravity_wxyz

SAMPLE_DT = .02
STALE_SECONDS = .1


@dataclass(frozen=True)
class ReceivedInput:
    state: object
    tick: int
    sequence: int


class InputReceiver:
    """Publish a coherent state/tick pair; shutdown freezes further callbacks."""

    def __init__(self, decoder=None):
        self.decoder = StateDecoder() if decoder is None else decoder
        self.lock = threading.Lock()
        self.latest = None
        self.stopped = False
        self.accepted = self.duplicates = 0
        self.callback_error = None
        self.last_message = None

    def on_state(self, message):
        with self.lock:
            if self.stopped:
                return
            try:
                self.last_message = {"tick": int(message.tick),
                                     "mode_pr": int(message.mode_pr),
                                     "mode_machine": int(message.mode_machine)}
                previous = self.decoder.latest
                rejected = self.decoder.bad_states
                self.decoder.on_state(message)
                if self.decoder.latest is not previous:
                    self.accepted += 1
                    self.latest = ReceivedInput(self.decoder.latest, int(message.tick), self.accepted)
                elif self.decoder.bad_states == rejected:
                    self.duplicates += 1
            except Exception as error:
                self.callback_error = "%s: %s" % (type(error).__name__, error)

    def snapshot(self):
        with self.lock:
            return self.latest, {
                "accepted_states": self.accepted,
                "duplicate_ticks": self.duplicates,
                "rejected_states": self.decoder.bad_states,
                "callback_error": self.callback_error,
                "last_message": self.last_message,
            }

    def freeze(self):
        with self.lock:
            self.stopped = True


class InputRecording:
    """50 Hz samples retain missing/stale/repeated state explicitly."""

    def __init__(self, start, limits=(1., 1., 1.25)):
        self.start, self.limits = start, limits
        self.rows = []
        self.last_sequence = 0

    def append(self, now, packet):
        state = packet.state if packet is not None else None
        age = now - state.received if state is not None else float("nan")
        sequence = packet.sequence if packet is not None else 0
        row = {
            "elapsed": now - self.start, "sampled_monotonic": now,
            "received_monotonic": state.received if state is not None else float("nan"),
            "tick": packet.tick if packet is not None else -1,
            "sequence": sequence, "keys": state.keys if state is not None else -1,
            "present": state is not None,
            "fresh": state is not None and 0 <= age <= STALE_SECONDS,
            "new_tick": packet is not None and sequence != self.last_sequence,
            "state_age": age,
        }
        for name, size, source in (("q", 29, "q"), ("dq", 29, "dq"),
                                   ("quat", 4, "quaternion"), ("gyro", 3, "gyro"),
                                   ("axes", 3, "axes")):
            row[name] = (np.array(getattr(state, source), dtype=np.float32, copy=True)
                         if state is not None else np.full(size, np.nan, np.float32))
        row["command"] = (joystick_command(state.axes, limits=self.limits) if state is not None
                          else np.full(4, np.nan, np.float32))
        row["gravity"] = (projected_gravity_wxyz(state.quaternion) if state is not None
                          else np.full(3, np.nan, np.float32))
        self.rows.append(row)
        self.last_sequence = sequence
        return row

    def arrays(self):
        result = {}
        for name, width in (("q", 29), ("dq", 29), ("quat", 4), ("gyro", 3),
                            ("axes", 3), ("command", 4), ("gravity", 3)):
            result[name] = np.asarray([row[name] for row in self.rows], dtype=np.float32).reshape(-1, width)
        for names, dtype in ((('elapsed', 'sampled_monotonic', 'received_monotonic', 'state_age'), np.float64),
                             (('tick', 'sequence', 'keys'), np.int64),
                             (('present', 'fresh', 'new_tick'), np.bool_)):
            for name in names:
                result[name] = np.asarray([row[name] for row in self.rows], dtype=dtype)
        return result


def format_status(row, stats):
    if not row["present"]:
        return ("只读 | 等待有效 LowState（要求 mode_machine=5, mode_pr=0, CRC/数值有效）"
                " | rejected=%d | last=%s" % (stats["rejected_states"], stats["last_message"]))
    vector = lambda values: "[" + ", ".join("%+.3f" % value for value in values) + "]"
    return ("只读 | %s | axes(lx,ly,rx)=%s | command(vx,vy,wz,waist)=%s | "
            "gravity=%s | max|dq|=%.3f rad/s | state_age_ms=%.1f | "
            "keys=0x%04x | tick=%d | new_tick=%s | rejected=%d" % (
                "FRESH" if row["fresh"] else "STALE", vector(row["axes"]),
                vector(row["command"]), vector(row["gravity"]),
                float(np.max(np.abs(row["dq"]))), row["state_age"] * 1000,
                row["keys"], row["tick"], row["new_tick"], stats["rejected_states"]))


def subscribe_readonly(interface, callback):
    # Deliberately import only the subscription API. Never instantiate RobotDDS,
    # ChannelPublisher, LowCmd, MotionSwitcher or a policy/inference session.
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    ChannelFactoryInitialize(0, interface)
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    try:
        subscriber.Init(callback, 0)
    except BaseException:
        subscriber.Close()
        raise
    return subscriber


def capture(receiver, recording, duration, stop, log=print):
    deadline = next_report = recording.start
    while not stop.is_set():
        packet, stats = receiver.snapshot()
        now = time.monotonic()  # Timestamp after reading the immutable snapshot.
        if now - recording.start >= duration:
            return "duration"
        row = recording.append(now, packet)
        if now >= next_report:
            log(format_status(row, stats))
            next_report = now + 1.
        if stats["callback_error"]:
            raise RuntimeError("LowState callback failed: " + stats["callback_error"])
        deadline += SAMPLE_DT
        now = time.monotonic()
        if deadline <= now:
            deadline += (int((now - deadline) / SAMPLE_DT) + 1) * SAMPLE_DT
        stop.wait(max(0., deadline - now))
    return "signal"


def _sha256(path):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment_metadata(hash_model=False):
    try:
        revision = subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "--short=12", "HEAD"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            check=True, timeout=2.,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {"git_commit": revision, "python": sys.version, "architecture": platform.machine(),
            "contract_sha256": _sha256(HERE / "policy_contract.json"),
            "model_sha256": _sha256(MODEL) if hash_model else None,
            "model_hash_requested": hash_model}


def save_recording(recording, output, stats, elapsed, reason, metadata, error=None):
    arrays = recording.arrays()
    valid = arrays["fresh"]
    summary = dict(metadata)
    summary.update({
        "read_only": True, "sends_commands": False, "topic": "rt/lowstate", "domain": 0,
        "sample_target_hz": 50., "elapsed_seconds": elapsed, "stop_reason": reason, "error": error,
        "sample_count": len(recording.rows), "fresh_samples": int(valid.sum()),
        "missing_samples": int((~arrays["present"]).sum()),
        "stale_samples": int((arrays["present"] & ~valid).sum()),
        "new_tick_samples": int(arrays["new_tick"].sum()), "receiver": stats,
        "axes_order": ["lx", "ly", "rx"],
        "command_order": ["vx", "vy", "pelvis_yaw_rate", "waist_yaw_target"],
        "command_limits": list(recording.limits), "deadzone": .08,
        "joint_order": "G1 SDK motor_state[0:29]", "quaternion_order": "w,x,y,z",
        "state_age_units": "seconds; local receive age, not hardware/network latency",
        "missing_values": "NaN arrays, keys/tick=-1; inspect present/fresh/new_tick masks",
        "sample_hz": len(recording.rows) / elapsed if elapsed > 0 else 0.,
        "npz_file": str(output),
    })
    for name in ("axes", "command"):
        summary[name + "_min"] = arrays[name][valid].min(axis=0).tolist() if valid.any() else None
        summary[name + "_max"] = arrays[name][valid].max(axis=0).tolist() if valid.any() else None
    summary["max_abs_dq"] = float(np.max(np.abs(arrays["dq"][valid]))) if valid.any() else None
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(output), **arrays)
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", help="G1 network interface, e.g. enp3s0")
    parser.add_argument("--duration", type=float, default=10., help="Recording seconds (default: 10)")
    parser.add_argument("--output", type=Path, default=HERE / "cache" / ("inputs_" + time.strftime("%Y%m%d_%H%M%S") + ".npz"),
                        help="NPZ path or basename; JSON summary is saved beside it")
    parser.add_argument("--max-vx", type=float, default=1.)
    parser.add_argument("--max-vy", type=float, default=1.)
    parser.add_argument("--max-wz", type=float, default=1.25)
    parser.add_argument("--hash-model", action="store_true", help="Hash model file once for provenance; no inference")
    args = parser.parse_args(argv)
    limits = (args.max_vx, args.max_vy, args.max_wz)
    if not args.interface.strip() or not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("Interface must be nonempty and duration must be positive and finite")
    if any(not np.isfinite(v) or v < 0 or v > cap for v, cap in zip(limits, (1., 1., 1.25))):
        parser.error("Command limits must match controller limits: vx/vy <= 1, wz <= 1.25")
    if args.output.suffix not in ("", ".npz"):
        parser.error("--output must be a basename or .npz path")
    output = args.output.expanduser().with_suffix(".npz").resolve()
    if output.exists() or output.with_suffix(".json").exists():
        parser.error("Output already exists; choose another --output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = environment_metadata(args.hash_model)
    metadata["interface"] = args.interface
    print("只读输入诊断：不发送命令、不接管控制、不调用模型。请先停止部署控制程序。")
    print("本脚本不停止其他控制器；它们仍可能响应手柄。推杆前须确认机器人处于不会行走的状态；不是复现跌倒。")
    receiver, subscriber = InputReceiver(), None
    stop = threading.Event()
    previous_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, lambda *_: stop.set())
    recording = InputRecording(time.monotonic(), limits)
    reason, error = "duration", None
    try:
        subscriber = subscribe_readonly(args.interface, receiver.on_state)
        recording.start = time.monotonic()
        reason = capture(receiver, recording, args.duration, stop)
    except Exception as caught:
        reason, error = "error", "%s: %s" % (type(caught).__name__, caught)
    finally:
        elapsed = time.monotonic() - recording.start
        receiver.freeze()
        if subscriber is not None:
            try:
                subscriber.Close()
            except Exception as caught:
                reason, error = "error", "Subscriber close failed: %s" % caught
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        _, stats = receiver.snapshot()
        summary_path = save_recording(recording, output, stats, elapsed, reason, metadata, error)
        print("已保存 %d 个样本：%s\n摘要：%s" % (len(recording.rows), output, summary_path))
    if error:
        print(error, file=sys.stderr)
    elif not any(row["fresh"] for row in recording.rows):
        print("没有采集到新鲜有效状态；请检查网卡、LowState 与摘要中的 rejected_states。", file=sys.stderr)
    return 1 if error or not any(row["fresh"] for row in recording.rows) else 0


if __name__ == "__main__":
    sys.exit(main())
