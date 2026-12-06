#!/usr/bin/env python3
"""Isolated SDK2 G1 MuJoCo simulation: lo, DDS domain 195 only.

Consumes the same HG LowCmd fields as deployment and publishes complete, CRC
checked HG LowState feedback. This is a nominal physics model, not firmware or
hardware identification. Artificial startup support is always reported.
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import signal
import struct
import sys
import threading
import time

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np

from sim_physics import (
    DOWN, L2, UP, DelayLine, G1Plant, MotorCommand, SIM_DOMAIN, SIM_INTERFACE,
    gain_mode, quaternion_rpy,
)

HERE = Path(__file__).resolve().parent


def pack_remote(keys, axes):
    """SDK wireless_remote byte layout: lx@4, rx@8, ry@12, ly@20."""
    lx, ly, rx = axes
    values = np.asarray((lx, ly, rx))
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1.:
        raise ValueError("Remote axes must be finite and within [-1,1]")
    data = bytearray(40)
    struct.pack_into("<H", data, 2, int(keys))
    for offset, value in ((4, lx), (8, rx), (12, 0.), (20, ly)):
        struct.pack_into("<f", data, offset, float(value))
    return bytes(data)


def fill_lowstate(message, sample, remote, crc):
    """One coherent physical snapshot; retained delayed samples retain ticks."""
    message.mode_pr, message.mode_machine = 0, 5
    message.tick = sample["tick"]
    message.version[:] = [1, 0]
    for index in range(29):
        motor = message.motor_state[index]
        motor.mode = 1
        for name in ("q", "dq", "ddq", "tau_est"):
            setattr(motor, name, float(sample[name][index]))
        motor.motorstate = 0
        # Temperature and voltage are placeholders, explicitly documented.
        motor.temperature[:] = [25, 25]
        motor.vol = 48.
    imu = message.imu_state
    imu.quaternion[:] = [float(x) for x in sample["quaternion"]]
    imu.gyroscope[:] = [float(x) for x in sample["gyro"]]
    imu.accelerometer[:] = [float(x) for x in sample["accelerometer"]]
    imu.rpy[:] = list(quaternion_rpy(sample["quaternion"]))
    imu.temperature = 25
    message.wireless_remote[:] = remote
    message.crc = crc.Crc(message)
    return message


class CommandInbox:
    """DDS callback copies immutable commands; only physics owns MuJoCo data."""
    def __init__(self, crc):
        self.crc = crc
        self.lock = threading.Lock()
        self.pending = deque(maxlen=8192)
        self.received = self.rejected = self.overflows = 0
        self.last_error = None
        self.first_received = None
        self.latest = None

    def on_command(self, message):
        stamp = time.monotonic()
        try:
            if message.mode_pr != 0 or message.mode_machine != 5:
                raise ValueError("Expected PR mode 0 and G1 machine mode 5")
            if self.crc.Crc(message) != message.crc:
                raise ValueError("LowCmd CRC mismatch")
            motors = message.motor_cmd[:29]
            values = [[getattr(motor, name) for motor in motors]
                      for name in ("q", "dq", "kp", "kd", "tau")]
            with self.lock:
                command = MotorCommand.from_arrays(
                    *values, enabled=[motor.mode for motor in motors], received=stamp,
                    sequence=self.received + 1)
                if len(self.pending) == self.pending.maxlen:
                    self.overflows += 1
                self.pending.append(command)
                self.received += 1
                self.latest = command
                if self.first_received is None:
                    self.first_received = stamp
        except Exception as error:
            self.rejected += 1
            self.last_error = "%s: %s" % (type(error).__name__, error)

    def drain(self):
        with self.lock:
            items = list(self.pending)
            self.pending.clear()
        return items


class RemoteInput:
    """Xbox Linux/SDL layouts plus optional viewer keyboard controls."""
    def __init__(self, joystick="none", device=0, layout="linux"):
        self.lock = threading.Lock()
        self.keys_until = 0.
        self.keys = 0
        self.axes = [0., 0., 0.]
        self.support_override = None
        self.support_current = True
        self.stop_requested = False
        self.pygame = self.joystick = None
        self.layout = layout
        self.device_name = None
        if joystick == "xbox":
            import pygame
            self.pygame = pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() <= device:
                pygame.quit()
                raise RuntimeError("Xbox controller not found; connect it or use --joystick none")
            self.joystick = pygame.joystick.Joystick(device)
            self.joystick.init()
            self.device_name = self.joystick.get_name()
            if self.joystick.get_numaxes() < 6:
                self.close()
                raise RuntimeError("Xbox layout requires 6 axes; select a compatible device")

    def key_callback(self, code):
        with self.lock:
            key = chr(code).upper() if 0 <= code < 256 else ""
            if key == "1":
                self.keys, self.keys_until = L2 | UP, time.monotonic() + .18
            elif key == "2":
                self.keys, self.keys_until = L2 | DOWN, time.monotonic() + .5
            elif key == " ":
                self.support_override = not self.support_current
            elif key in "WSADQE" and key:
                axis, sign = {"W": (1, 1), "S": (1, -1), "A": (0, -1),
                              "D": (0, 1), "Q": (2, -1), "E": (2, 1)}[key]
                self.axes[axis] = float(np.clip(self.axes[axis] + sign * .1, -.5, .5))
            elif key == "X":
                self.axes[:] = [0., 0., 0.]

    def read(self, now):
        with self.lock:
            if self.joystick is None:
                return (self.keys if now < self.keys_until else 0), tuple(self.axes)
            pygame = self.pygame
            pygame.event.pump()
            if not self.joystick.get_init():
                raise RuntimeError("Xbox controller disconnected")
            axis = self.joystick.get_axis
            # Official SDK simulator's Linux mapping: LX0 LY1 LT2 RX3 RY4 RT5.
            lt, rx = ((2, 3) if self.layout == "linux" else (4, 2))
            keys = (L2 if axis(lt) > 0. else 0) | (self.keys if now < self.keys_until else 0)
            if self.joystick.get_numhats():
                horizontal, vertical = self.joystick.get_hat(0)
                if vertical > 0: keys |= UP
                if vertical < 0: keys |= DOWN
                if horizontal > 0: keys |= 1 << 13
                if horizontal < 0: keys |= 1 << 15
            else:
                # SDL GameController button indices for D-pad up/down.
                for button, bit in ((11, UP), (12, DOWN)):
                    if self.joystick.get_numbuttons() > button and self.joystick.get_button(button):
                        keys |= bit
            return keys, (float(np.clip(axis(0), -1., 1.)),
                          float(np.clip(-axis(1), -1., 1.)),
                          float(np.clip(axis(rx), -1., 1.)))

    def close(self):
        if self.pygame is not None:
            self.pygame.quit()
            self.pygame = self.joystick = None


class AutomaticScenario:
    """Finite button edges; POLICY acknowledgement inferred from nominal PD."""
    def __init__(self, name):
        self.name = name
        self.started = self.default_pressed = self.policy_pressed = self.policy_since = None

    def remote(self, now, first_command, mode):
        if first_command is None:
            return 0, (0., 0., 0.)
        if self.started is None:
            self.started = first_command
        if self.default_pressed is None and now - self.started >= .35:
            self.default_pressed = now
        keys = 0
        if self.default_pressed is not None:
            if now - self.default_pressed < .18:
                keys = L2 | UP
            elif (self.policy_pressed is None and mode == "DEFAULT"
                  and now - self.default_pressed >= 3.7):
                self.policy_pressed = now
        if self.policy_pressed is not None and now - self.policy_pressed < .18:
            keys = L2 | UP
        if mode == "POLICY" and self.policy_since is None:
            self.policy_since = now
        forward_axis = 0.
        if self.name == "walk" and self.policy_since is not None and mode == "POLICY":
            age = now - self.policy_since
            # Raw stick values correspond to vx=.13/.4 with cane's default
            # .08 deadzone and 1m/s full-scale; other profiles may differ.
            if 2. <= age < 5.: forward_axis = .08 + .92 * .13
            elif 5. <= age < 8.: forward_axis = .08 + .92 * .4
        return keys, (0., forward_axis, 0.)


class TraceWriter:
    """Bounded background gzip CSV output, never blocks a physics step."""
    ARRAYS = ("q", "dq", "target", "kp", "kd", "requested_tau", "applied_tau", "tau_est")
    def __init__(self, path):
        self.queue = queue.Queue(maxsize=4096)
        self.dropped = self.written = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, args=(path,), daemon=True,
                                       name="g1-sim-trace")
        self.thread.start()

    def _run(self, path):
        try:
            with gzip.open(str(path), "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
                writer = csv.writer(stream)
                writer.writerow(["wall_elapsed", "sim_time", "mode", "support", "command_sequence",
                                 "command_age_ms", "root_x", "root_y", "root_z", "tilt_deg",
                                 "keys", "lx", "ly", "rx", "saturated_joints", "contacts"] +
                                ["%s_%d" % (name, i) for name in self.ARRAYS for i in range(29)])
                while True:
                    row = self.queue.get()
                    if row is None: break
                    writer.writerow(row)
                    self.written += 1
        except BaseException as error:
            self.error = "%s: %s" % (type(error).__name__, error)

    def emit(self, elapsed, sample, command, mode, keys, axes, now):
        row = [elapsed, sample["sim_time"], mode, int(sample["support"]), command.sequence,
               (now - command.received) * 1000., *sample["root_pos"],
               math.degrees(sample["tilt_rad"]), keys, *axes,
               int(sample["saturated"].sum()), sample["contacts"]]
        for name in self.ARRAYS:
            row.extend(sample[name].tolist())
        try:
            self.queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def close(self):
        deadline = time.monotonic() + 5.
        while self.thread.is_alive() and time.monotonic() < deadline:
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                pass
        self.thread.join(max(0., deadline - time.monotonic()))
        if self.thread.is_alive():
            self.error = self.error or "Trace writer did not drain before timeout"


def arguments(argv=None, policy_profile=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if policy_profile is None:
        parser.add_argument("--policy", choices=("cane", "velocity"), default="cane")
    elif policy_profile not in ("cane", "velocity"):
        raise ValueError("Unknown simulation profile")
    else:
        parser.set_defaults(policy=policy_profile)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--scenario", choices=("manual", "stand", "walk"), default="manual")
    parser.add_argument("--joystick", choices=("xbox", "none"), default=None)
    parser.add_argument("--joystick-device", type=int, default=0)
    parser.add_argument("--xbox-layout", choices=("linux", "sdl"), default="linux")
    parser.add_argument("--duration", type=float, default=0., help="Wall seconds; 0 means GUI unlimited or headless 30s")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--physics-dt", type=float, default=.001,
                        help="Physics and explicit motor PD period; default 1ms")
    parser.add_argument("--state-hz", type=float, default=500., help="LowState publication rate, independent from physics")
    parser.add_argument("--initial-foot-clearance", type=float, default=.002)
    parser.add_argument("--command-delay-ms", type=float, default=0.)
    parser.add_argument("--state-delay-ms", type=float, default=0.)
    parser.add_argument("--motor-tau-ms", type=float, default=0.)
    parser.add_argument("--effort-scale", type=float, default=1.)
    parser.add_argument("--extra-joint-damping", type=float, default=0.)
    parser.add_argument("--extra-joint-friction", type=float, default=0.)
    parser.add_argument("--command-timeout-ms", type=float, default=100.)
    parser.add_argument("--support-release-delay", type=float, default=.3,
                        help="Release initial base support this many seconds after POLICY PD is detected")
    parser.add_argument("--keep-support", action="store_true", help="Diagnostic ONLY; cannot validate unassisted motion")
    args = parser.parse_args(argv)
    if args.joystick is None:
        args.joystick = "xbox" if args.scenario == "manual" else "none"
    if args.headless and args.duration == 0:
        args.duration = 30.
    for name in ("duration", "command_delay_ms", "state_delay_ms", "motor_tau_ms",
                 "extra_joint_damping", "extra_joint_friction", "support_release_delay"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error("%s must be nonnegative and finite" % name)
    for name in ("physics_dt", "state_hz", "effort_scale", "command_timeout_ms"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error("%s must be positive and finite" % name)
    if not .0005 <= args.physics_dt <= .002:
        parser.error("Explicit PD requires --physics-dt between 0.0005 and 0.002 seconds")
    divisor = 1. / (args.physics_dt * args.state_hz)
    if divisor < 1 or not math.isclose(divisor, round(divisor), rel_tol=0., abs_tol=1e-7):
        parser.error("--state-hz must divide the physics frequency exactly")
    if not math.isfinite(args.initial_foot_clearance) or not 0 <= args.initial_foot_clearance <= .1:
        parser.error("--initial-foot-clearance must lie within [0,.1] metres")
    if max(args.command_delay_ms, args.state_delay_ms, args.motor_tau_ms) > 1000:
        parser.error("Delays and motor time constant must not exceed 1000ms")
    if args.joystick_device < 0:
        parser.error("Joystick device must be nonnegative")
    return args


def main(argv=None, policy_profile=None):
    args = arguments(argv, policy_profile)
    contract_path = HERE / ("policy_contract.json" if args.policy == "cane" else "policy_contract_velocity.json")
    model_path = HERE / "sim_assets" / ("g1_cane.xml" if args.policy == "cane" else "g1_velocity.xml")
    contract = json.loads(contract_path.read_text())
    plant = G1Plant(model_path, contract, args.physics_dt, args.effort_scale,
                    args.motor_tau_ms / 1000., args.extra_joint_damping, args.extra_joint_friction,
                    args.initial_foot_clearance)
    destination = args.output_dir or HERE / "sim_runs" / (
        time.strftime("%Y%m%d_%H%M%S") + "_%s_%d_%d" % (args.policy, time.time_ns() % 1000000000, os.getpid()))
    destination = destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    remote = None
    from dds_runtime import configure_native_dds
    configure_native_dds()
    sys.path.insert(0, str(HERE / "vendor" / "unitree_sdk2_python"))
    from command_transport import FastCRC
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    inbox, state_crc = CommandInbox(FastCRC()), FastCRC()
    commands = DelayLine(args.command_delay_ms / 1000.)
    states = DelayLine(args.state_delay_ms / 1000.)
    scenario = AutomaticScenario(args.scenario)
    state_message = unitree_hg_msg_dds__LowState_()
    publisher = subscriber = viewer = trace = None
    started = time.monotonic()
    metadata = {
        "simulated": True, "physical_robot_connected": False,
        "interface": SIM_INTERFACE, "domain": SIM_DOMAIN,
        "command_topic": "rt/lowcmd", "state_topic": "rt/lowstate",
        "python": sys.version, "architecture": platform.machine(),
        "mujoco": plant.mj.__version__, "model": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "contract_sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "xbox_name": None, "initial_support": "Physical world-to-pelvis weld, released explicitly; all supported samples marked",
        "control": "Each physics step evaluates LowCmd PD once, torque clipping then optional first-order motor lag",
        "state_rate": "Independent configured LowState rate; delayed states retain original physics ticks",
        "mode_detection": "DAMPING/DEFAULT/POLICY inferred from received Kp/Kd; cross-check controller flight log",
        "limits": ["No identified real motor dynamics, parallel-linkage firmware, backlash or thermal model",
                   "Nominal training geometry/inertia; friction, latency and motor lag are adjustable hypotheses",
                   "State temperatures=25C, voltages=48V and motor status=0 are placeholders",
                   "Startup support prevents falling while waiting, and is not evidence of stable walking",
                   "No MotionSwitcher server; use controller --sim, which is restricted to this isolated DDS domain"],
    }
    (destination / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    published = missed = 0
    support = True
    support_released_at = policy_since = first_fall = None
    unassisted_steps = unassisted_policy_steps = 0
    min_z, max_tilt, max_waist_error = math.inf, 0., 0.
    mode = "DAMPING"
    error = None
    status_since, status_steps, status_rx = started, 0, 0
    last_view = last_remote = -math.inf
    state_stride = int(round(1. / (args.state_hz * args.physics_dt)))
    watchdog_steps = watchdog_policy_steps = 0
    watchdog_steps_by_command_mode = {}
    late_command_mode = None
    last_command_mode = None
    run_ended = None
    keys, axes = 0, (0., 0., 0.)
    deadline = started
    try:
        remote = RemoteInput(args.joystick, args.joystick_device, args.xbox_layout)
        metadata["xbox_name"] = remote.device_name
        (destination / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        # Deliberately no CLI override: this process can never bind to a robot NIC/domain.
        ChannelFactoryInitialize(SIM_DOMAIN, SIM_INTERFACE)
        publisher = ChannelPublisher("rt/lowstate", LowState_)
        publisher.Init()
        subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
        subscriber.Init(inbox.on_command, 0)
        trace = TraceWriter(destination / "physics.csv.gz")
        if not args.headless:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(plant.model, plant.data, key_callback=remote.key_callback)
        print("[SIM] %s | lo/domain195 | physics/PD %.1f Hz | state %.1f Hz | startup weld ON" %
              (args.policy, 1. / args.physics_dt, args.state_hz), flush=True)
        print("[SIM] Xbox LT+Up: mode advance/exit; LT+Down: damping. Keyboard 1/2: same chords; W/S A/D Q/E: sticks; X: zero; Space: support override.", flush=True)
        print("[SIM] Output: %s" % destination, flush=True)
        # Startup/library loading is not part of the measured simulation interval.
        started = status_since = deadline = time.monotonic()
        while not stop.is_set():
            now = time.monotonic()
            elapsed = now - started
            if args.duration and elapsed >= args.duration:
                break
            if viewer is not None and not viewer.is_running():
                break
            for item in inbox.drain():
                commands.put(item.received, item)
            received_command = commands.get(now)
            mode = gain_mode(received_command, contract)
            last_command_mode = mode if received_command is not None else None
            if received_command is None or now - received_command.received > args.command_timeout_ms / 1000. + args.command_delay_ms / 1000.:
                command = MotorCommand.damping(now)
                if inbox.first_received is not None:
                    mode = "WATCHDOG_DAMPING"
                    watchdog_steps += 1
                    late_command_mode = last_command_mode or "NONE"
                    watchdog_steps_by_command_mode[late_command_mode] = (
                        watchdog_steps_by_command_mode.get(late_command_mode, 0) + 1)
                    if policy_since is not None:
                        watchdog_policy_steps += 1
            else:
                command = received_command
            if mode == "POLICY" and policy_since is None:
                policy_since = now
            if args.scenario == "manual":
                if now - last_remote >= .01:
                    keys, axes = remote.read(now)
                    last_remote = now
            else:
                keys, axes = scenario.remote(now, inbox.first_received, mode)
            if args.keep_support:
                support = True
            elif remote.support_override is not None:
                support = remote.support_override
            elif policy_since is not None and now - policy_since >= args.support_release_delay:
                support = False
            remote.support_current = support
            if not support and support_released_at is None:
                support_released_at = now
                print("[SIM] Artificial support RELEASED; unassisted physics begins.", flush=True)
            if first_fall is not None:
                keys, axes = L2 | DOWN, (0., 0., 0.)
                if args.headless and now - first_fall >= .4:
                    break
            elif args.duration and args.duration - elapsed < .4:
                keys, axes = L2 | DOWN, (0., 0., 0.)
            if inbox.first_received is None:
                # Keep an explicitly supported, neutral initial pose while no
                # controller exists. Simulation time and feedback ticks still advance.
                plant.data.qpos[plant.qadr] = plant.default
                plant.data.qvel[:] = 0.
            sample = plant.step(command, support)
            sample["remote"] = pack_remote(keys, axes)
            sampled_wall = time.monotonic()
            states.put(sampled_wall, sample)
            if plant.steps % state_stride == 0:
                delivered = states.get(sampled_wall)
                if delivered is not None:
                    fill_lowstate(state_message, delivered, delivered["remote"], state_crc)
                    if not publisher.Write(state_message):
                        raise RuntimeError("Simulator LowState DDS write failed")
                    published += 1
            if not support:
                unassisted_steps += 1
                if mode == "POLICY":
                    unassisted_policy_steps += 1
                    min_z = min(min_z, float(sample["root_pos"][2]))
                    max_tilt = max(max_tilt, math.degrees(sample["tilt_rad"]))
                    max_waist_error = max(max_waist_error, float(np.max(np.abs(sample["q"][12:15] - sample["target"][12:15]))))
                    if first_fall is None and (sample["root_pos"][2] < .45 or sample["tilt_rad"] > math.pi / 3):
                        first_fall = now
                        print("[SIM] FALL criterion met during unassisted POLICY; remote requests DAMPING.", flush=True)
            trace.emit(elapsed, sample, command, mode, keys, axes, now)
            if viewer is not None and now - last_view >= .02:
                viewer.sync()
                last_view = now
            if now - status_since >= 1.:
                interval = now - status_since
                print("[SIM] mode=%s | physics=%.1f Hz | command_rx=%.1f Hz | RTF=%.3f | support=%s | z=%.3f | waist_q=%s | waist_target=%s | missed=%d | rejected=%d" %
                      (mode, (plant.steps-status_steps)/interval, (inbox.received-status_rx)/interval,
                       sample["sim_time"]/max(elapsed, 1e-9), support, sample["root_pos"][2],
                       np.array2string(sample["q"][12:15], precision=3),
                       np.array2string(sample["target"][12:15], precision=3), missed, inbox.rejected), flush=True)
                status_since, status_steps, status_rx = now, plant.steps, inbox.received
            deadline += args.physics_dt
            remaining = deadline - time.monotonic()
            if remaining < 0:
                skipped = int(-remaining / args.physics_dt) + 1
                missed += skipped
                deadline += skipped * args.physics_dt
            stop.wait(max(0., deadline - time.monotonic()))
    except BaseException as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
        raise
    finally:
        run_ended = time.monotonic()
        # Each cleanup is independent; always retain the run summary.
        cleanup_errors = []
        for resource in (subscriber, publisher, viewer, remote, trace):
            if resource is not None:
                try:
                    (getattr(resource, "Close", None) or resource.close)()
                except Exception as exc:
                    cleanup_errors.append("%s: %s" % (type(resource).__name__, exc))
        elapsed = run_ended - started
        recording_healthy = bool(error is None and not cleanup_errors and trace is not None
            and trace.error is None and trace.dropped == 0 and inbox.overflows == 0
            and commands.dropped == 0 and states.dropped == 0)
        timing_healthy = .95 <= plant.data.time / max(elapsed, 1e-9) <= 1.05
        required_seconds = 8. if args.scenario == "walk" else 2.
        scenario_passed = bool(args.scenario != "manual" and recording_healthy and timing_healthy
            and inbox.rejected == 0 and first_fall is None
            and watchdog_steps_by_command_mode.get("POLICY", 0) == 0
            and unassisted_policy_steps * args.physics_dt >= required_seconds)
        summary = {
            "simulated": True, "physical_robot_connected": False, "error": error,
            "cleanup_errors": cleanup_errors,
            "recording_healthy": recording_healthy, "timing_healthy": timing_healthy,
            "scenario_passed": scenario_passed if args.scenario != "manual" else None,
            "elapsed_seconds": elapsed, "simulation_seconds": float(plant.data.time),
            "real_time_factor": plant.data.time / max(elapsed, 1e-9),
            "physics_steps": plant.steps, "physics_hz": plant.steps / max(elapsed, 1e-9),
            "published_states": published, "received_commands": inbox.received,
            "rejected_commands": inbox.rejected, "last_rejection": inbox.last_error,
            "command_queue_overflows": inbox.overflows, "command_delay_drops": commands.dropped,
            "state_delay_drops": states.dropped, "missed_physics_slots": missed,
            "watchdog_steps": watchdog_steps, "watchdog_after_policy_steps": watchdog_policy_steps,
            "watchdog_policy_command_steps": watchdog_steps_by_command_mode.get("POLICY", 0),
            "watchdog_steps_by_command_mode": watchdog_steps_by_command_mode,
            "late_command_mode": late_command_mode, "last_command_mode": last_command_mode,
            "policy_detected": policy_since is not None,
            "support_released": support_released_at is not None,
            "support_active_at_exit": support, "unassisted_steps": unassisted_steps,
            "unassisted_policy_steps": unassisted_policy_steps,
            "unassisted_policy_seconds": unassisted_policy_steps * args.physics_dt,
            "fall_detected": first_fall is not None,
            "fall_wall_elapsed": first_fall-started if first_fall is not None else None,
            "policy_minimum_root_z": min_z if math.isfinite(min_z) else None,
            "policy_maximum_tilt_degrees": max_tilt,
            "policy_maximum_waist_tracking_error_rad": max_waist_error,
            "trace_records": trace.written if trace else 0,
            "trace_dropped": trace.dropped if trace else 0,
            "trace_error": trace.error if trace else None,
            "interpretation": "Only unsupported POLICY samples assess this simulated run; finite passing motion does not establish real-robot safety or stability.",
        }
        (destination / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print("[SIM] Finished: %s" % destination, flush=True)
    if first_fall is not None:
        return 2
    if not recording_healthy or not timing_healthy or (args.scenario != "manual" and not scenario_passed):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
