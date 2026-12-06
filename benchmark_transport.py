#!/usr/bin/env python3
"""Exercise real SDK DDS and ONNX using localhost synthetic state only.

The interface (lo), isolated domain (194), and random non-robot topics cannot
be overridden. This program never creates a MotionSwitcher client.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
from queue import Empty
import signal
import sys
import time
import uuid

import g1_cane_controller as controller
import numpy as np


DOMAIN = 194
INTERFACE = "lo"
STATE_HZ = 500.


def simulator(stop, ready, failed, errors, received, crc_errors, state_topic,
              command_topic, default_q, start_time, phase_seconds):
    """A separate process supplies state and counts commands that DDS delivers."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    publisher = subscriber = None
    try:
        from command_transport import FastCRC
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

        ChannelFactoryInitialize(DOMAIN, INTERFACE)
        crc = FastCRC()
        target = [None]

        def on_command(command):
            received.value += 1
            # Verify the first command and then every 50 commands, so the sink
            # itself does not spend most of its time checking repeated CRCs.
            if received.value == 1 or received.value % 50 == 0:
                if crc.Crc(command) != command.crc:
                    crc_errors.value += 1
            if any(motor.kp > 0 for motor in command.motor_cmd[:29]):
                target[0] = np.array([motor.q for motor in command.motor_cmd[:29]],
                                     dtype=np.float32)

        subscriber = ChannelSubscriber(command_topic, LowCmd_)
        subscriber.Init(on_command, 0)
        publisher = ChannelPublisher(state_topic, LowState_)
        publisher.Init()
        state = unitree_hg_msg_dds__LowState_()
        state.mode_machine = 5
        state.mode_pr = 0
        state.imu_state.quaternion = [1., 0., 0., 0.]
        q = np.asarray(default_q, dtype=np.float32) + .1
        ready.set()
        deadline = time.monotonic()
        while not stop.is_set():
            previous = q.copy()
            current_target = target[0]
            if current_target is not None:
                q += .2 * (current_target - q)
            dq = (q - previous) * STATE_HZ
            for index in range(29):
                state.motor_state[index].q = float(q[index])
                state.motor_state[index].dq = float(dq[index])
            # Feed buttons through real DDS LowState and its decoder, just as
            # the physical remote does. No parent-side state substitution.
            keys = 0
            if start_time.value:
                elapsed = time.monotonic() - start_time.value
                if (phase_seconds + .05 <= elapsed < phase_seconds + .15
                        or 2. * phase_seconds + .05 <= elapsed < 2. * phase_seconds + .15):
                    keys = controller.L2 | controller.UP
            state.wireless_remote[2] = keys & 0xff
            state.wireless_remote[3] = (keys >> 8) & 0xff
            state.tick += 1
            state.crc = crc.Crc(state)
            if not publisher.Write(state):
                raise RuntimeError("Local synthetic LowState write failed")
            deadline += 1. / STATE_HZ
            now = time.monotonic()
            if deadline <= now:
                deadline += (int((now - deadline) * STATE_HZ) + 1) / STATE_HZ
            stop.wait(max(0., deadline - now))
    except BaseException as error:
        failed.value = 1
        errors.put(f"{type(error).__name__}: {error}")
        ready.set()
    finally:
        if subscriber is not None:
            subscriber.Close()
        if publisher is not None:
            publisher.Close()


def _stop_process(process, stop):
    stop.set()
    if process.pid is None:
        return {"started": False, "forced": False, "alive": False, "exitcode": None}
    process.join(3.)
    forced = process.is_alive()
    if forced:
        process.terminate()
        process.join(1.)
    return {"started": True, "forced": forced, "alive": process.is_alive(),
            "exitcode": process.exitcode}


def _error_detail(errors, fallback):
    try:
        return errors.get(timeout=.5)
    except Empty:
        return fallback


def main():
    from control_runtime import CommandGuard, SharedCommands, control_worker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=9.,
                        help="measurement duration, at least 6 seconds (default: 9)")
    parser.add_argument("--output", type=Path, help="optional JSON result file")
    parser.add_argument("--log-dir", type=Path,
                        help="optional new directory for complete loopback flight logs")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration < 6.:
        parser.error("--duration must be finite and at least 6 seconds")

    contract = controller.load_contract(controller.HERE / "policy_contract.json")
    phase_seconds = args.duration / 3.
    default_q = np.asarray(contract["default_joint_pos"], dtype=np.float32)
    context = mp.get_context("spawn")
    commands = SharedCommands(context)
    guard = CommandGuard(commands, damping_kd=3.)
    worker = None
    sim_stop, sim_ready = context.Event(), context.Event()
    sim_start = context.Value("d", 0., lock=False)
    sim_failed = context.Value("i", 0, lock=False)
    sim_errors = context.Queue()
    received = context.Value("Q", 0, lock=False)
    crc_errors = context.Value("Q", 0, lock=False)
    topic = "g1_local_benchmark_" + uuid.uuid4().hex
    state_topic, command_topic = topic + "_state", topic + "_command"
    simulation = context.Process(target=simulator,
        args=(sim_stop, sim_ready, sim_failed, sim_errors, received, crc_errors,
              state_topic, command_topic, default_q, sim_start, phase_seconds),
        name="benchmark-local-robot", daemon=True)
    robot = recorder = None
    log_clients = {}
    simulation_started = False
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(f"LOCAL ONLY: interface={INTERFACE}, domain={DOMAIN}, topic={topic}", flush=True)
    print("真实 SDK 收发 + 4线程 ONNX；合成状态，不连接机器人，不调用 MotionSwitcher。", flush=True)
    report = {"platform": platform.platform(), "machine": platform.machine(),
              "python": sys.version.split()[0], "interface": INTERFACE,
              "domain": DOMAIN, "state_topic": state_topic,
              "command_topic": command_topic,
              "send_period_seconds": controller.SEND_DT,
              "target_send_hz": 1. / controller.SEND_DT,
              "target_state_hz": STATE_HZ, "target_policy_hz": 50,
              "control_process": "50 Hz state machine, initialization targets, observations and ONNX",
              "sender_path": "lightweight status/command read, watchdog and versioned DDS write",
              "physical_robot_connected": False,
              "measurement": "successful SDK writes and commands delivered to a local DDS reader",
              "limits": "Synthetic localhost load; not an ARM or physical-robot timing guarantee.",
              "logging_enabled": args.log_dir is not None,
              "windows": []}
    try:
        if args.log_dir is not None:
            from flight_recorder import Recorder
            from raw_sdk_log import PACKET_SCHEMAS
            from runtime_log import RUNTIME_LOG_SCHEMA
            recorder = Recorder(context, args.log_dir.expanduser().resolve(), {
                "benchmark": True, "simulated": True, "physical_robot_connected": False,
                "interface": INTERFACE, "domain": DOMAIN,
                "state_topic": state_topic, "command_topic": command_topic,
                "python": sys.version, "architecture": platform.machine(),
                "wall_time_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
                "contract": contract,
                "model_sha256": hashlib.sha256(controller.MODEL.read_bytes()).hexdigest(),
                "send_hz": 1. / controller.SEND_DT, "policy_hz": 50.,
                "runtime_log_schema": RUNTIME_LOG_SCHEMA, "sdk_packet_schemas": PACKET_SCHEMAS,
                "scope": "Real localhost DDS writes with synthetic state and actual ONNX; no hardware control",
            })
            log_clients = recorder.start()
            print("Flight logs: %s" % args.log_dir, flush=True)
        simulation.start()
        simulation_started = True
        robot = controller.RobotDDS(INTERFACE, domain=DOMAIN,
            state_topic=state_topic, command_topic=command_topic,
            log_client=log_clients.get("state"))
        worker = context.Process(target=control_worker,
            args=(commands, robot.receiver, contract, phase_seconds - .5, 3.,
                  (1., 1., 1.25), str(controller.MODEL), None, log_clients.get("policy")),
            name="benchmark-control-50hz", daemon=True)
        worker.start()
        deadline = time.monotonic() + 30.
        status = None
        while not stopping:
            if sim_failed.value or not simulation.is_alive():
                raise RuntimeError(_error_detail(sim_errors, "Simulator failed"))
            if commands.failed.value or not worker.is_alive():
                raise RuntimeError(_error_detail(commands.errors, "Control worker failed"))
            if not robot.receiver_ok:
                raise RuntimeError(_error_detail(robot.receiver.errors, "State receiver failed"))
            status = robot.receiver.read_status(status)
            if status is not None and commands.ready.is_set() and sim_ready.is_set():
                break
            if time.monotonic() > deadline:
                raise RuntimeError("Local benchmark startup timed out")
            time.sleep(.01)
        if stopping:
            return

        command = None
        count = 0
        start = window_start = time.monotonic()
        sim_start.value = start
        commands.enabled.set()
        scheduler = controller.Deadline()
        previous = (0, received.value, robot.receiver.received_count.value,
                    commands.loops.value, 0)
        receive_start = previous[1]
        rx_start = previous[2]
        work_samples, prepare_samples, write_samples = [], [], []
        seen_modes = set()
        last_mode_reason = None
        while not stopping:
            now = time.monotonic()
            elapsed = now - start
            if elapsed >= args.duration:
                break
            if sim_failed.value or not simulation.is_alive():
                raise RuntimeError(_error_detail(sim_errors, "Simulator failed"))
            iteration_start = now
            status = robot.receiver.read_status(status)
            command = commands.read(command)
            now = time.monotonic()
            frame = guard.select(now, status, command,
                worker_ok=not commands.failed.value and worker.is_alive() and robot.receiver_ok)
            controller.publish_frame(robot, status, frame, log_clients.get("send"), scheduler,
                                     time.monotonic() - iteration_start)
            count += 1
            seen_modes.add(controller.Mode(guard.mode).name)
            mode_reason = (guard.mode, guard.reason)
            if log_clients and mode_reason != last_mode_reason:
                log_clients["send"].emit("event", controller.json_payload({
                    "message": "mode=%s: %s" % (controller.Mode(guard.mode).name, guard.reason)}))
                last_mode_reason = mode_reason
            work_samples.append(time.monotonic() - iteration_start)
            prepare_samples.append(robot.transport.last_prepare_seconds)
            write_samples.append(robot.transport.last_write_seconds)
            report_now = time.monotonic()
            window_duration = report_now - window_start
            if window_duration >= 1.:
                current = (count, received.value, robot.receiver.received_count.value,
                           commands.loops.value, command.model_count if command is not None else 0)
                rates = [(a - b) / window_duration for a, b in zip(current, previous)]
                row = {"elapsed": report_now - start, "mode": controller.Mode(guard.mode).name,
                       "reason": guard.reason, "send_hz": rates[0], "received_hz": rates[1],
                       "state_rx_hz": rates[2], "control_hz": rates[3], "model_hz": rates[4],
                       "work_ms_p50_p99": (1000 * np.percentile(work_samples, [50, 99])).tolist(),
                       "prepare_ms_mean": 1000 * float(np.mean(prepare_samples)),
                       "write_ms_mean": 1000 * float(np.mean(write_samples)),
                       "write_ms_max": 1000 * max(write_samples),
                       "state_age_ms": 1000 * (report_now - status.received),
                       "missed_send_slots": scheduler.missed,
                       "crc_errors": crc_errors.value,
                       "log_dropped": sum(client.dropped for client in log_clients.values()),
                       "log_failed": recorder.failed if recorder is not None else False}
                report["windows"].append(row)
                if log_clients:
                    log_clients["send"].emit("rates", controller.json_payload(row))
                print(f"mode={row['mode']} | 发送={rates[0]:.1f} Hz | 接收命令={rates[1]:.1f} Hz | "
                      f"RX={rates[2]:.1f} Hz | 控制={rates[3]:.1f} Hz | 模型={rates[4]:.1f} Hz | "
                      f"prepare={row['prepare_ms_mean']:.3f} ms | "
                      f"write={row['write_ms_mean']:.3f}/{row['write_ms_max']:.3f} ms(avg/max) | "
                      f"missed={scheduler.missed} | log_drop={row['log_dropped']} | "
                      f"log_failed={row['log_failed']}", flush=True)
                previous, window_start = current, report_now
                work_samples.clear()
                prepare_samples.clear()
                write_samples.clear()
            scheduler.wait()
        duration = time.monotonic() - start
        report.update(duration_seconds=duration, send_count=count,
                      received_count=received.value - receive_start,
                      state_rx_count=robot.receiver.received_count.value - rx_start,
                      send_hz=count / duration, missed_send_slots=scheduler.missed,
                      crc_errors=crc_errors.value, bad_states=robot.bad_states,
                      modes_seen=sorted(seen_modes), stopped_by_signal=stopping)
        if crc_errors.value or robot.bad_states:
            raise RuntimeError("Local DDS validation reported invalid command/state samples")
        if commands.failed.value:
            raise RuntimeError(_error_detail(commands.errors, "Control worker failed"))
        if not stopping and report["received_count"] == 0:
            raise RuntimeError("Local command reader did not receive any LowCmd samples")
        if not stopping and seen_modes != {"DAMPING", "DEFAULT", "POLICY"}:
            raise RuntimeError("Benchmark did not reach all three modes; inspect state/model timing")
        report["status"] = "PASS"
        report["status_scope"] = ("Transport/CRC/mode checks and, when enabled, complete log flush; "
                                  "inspect measured Hz for performance.")
        print(f"Completed: send={report['send_hz']:.1f} Hz, modes={report['modes_seen']}, "
              f"CRC errors={crc_errors.value}", flush=True)
    except BaseException as error:
        report["status"] = "FAIL"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        commands.stop.set()
        sim_stop.set()
        log_failure = None
        cleanup_errors = []
        cleanup = {}
        try:
            if worker is not None:
                try:
                    cleanup["control"] = _stop_process(worker, commands.stop)
                except Exception as error:
                    cleanup_errors.append("Control cleanup: %s" % error)
            if robot is not None:
                try:
                    robot.close()
                except Exception as error:
                    cleanup_errors.append("Receiver/publisher cleanup: %s" % error)
                receiver = robot.receiver_process
                cleanup["receiver"] = {"started": receiver.pid is not None,
                    "forced": receiver.exitcode is not None and receiver.exitcode < 0,
                    "alive": receiver.is_alive(), "exitcode": receiver.exitcode}
            if simulation_started:
                try:
                    cleanup["simulator"] = _stop_process(simulation, sim_stop)
                except Exception as error:
                    cleanup_errors.append("Simulator cleanup: %s" % error)
            for name, result in cleanup.items():
                if result["forced"] or result["alive"] or result["exitcode"] not in (None, 0):
                    cleanup_errors.append("%s did not finish cleanly: %s" % (name, result))
            report["process_cleanup"] = cleanup
            if cleanup_errors:
                report["cleanup_errors"] = cleanup_errors
                report["status"] = "FAIL"
        finally:
            # All producers must finish before requesting a complete log flush.
            if recorder is not None:
                try:
                    summary = recorder.close(timeout=10.)
                except Exception as error:
                    summary = {"completed": False, "healthy": False,
                               "errors": ["%s: %s" % (type(error).__name__, error)]}
                report["log_summary"] = summary
                report["log_directory"] = str(args.log_dir.expanduser().resolve())
                if not summary.get("healthy", False):
                    log_failure = "Flight log is incomplete: %s" % summary.get("errors", [])
                    report["status"] = "FAIL"
                    report["log_error"] = log_failure
                print("Log completed=%s, healthy=%s" % (
                    summary.get("completed", False), summary.get("healthy", False)), flush=True)
            commands.errors.close()
            sim_errors.close()
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"Result: {args.output}", flush=True)
        if log_failure is not None and "error" not in report:
            raise RuntimeError(log_failure)
        if cleanup_errors and "error" not in report:
            raise RuntimeError("Benchmark cleanup failed: %s" % cleanup_errors)


if __name__ == "__main__":
    main()
