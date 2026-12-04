#!/usr/bin/env python3
"""Exercise real SDK DDS and ONNX using localhost synthetic state only.

The interface (lo), isolated domain (194), and random non-robot topics cannot
be overridden. This program never creates a MotionSwitcher client.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
              command_topic, default_q):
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
            # Verify the first command and then sample at 20 Hz, so the sink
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
    process.join(3.)
    if process.is_alive():
        process.terminate()
        process.join(1.)


def _error_detail(errors, fallback):
    try:
        return errors.get(timeout=.5)
    except Empty:
        return fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=9.,
                        help="measurement duration, at least 6 seconds (default: 9)")
    parser.add_argument("--output", type=Path, help="optional JSON result file")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration < 6.:
        parser.error("--duration must be finite and at least 6 seconds")

    contract = controller.load_contract(controller.HERE / "policy_contract.json")
    phase_seconds = args.duration / 3.
    core = controller.ControlCore(contract, init_seconds=phase_seconds - .5)
    context = mp.get_context("spawn")
    shared = controller.SharedBuffers(context)
    worker = context.Process(target=controller.policy_worker,
        args=(shared, str(controller.MODEL), core.default, None),
        name="benchmark-policy-50hz", daemon=True)
    sim_stop, sim_ready = context.Event(), context.Event()
    sim_failed = context.Value("i", 0, lock=False)
    sim_errors = context.Queue()
    received = context.Value("Q", 0, lock=False)
    crc_errors = context.Value("Q", 0, lock=False)
    topic = "g1_local_benchmark_" + uuid.uuid4().hex
    state_topic, command_topic = topic + "_state", topic + "_command"
    simulation = context.Process(target=simulator,
        args=(sim_stop, sim_ready, sim_failed, sim_errors, received, crc_errors,
              state_topic, command_topic, core.default),
        name="benchmark-local-robot", daemon=True)
    robot = None
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(f"LOCAL ONLY: interface={INTERFACE}, domain={DOMAIN}, topic={topic}", flush=True)
    print("真实 SDK 收发 + 4线程 ONNX；合成状态，不连接机器人，不调用 MotionSwitcher。", flush=True)
    worker.start()
    simulation.start()
    report = {"platform": platform.platform(), "machine": platform.machine(),
              "python": sys.version.split()[0], "interface": INTERFACE,
              "domain": DOMAIN, "state_topic": state_topic,
              "command_topic": command_topic, "target_send_hz": 1000,
              "target_state_hz": STATE_HZ, "target_policy_hz": 50,
              "physical_robot_connected": False,
              "measurement": "successful SDK writes and commands delivered to a local DDS reader",
              "limits": "Synthetic localhost load; not an ARM or physical-robot timing guarantee.",
              "windows": []}
    try:
        robot = controller.RobotDDS(INTERFACE, domain=DOMAIN,
            state_topic=state_topic, command_topic=command_topic)
        deadline = time.monotonic() + 30.
        state = None
        while not stopping:
            if sim_failed.value or not simulation.is_alive():
                raise RuntimeError(_error_detail(sim_errors, "Simulator failed"))
            if shared.failed.value or not worker.is_alive():
                raise RuntimeError(_error_detail(shared.errors, "ONNX worker failed"))
            if not robot.receiver_ok:
                raise RuntimeError(_error_detail(robot.receiver.errors, "State receiver failed"))
            state = robot.latest
            if state is not None and shared.ready.is_set() and sim_ready.is_set():
                break
            if time.monotonic() > deadline:
                raise RuntimeError("Local benchmark startup timed out")
            time.sleep(.01)
        if stopping:
            return

        result = None
        count = 0
        start = window_start = time.monotonic()
        scheduler = controller.Deadline()
        previous = (0, received.value, robot.receiver.received_count.value, 0)
        receive_start = previous[1]
        rx_start = previous[2]
        work_samples, prepare_samples, write_samples = [], [], []
        seen_modes = set()
        while not stopping:
            now = time.monotonic()
            elapsed = now - start
            if elapsed >= args.duration:
                break
            if sim_failed.value or not simulation.is_alive():
                raise RuntimeError(_error_detail(sim_errors, "Simulator failed"))
            iteration_start = now
            state = robot.latest
            # These synthetic key presses exist only in this local benchmark.
            keys = 0
            if (phase_seconds + .05 <= elapsed < phase_seconds + .15
                    or 2. * phase_seconds + .05 <= elapsed < 2. * phase_seconds + .15):
                keys = controller.L2 | controller.UP
            state = replace(state, keys=keys)
            result = shared.read_result(result)
            now = time.monotonic()
            q, kp, kd = core.tick(now, state, result,
                worker_ok=not shared.failed.value and worker.is_alive() and robot.receiver_ok)
            shared.publish_state(state, controller.joystick_command(state.axes), core)
            robot.write(state, q, kp, kd)
            count += 1
            seen_modes.add(core.mode.name)
            work_samples.append(time.monotonic() - iteration_start)
            prepare_samples.append(robot.transport.last_prepare_seconds)
            write_samples.append(robot.transport.last_write_seconds)
            report_now = time.monotonic()
            window_duration = report_now - window_start
            if window_duration >= 1.:
                current = (count, received.value, robot.receiver.received_count.value,
                           result.count if result is not None else 0)
                rates = [(a - b) / window_duration for a, b in zip(current, previous)]
                row = {"elapsed": report_now - start, "mode": core.mode.name,
                       "reason": core.reason, "send_hz": rates[0], "received_hz": rates[1],
                       "state_rx_hz": rates[2], "model_hz": rates[3],
                       "work_ms_p50_p99": (1000 * np.percentile(work_samples, [50, 99])).tolist(),
                       "prepare_ms_mean": 1000 * float(np.mean(prepare_samples)),
                       "write_ms_mean": 1000 * float(np.mean(write_samples)),
                       "write_ms_max": 1000 * max(write_samples),
                       "state_age_ms": 1000 * (report_now - state.received),
                       "missed_send_slots": scheduler.missed,
                       "crc_errors": crc_errors.value}
                report["windows"].append(row)
                print(f"mode={row['mode']} | 发送={rates[0]:.1f} Hz | 接收命令={rates[1]:.1f} Hz | "
                      f"RX={rates[2]:.1f} Hz | 模型={rates[3]:.1f} Hz | "
                      f"prepare={row['prepare_ms_mean']:.3f} ms | "
                      f"write={row['write_ms_mean']:.3f}/{row['write_ms_max']:.3f} ms(avg/max) | "
                      f"missed={scheduler.missed}", flush=True)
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
        if shared.failed.value:
            raise RuntimeError(_error_detail(shared.errors, "ONNX worker failed"))
        if not stopping and report["received_count"] == 0:
            raise RuntimeError("Local command reader did not receive any LowCmd samples")
        if not stopping and seen_modes != {"DAMPING", "DEFAULT", "POLICY"}:
            raise RuntimeError("Benchmark did not reach all three modes; inspect state/model timing")
        report["status"] = "PASS"
        report["status_scope"] = "Transport/CRC/mode checks only; inspect measured Hz for performance."
        print(f"Completed: send={report['send_hz']:.1f} Hz, modes={report['modes_seen']}, "
              f"CRC errors={crc_errors.value}", flush=True)
    except BaseException as error:
        report["status"] = "FAIL"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        shared.stop.set()
        sim_stop.set()
        if robot is not None:
            robot.close()
        _stop_process(worker, shared.stop)
        _stop_process(simulation, sim_stop)
        shared.errors.close()
        sim_errors.close()
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Result: {args.output}", flush=True)


if __name__ == "__main__":
    main()
