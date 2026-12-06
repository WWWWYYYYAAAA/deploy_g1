#!/usr/bin/env python3
"""Measure local G1 LowCmd DDS delivery while four-thread ONNX runs at 50 Hz.

This benchmark is restricted to loopback (lo), domain 192, and a random
non-robot topic. It never connects to a robot or calls MotionSwitcher.
The sender uses RobotDDS.write and Deadline from the deployment controller.
Every measured packet changes reserve[0] and rebuilds CRC/CDR, deliberately
adding load compared with production retransmission of a cached command.
Results are host measurements, not a hard real-time or hardware guarantee.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import uuid

import numpy as np

from g1_cane_controller import Deadline, MODEL, RobotDDS, SEND_DT, load_contract


def percentiles_ms(samples):
    if not samples:
        return None
    return dict(zip(("p50", "p95", "p99", "max"),
                    np.percentile(np.asarray(samples) * 1000, (50, 95, 99, 100)).tolist()))


def infer_worker(model, seconds, ready, start_event, start_time, results):
    try:
        from cane_policy import CanePolicy, ObservationHistory
        policy = CanePolicy(model)
        policy.warmup()
        history = ObservationHistory()
        frame = np.zeros(97, dtype=np.float32)
        frame[5] = -1.0
        timings, started = [], []
        skipped = 0
        ready.set()
        if not start_event.wait(30):
            raise RuntimeError("Sender did not start within 30 seconds")
        deadline, end = start_time.value, start_time.value + seconds
        while time.monotonic() < end:
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            before = time.monotonic()
            if before >= end:
                break
            started.append(before)
            action = policy.infer(history.append(frame))
            frame[-29:] = action
            timings.append(time.monotonic() - before)
            deadline += .02
            now = time.monotonic()
            if now > deadline:
                missed = int((now - deadline) / .02) + 1
                skipped += missed
                deadline += missed * .02
        results.put({
            "steps": len(timings), "effective_hz": len(timings) / seconds,
            "inference_ms": percentiles_ms(timings),
            "interval_ms": percentiles_ms(np.diff(started).tolist()),
            "inference_over_20ms": sum(t > .02 for t in timings),
            "skipped_20ms_slots": skipped,
            "intra_op_threads": policy.session.get_session_options().intra_op_num_threads,
            "inter_op_threads": policy.session.get_session_options().inter_op_num_threads,
            "pid": mp.current_process().pid,
        })
    except BaseException as error:
        results.put({"error": f"{type(error).__name__}: {error}"})
        ready.set()


def run_benchmark(args):
    from command_transport import CommandWriter
    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber,
    )
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    contract = load_contract(Path(__file__).with_name("policy_contract.json"))
    target = np.asarray(contract["default_joint_pos"])
    kp, kd = np.asarray(contract["stiffness"]), np.asarray(contract["damping"])
    context = mp.get_context("spawn")
    ready, start_event = context.Event(), context.Event()
    start_time, results = context.Value("d", 0.), context.Queue()
    process = None
    if not args.without_policy:
        process = context.Process(target=infer_worker,
                                  args=(str(args.model), args.seconds, ready,
                                        start_event, start_time, results))
        process.start()
        if not ready.wait(30):
            process.terminate()
            process.join(5)
            raise RuntimeError("ONNX worker startup timeout")
        if not process.is_alive():
            process.join()
            raise RuntimeError(f"ONNX worker failed: {results.get(timeout=2)}")

    topic = "g1_deploy_benchmark_" + uuid.uuid4().hex
    received, received_at, crc_errors = [], [], []
    lock = threading.Lock()
    crc = CRC()

    def receive(command):
        timestamp = time.monotonic()
        bad = command.crc != crc.Crc(command)
        with lock:
            received.append(command.reserve[0])
            received_at.append(timestamp)
            if bad:
                crc_errors.append(command.reserve[0])

    publisher = subscriber = None
    try:
        ChannelFactoryInitialize(192, "lo")
        subscriber = ChannelSubscriber(topic, LowCmd_)
        subscriber.Init(receive, 1)
        publisher = ChannelPublisher(topic, LowCmd_)
        publisher.Init()
        # Use the current production transport, including its CRC/CDR cache.
        sender = SimpleNamespace(transport=CommandWriter(publisher))
        state = SimpleNamespace(mode_machine=5)
        # Discovery/serialization warmup, outside measured scheduling.
        for _ in range(20):
            RobotDDS.write(sender, state, target, kp, kd)
            time.sleep(SEND_DT)
        time.sleep(.1)
        with lock:
            received.clear()
            received_at.clear()
            crc_errors.clear()

        durations, send_times, wake_lateness = [], [], []
        start = time.monotonic() + .1
        start_time.value = start
        start_event.set()
        time.sleep(max(0., start - time.monotonic()))
        deadline = Deadline()
        deadline.next = start
        while time.monotonic() < start + args.seconds:
            now = time.monotonic()
            send_times.append(now)
            wake_lateness.append(max(0., now - deadline.next))
            before = time.monotonic()
            # Sequence tracking intentionally forces a fresh command CRC and
            # serialization every packet; this is extra load versus the normal
            # production path, which reuses unchanged commands between steps.
            sender.transport.command.reserve[0] = len(send_times)
            sender.transport.invalidate()
            RobotDDS.write(sender, state, target, kp, kd)
            durations.append(time.monotonic() - before)
            deadline.wait()
        elapsed = time.monotonic() - start
        time.sleep(.2)  # Drain the callback queue before computing loss.
        with lock:
            unique = set(received) - {0}
            received_count = len(received)
            received_timestamps = list(received_at)
            bad_crc = len(crc_errors)
        inference = None
        if process is not None:
            process.join(10)
            if process.is_alive():
                raise RuntimeError("ONNX worker did not exit")
            inference = results.get(timeout=2)
            if "error" in inference:
                raise RuntimeError(inference["error"])
        return {
            "scope": {"interface": "lo", "domain": 192, "topic": topic,
                      "requested_seconds": args.seconds, "sender_pid": mp.current_process().pid,
                      "benchmark_kind": "per-packet CRC/CDR rebuild stress",
                      "production_cache_reuse": False},
            "sender": {
                "count": len(send_times), "elapsed_seconds": elapsed,
                "send_period_seconds": SEND_DT, "target_send_hz": 1. / SEND_DT,
                "effective_hz": len(send_times) / elapsed,
                "fill_crc_write_ms": percentiles_ms(durations),
                "interval_ms": percentiles_ms(np.diff(send_times).tolist()),
                "wake_lateness_ms": percentiles_ms(wake_lateness),
                "write_over_period": sum(t > SEND_DT for t in durations),
                "wake_over_period": sum(t > SEND_DT for t in wake_lateness),
                "skipped_send_slots": deadline.missed,
            },
            "receiver": {
                "count": received_count, "unique_count": len(unique),
                "effective_hz": len(unique) / elapsed,
                "missing_sequences": len(set(range(1, len(send_times) + 1)) - unique),
                "duplicate_sequences": received_count - len(unique),
                "crc_errors": bad_crc,
                "interval_ms": percentiles_ms(np.diff(received_timestamps).tolist()),
            },
            "independent_50hz_policy_process": inference,
            "limitation": "Localhost LowCmd roundtrip with a changing reserve[0] sequence: CRC and CDR are rebuilt for every packet, unlike production cached retransmission. Excludes real LowState parsing, physical network, and robot actuation. Standard Linux/Python timing is not a hard real-time guarantee.",
        }
    finally:
        if publisher is not None:
            publisher.Close()
        if subscriber is not None:
            subscriber.Close()
        if process is not None and process.is_alive():
            process.terminate()
            process.join(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--without-policy", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 60:
        parser.error("--seconds must be between 1 and 60")
    report = json.dumps(run_benchmark(args), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
