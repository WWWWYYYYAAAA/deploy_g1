#!/usr/bin/env python3
"""Offline, streaming analysis of G1 flight logs; only NumPy and stdlib.

Reported send rates count successful local SDK writes, not robot receipt. The
analysis summarizes evidence and never labels an oscillation's physical cause.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from policy_log import decode_record
from raw_sdk_log import decode_lowcmd_packet, decode_lowstate_packet
from runtime_log import decode_send_record, decode_state_record


class ScalarStats:
    def __init__(self):
        self.count = self.nonfinite = 0
        self.total = 0.
        self.minimum = self.maximum = None

    def add(self, value):
        if value is None:
            return
        value = float(value)
        if not math.isfinite(value):
            self.nonfinite += 1
            return
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def result(self):
        return {"count": self.count, "nonfinite": self.nonfinite,
                "min": self.minimum, "max": self.maximum,
                "mean": self.total / self.count if self.count else None}


class Rate:
    def __init__(self):
        self.count = 0
        self.first = self.last = None
        self.intervals = ScalarStats()
        self.nonpositive_intervals = 0

    def add(self, stamp):
        if not math.isfinite(float(stamp)):
            raise ValueError("Nonfinite record time")
        if self.last is not None:
            delta = stamp - self.last
            self.intervals.add(delta)
            self.nonpositive_intervals += int(delta <= 0)
        else:
            self.first = stamp
        self.count += 1
        self.last = stamp

    def result(self):
        duration = self.last - self.first if self.count > 1 else 0.
        return {"count": self.count, "first_monotonic_s": self.first,
                "last_monotonic_s": self.last, "span_seconds": duration,
                "hz": (self.count - 1) / duration if duration > 0 else None,
                "interval_seconds": self.intervals.result(),
                "nonpositive_intervals": self.nonpositive_intervals}


class ArrayStats:
    def __init__(self):
        self.samples = self.nonfinite = self.elements = 0
        self.minimum = self.maximum = self.max_abs = None
        self.shape = None
        self.per_element_max_abs = None

    def add(self, value, per_element=False):
        value = np.asarray(value, dtype=np.float64)
        finite = np.isfinite(value)
        self.samples += 1
        self.elements += value.size
        self.nonfinite += int((~finite).sum())
        if self.shape is None:
            self.shape = list(value.shape)
        elif self.shape != list(value.shape):
            raise ValueError("Array shape changed between records")
        if finite.any():
            numbers = value[finite]
            low, high, peak = float(numbers.min()), float(numbers.max()), float(np.abs(numbers).max())
            self.minimum = low if self.minimum is None else min(self.minimum, low)
            self.maximum = high if self.maximum is None else max(self.maximum, high)
            self.max_abs = peak if self.max_abs is None else max(self.max_abs, peak)
        if per_element:
            current = np.where(finite, np.abs(value), -np.inf)
            self.per_element_max_abs = (current if self.per_element_max_abs is None
                                       else np.maximum(self.per_element_max_abs, current))

    def result(self):
        result = {"samples": self.samples, "elements": self.elements,
                  "nonfinite_elements": self.nonfinite, "shape": self.shape,
                  "min": self.minimum, "max": self.maximum, "max_abs": self.max_abs}
        if self.per_element_max_abs is not None:
            values = self.per_element_max_abs
            result["per_element_max_abs"] = _json_array(values)
        return result


def _json_array(values):
    values = np.asarray(values)
    if values.ndim == 0:
        return float(values) if np.isfinite(values) else None
    return [_json_array(row) for row in values]


def gravity_and_tilt(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-6:
        raise ValueError("Invalid quaternion for gravity analysis")
    w, x, y, z = q / np.linalg.norm(q)
    gravity = np.array((2 * (w * y - x * z), -2 * (w * x + y * z),
                        2 * (x * x + y * y) - 1))
    tilt = math.degrees(math.acos(float(np.clip(-gravity[2], -1., 1.))))
    return gravity, tilt


def _finite_peak(value):
    value = np.asarray(value)
    finite = np.isfinite(value)
    return float(np.max(np.abs(value[finite]))) if finite.any() else None


def _scalar(value):
    return value if value is not None and math.isfinite(float(value)) else None


class Analysis:
    """Bounded aggregations; tensor records and timeline rows are not retained."""
    def __init__(self, metadata, timeline=None):
        self.metadata, self.timeline = metadata, timeline
        self.counts, self.source_counts = Counter(), Counter()
        self.last_sequence, self.gaps, self.order_errors = {}, Counter(), Counter()
        self.metrics, self.arrays = {}, {}
        self.rates = {name: Rate() for name in ("received_state_records", "accepted_state_records",
                                              "successful_sdk_writes", "control_outputs",
                                              "completed_model_calls")}
        self.sessions = {}
        self.session_limit_reached = False
        self.events = []
        self.events_omitted = 0
        self.issue_count = 0
        self.issues = []
        self.state_outcomes, self.mode_counts = Counter(), Counter()
        self.failed_writes = self.simulated_sends = self.discarded_policy_results = 0
        self.preparation_failures = 0
        self.first_command_time = None
        self.peak_dq = {"value_rad_per_s": None, "monotonic_s": None}
        self.peak_tilt = {"value_degrees": None, "monotonic_s": None}
        self.last_command = self.last_control_mode = None
        self.command_changes = 0
        self.maximum_missed_slots = 0
        self.infer_previous_epoch = None
        self.infer_previous_time = None
        self.active_model_intervals = ScalarStats()

    def issue(self, message):
        self.issue_count += 1
        if len(self.issues) < 64:
            self.issues.append(str(message))

    def event(self, value):
        if len(self.events) < 512:
            self.events.append(value)
        else:
            self.events_omitted += 1

    def metric(self, name, value):
        self.metrics.setdefault(name, ScalarStats()).add(value)

    def array(self, name, value, per_element=False):
        self.arrays.setdefault(name, ArrayStats()).add(value, per_element)

    def pose(self, q, dq, quaternion, gyro, stamp, prefix):
        self.array(prefix + ".q", q, True)
        self.array(prefix + ".dq", dq, True)
        self.array(prefix + ".quaternion", quaternion)
        self.array(prefix + ".gyro", gyro, True)
        peak = _finite_peak(dq)
        if peak is not None and (self.peak_dq["value_rad_per_s"] is None or peak > self.peak_dq["value_rad_per_s"]):
            self.peak_dq = {"value_rad_per_s": peak, "monotonic_s": stamp, "source": prefix}
        try:
            gravity, tilt = gravity_and_tilt(quaternion)
        except ValueError:
            self.metric(prefix + ".invalid_quaternion", 1)
            return None, None
        self.array(prefix + ".gravity", gravity, True)
        self.metric(prefix + ".tilt_degrees", tilt)
        if self.peak_tilt["value_degrees"] is None or tilt > self.peak_tilt["value_degrees"]:
            self.peak_tilt = {"value_degrees": tilt, "monotonic_s": stamp, "source": prefix}
        return gravity, tilt

    def consume(self, record):
        source, sequence = record["source"], int(record["sequence"])
        previous = self.last_sequence.get(source, 0)
        if sequence <= previous:
            self.order_errors[source] += 1
        else:
            self.gaps[source] += max(0, sequence - previous - 1)
        self.last_sequence[source] = max(previous, sequence)
        self.source_counts[source] += 1
        kind, payload = record["kind"], record["payload"]
        self.counts[kind] += 1
        stamp = record["timestamp_ns"] / 1e9
        if kind == "state":
            value = decode_state_record(payload)
            state = decode_lowstate_packet(value["packet"])
            self.rates["received_state_records"].add(value["received"])
            self.state_outcomes[value["outcome_name"]] += 1
            if value["outcome"] != 0:
                return
            self.rates["accepted_state_records"].add(value["received"])
            motors, imu = state["motor_state"], state["imu_state"]
            self.pose([m["q"] for m in motors], [m["dq"] for m in motors],
                      imu["quaternion"], imu["gyroscope"], value["received"], "state")
            for name in ("tau_est", "temperature", "vol", "motorstate"):
                self.array("state." + name, [motor[name] for motor in motors], True)
            self.array("state.accelerometer", imu["accelerometer"], True)
            self.array("state.rpy", imu["rpy"], True)
        elif kind == "send":
            value = decode_send_record(payload)
            if value["simulated"]:
                self.simulated_sends += 1
            elif value["success"]:
                self.rates["successful_sdk_writes"].add(value["write_finished"])
            elif not value.get("write_attempted", True):
                self.preparation_failures += 1
            else:
                self.failed_writes += 1
            for name in ("work_seconds", "prepare_seconds", "write_seconds", "wake_lateness"):
                self.metric("send." + name, value[name])
            self.metric("send.call_duration_seconds", value["write_finished"] - value["write_started"])
            self.metric("send.state_age_seconds", value["write_started"] - value["state_received"])
            if value["command_sequence"]:
                self.metric("send.target_age_seconds", value["write_started"] - value["command_produced"])
            self.maximum_missed_slots = max(self.maximum_missed_slots, value["missed_slots"])
            if value["packet"] is not None and value["success"] and not value["simulated"]:
                cmd = decode_lowcmd_packet(value["packet"])
                for name in ("q", "dq", "tau", "kp", "kd"):
                    self.array("sent." + name, [m[name] for m in cmd["motor_cmd"]], True)
        elif kind in ("policy_step", "control_step", "policy_error"):
            self.consume_control(kind, payload, stamp)
        elif kind in ("policy_reset", "control_error", "worker_stopped", "control_stopped",
                      "cache_snapshot_error"):
            metadata, arrays = decode_record(payload)
            self.event({"monotonic_s": stamp, "kind": kind, "metadata": metadata})
        elif kind in ("event", "rates", "state_rejected", "receiver_error"):
            value = json.loads(payload.decode("utf-8"))
            if kind != "rates":
                self.event({"monotonic_s": stamp, "kind": kind, "metadata": value})
            else:
                for key in ("send_hz", "control_hz", "model_hz", "infer_ms", "receive_hz", "log_dropped"):
                    self.metric("runtime_report." + key, value.get(key))

    def consume_control(self, kind, payload, stamp):
        metadata, arrays = decode_record(payload)
        for name, value in arrays.items():
            # Keep cache/obs summaries scalar: per-element statistics would be
            # large and the complete tensors remain available in source logs.
            self.array("control." + name, value, name in ("q", "dq", "actions", "target_q", "kp", "kd", "command"))
        sampled = metadata.get("received", metadata.get("sampled", stamp))
        produced = metadata.get("produced", stamp)
        if kind != "policy_error":
            self.rates["control_outputs"].add(produced)
        mode = metadata.get("mode")
        self.mode_counts[str(mode)] += 1
        if mode != self.last_control_mode:
            self.event({"monotonic_s": produced, "kind": "control_mode", "mode": mode,
                        "reason": metadata.get("reason"), "epoch": metadata.get("epoch")})
            self.last_control_mode = mode
        self.metric("control.state_age_seconds", produced - sampled)
        infer_start, infer_end = metadata.get("infer_started"), metadata.get("infer_finished")
        model_start = metadata.get("model_started", infer_start)
        model_end = metadata.get("model_finished", infer_end)
        infer_ms = None
        if infer_start is not None and infer_end is not None:
            infer_ms = (infer_end - infer_start) * 1000
            self.metric("policy.infer_ms", infer_ms)
        if model_start is not None and model_end is not None:
            self.metric("policy.model_call_ms", (model_end - model_start) * 1000)
        if kind == "policy_step":
            self.rates["completed_model_calls"].add(model_end if model_end is not None else stamp)
            epoch = str(metadata.get("inference_epoch", metadata.get("epoch")))
            if epoch not in self.sessions and len(self.sessions) < 256:
                self.sessions[epoch] = Rate()
            if epoch in self.sessions:
                self.sessions[epoch].add(model_start if model_start is not None else stamp)
            else:
                self.session_limit_reached = True
            if epoch == self.infer_previous_epoch and model_start is not None and self.infer_previous_time is not None:
                self.active_model_intervals.add(model_start - self.infer_previous_time)
            self.infer_previous_epoch, self.infer_previous_time = epoch, model_start
            self.discarded_policy_results += int(bool(metadata.get("discarded")))
        gravity = tilt = tracking_error = pd_torque = None
        if all(name in arrays for name in ("q", "dq", "quaternion", "gyro")):
            gravity, tilt = self.pose(arrays["q"], arrays["dq"], arrays["quaternion"],
                                      arrays["gyro"], sampled, "control_pose")
        if all(name in arrays for name in ("q", "dq", "target_q", "kp", "kd")):
            tracking_error = arrays["target_q"] - arrays["q"]
            pd_torque = arrays["kp"] * tracking_error - arrays["kd"] * arrays["dq"]
            self.array("control.tracking_error", tracking_error, True)
            self.array("control.nominal_pd_torque", pd_torque, True)
            limits = self.metadata.get("contract", {}).get("effort_limits_training")
            if limits is not None:
                limits = np.asarray(limits)
                if limits.shape == pd_torque.shape and np.all(limits > 0):
                    self.array("control.nominal_pd_over_training_limit", np.abs(pd_torque) / limits, True)
        command = arrays.get("command")
        if command is not None:
            if self.last_command is not None and not np.array_equal(command, self.last_command):
                self.command_changes += 1
            self.last_command = command.copy()
            if (self.first_command_time is None and np.isfinite(command).all()
                    and np.any(np.abs(command[:3]) > 1e-6)):
                self.first_command_time = sampled
        if self.timeline is not None and kind != "policy_error":
            row = {"monotonic_s": produced, "sampled_s": sampled, "kind": kind,
                   "command_sequence": metadata.get("command_sequence"), "mode": mode,
                   "epoch": metadata.get("epoch"), "generation": metadata.get("generation"),
                   "discarded": bool(metadata.get("discarded")), "infer_ms": infer_ms,
                   "state_age_ms": (produced - sampled) * 1000, "tilt_degrees": tilt,
                   "max_abs_dq": _finite_peak(arrays["dq"]) if "dq" in arrays else None,
                   "max_tracking_error": _finite_peak(tracking_error) if tracking_error is not None else None,
                   "max_nominal_pd_torque": _finite_peak(pd_torque) if pd_torque is not None else None}
            for index, name in enumerate(("vx", "vy", "wz", "waist")):
                row[name] = _scalar(command[index]) if command is not None and index < command.size else None
            for name, value in (("q", arrays.get("q")), ("dq", arrays.get("dq")),
                                ("target", arrays.get("target_q")), ("nominal_pd", pd_torque)):
                for index in range(29):
                    row[name + str(index)] = _scalar(value[index]) if value is not None and index < value.size else None
            self.timeline.writerow(row)

    def result(self, summary):
        if not isinstance(summary, dict):
            self.issue("summary.json is missing or invalid; normal flush/completeness cannot be confirmed")
            summary = {}
        if not summary.get("completed"):
            self.issue("Recorder did not report completed normal shutdown")
        if not summary.get("healthy"):
            self.issue("Recorder did not report a complete healthy recording")
        for error in summary.get("errors", []):
            self.issue("Recorder: " + str(error))
        sources = summary.get("sources", {})
        for source in set(sources) | set(self.source_counts):
            expected = sources.get(source, {})
            actual = self.source_counts[source]
            if expected.get("written") != actual:
                self.issue("%s read %d records, writer reported %s" % (source, actual, expected.get("written")))
            if expected.get("dropped", 0) or expected.get("unwritten", 0):
                self.issue("%s has dropped/unwritten records" % source)
            if self.gaps[source] or self.order_errors[source]:
                self.issue("%s has sequence gaps or reordered/duplicate sequences" % source)
        intervals = self.active_model_intervals.result()
        active_hz = 1. / intervals["mean"] if intervals["count"] and intervals["mean"] > 0 else None
        peaks = {"first_nonzero_command_monotonic_s": self.first_command_time,
                 "command_changes": self.command_changes, "maximum_dq": self.peak_dq,
                 "maximum_tilt": self.peak_tilt}
        for item in (self.peak_dq, self.peak_tilt):
            item["seconds_from_first_nonzero_command"] = (
                item["monotonic_s"] - self.first_command_time
                if item["monotonic_s"] is not None and self.first_command_time is not None else None)
        return {
            "analysis_version": 1,
            "integrity": {"complete": self.issue_count == 0, "issue_count": self.issue_count,
                          "issues": self.issues, "issues_omitted": max(0, self.issue_count-len(self.issues)),
                          "source_records_read": dict(self.source_counts), "sequence_gaps": dict(self.gaps),
                          "sequence_order_errors": dict(self.order_errors), "recorder_sources": sources},
            "provenance": {key: self.metadata.get(key) for key in
                           ("git_commit", "git_tracked_files_dirty", "model_sha256", "python", "architecture",
                            "simulated", "backend", "policy_profile", "dds_domain")},
            "counts_by_kind": dict(self.counts), "state_outcomes": dict(self.state_outcomes),
            "control_modes": dict(self.mode_counts), "mode_values": {"0":"DAMPING", "1":"DEFAULT", "2":"POLICY"},
            "rates": {name: value.result() for name, value in self.rates.items()},
            "policy_active_intervals_seconds": intervals, "policy_active_hz": active_hz,
            "policy_sessions": {epoch: rate.result() for epoch, rate in self.sessions.items()},
            "policy_sessions_truncated": self.session_limit_reached,
            "simulated_send_records": self.simulated_sends, "failed_sdk_write_records": self.failed_writes,
            "command_preparation_failures": self.preparation_failures,
            "discarded_policy_results": self.discarded_policy_results,
            "maximum_reported_missed_send_slots": self.maximum_missed_slots,
            "scalar_metrics": {name: value.result() for name, value in self.metrics.items()},
            "array_metrics": {name: value.result() for name, value in self.arrays.items()},
            "command_and_peaks": peaks,
            "events": self.events, "events_omitted": self.events_omitted,
            "limitations": [
                "Successful send Hz counts local SDK Write success, not acknowledgement from the robot.",
                "Rates are computed from logged records and are incomplete if records were dropped or missing.",
                "Overall model-call Hz includes pauses; policy_active_hz uses intervals within the same policy epoch.",
                "State age uses local receive time and is not complete sensor/network latency.",
                "Nominal PD torque is kp*(target-q)-kd*dq at a control snapshot, before motor saturation/delay; it is not measured torque.",
                "Cross-source records are not assumed globally ordered; tracking error uses the state in each control record.",
                "Peaks relative to joystick input do not identify oscillation onset or establish causation.",
                "Tensor samples are streamed. At most 512 events and 256 policy-session summaries are retained.",
            ],
        }


def analyze(logdir, timeline_path=None):
    from flight_recorder import iter_records
    directory = Path(logdir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    metadata = manifest.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Invalid manifest metadata")
    handle = None
    writer = None
    if timeline_path is not None:
        path = Path(timeline_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("w", newline="", encoding="utf-8")
        columns = ["monotonic_s", "sampled_s", "kind", "command_sequence", "mode", "epoch",
                   "generation", "discarded", "infer_ms", "state_age_ms", "vx", "vy", "wz", "waist",
                   "tilt_degrees", "max_abs_dq", "max_tracking_error", "max_nominal_pd_torque"]
        columns += [name + str(index) for name in ("q", "dq", "target", "nominal_pd") for index in range(29)]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
    analysis = Analysis(metadata, writer)
    try:
        try:
            for record in iter_records(directory):
                try:
                    analysis.consume(record)
                except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
                    analysis.issue("Record %s/%s %s: %s" % (
                        record.get("source"), record.get("sequence"), record.get("kind"), error))
        except (OSError, ValueError, EOFError) as error:
            analysis.issue("Log stream ended with error: %s" % error)
        try:
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = None
        return analysis.result(summary)
    finally:
        if handle is not None:
            handle.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logdir", type=Path, help="One deploy_g1/logs/<run> directory")
    parser.add_argument("--output", type=Path, help="JSON path; defaults to <run>/analysis.json")
    parser.add_argument("--timeline", action="store_true", help="Also write <run>/timeline.csv at control-sample rate")
    args = parser.parse_args(argv)
    destination = args.output or args.logdir / "analysis.json"
    try:
        result = analyze(args.logdir, args.logdir / "timeline.csv" if args.timeline else None)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(2, "Analysis failed: %s\n" % error)
    complete = result["integrity"]["complete"]
    rate = result["rates"]["successful_sdk_writes"]["hz"]
    print("日志完整=%s | 本机SDK Write成功记录Hz=%s | 策略运行区间Hz=%s" % (
        complete, "n/a" if rate is None else "%.3f" % rate,
        "n/a" if result["policy_active_hz"] is None else "%.3f" % result["policy_active_hz"]))
    print("分析结果：%s" % destination)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
