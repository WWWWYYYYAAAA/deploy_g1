"""Flight data must preserve inference evidence without changing control."""
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

import cane_policy
import control_runtime
import policy_log
from g1_cane_controller import DOWN, L2, Mode, RobotState, UP
from policy_log import MAX_PAYLOAD_BYTES, decode_record, encode_record
from test_control_runtime import commands, contract, run_worker


class Recorder:
    def __init__(self, *, fail=False, drop=False):
        self.records, self.errors = [], []
        self.fail, self.drop = fail, drop

    def emit(self, kind, payload, timestamp_ns=None):
        if self.fail:
            raise RuntimeError("simulated broken logger")
        if self.drop:
            return False
        self.records.append((kind, timestamp_ns, bytes(payload)))
        return True

    def record_error(self, message):
        self.errors.append(message)

    def decoded(self, kind):
        return [(stamp, *decode_record(payload))
                for entry_kind, stamp, payload in self.records if entry_kind == kind]


def test_codec_preserves_shapes_float32_nonfinite_and_precise_metadata():
    metadata = {"received": 1234567.123456789, "command_sequence": 2**50 + 13,
                "reason": "紧急阻尼", "discarded": True}
    source = {"obs": np.arange(1164, dtype=np.float64).reshape(1, 1164),
              "special": np.array([np.nan, np.inf, -np.inf], dtype=">f4")}
    encoded = encode_record(metadata, source)
    actual_metadata, arrays = decode_record(encoded)
    assert actual_metadata == metadata
    for name, array in source.items():
        assert arrays[name].dtype == np.dtype("<f4")
        np.testing.assert_array_equal(arrays[name], array.astype("<f4"))
    arrays["obs"].fill(-1)
    np.testing.assert_array_equal(decode_record(encoded)[1]["obs"], source["obs"])


@pytest.mark.parametrize("fault", ("short", "header", "truncated", "trailing", "extent"))
def test_codec_rejects_partial_or_corrupt_payload(fault):
    payload = encode_record({}, {"q": np.arange(29, dtype=np.float32)})
    if fault == "short":
        payload = b"abc"
    elif fault == "header":
        payload = struct.pack("<I", len(payload) + 1) + payload[4:]
    elif fault == "truncated":
        payload = payload[:-4]
    elif fault == "trailing":
        payload += b"abcd"
    elif fault == "extent":
        length = struct.unpack_from("<I", payload)[0]
        header = json.loads(payload[4:4 + length])
        header["arrays"][0]["shape"] = [2**32]
        changed = json.dumps(header).encode()
        payload = struct.pack("<I", len(changed)) + changed + payload[4 + length:]
    with pytest.raises(ValueError):
        decode_record(payload)


def test_codec_enforces_ring_record_size():
    with pytest.raises(ValueError, match="exceeds"):
        encode_record({}, {"oversized": np.zeros(MAX_PAYLOAD_BYTES // 4, np.float32)})


def test_worker_logs_complete_inputs_cache_transitions_and_targets(commands, contract, monkeypatch, tmp_path):
    recorder = Recorder()
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP, 0, L2 | DOWN, 0, L2 | UP, 0, 0, L2 | UP)
    snapshots, policy = run_worker(monkeypatch, commands, contract, [(key, q) for key in keys],
                                   cache_dir=tmp_path, log_client=recorder)
    policy_records = recorder.decoded("policy_step")
    assert len(policy_records) == 3  # Warmup is not a real policy step.
    expected_frames = (4, 5, 11)
    for index, ((stamp, metadata, arrays), frame_index) in enumerate(zip(policy_records, expected_frames)):
        snapshot = snapshots[frame_index]
        assert metadata["command_sequence"] == snapshot.sequence
        assert metadata["model_count"] == index + 1
        assert metadata["received"] == snapshot.sampled == metadata["sampled"]
        assert metadata["epoch"] == snapshot.epoch
        assert metadata["generation"] == snapshot.generation
        assert metadata["mode"] == int(Mode.POLICY) and metadata["discarded"] is False
        assert metadata["infer_started"] <= metadata["infer_finished"] <= metadata["produced"]
        assert metadata["infer_started"] <= metadata["model_started"] <= metadata["model_finished"]
        assert metadata["model_finished"] == metadata["infer_finished"]
        assert stamp == int(metadata["produced"] * 1e9)
        assert arrays["obs"].shape == (1, 1164) and arrays["frame"].shape == (97,)
        np.testing.assert_array_equal(arrays["obs"], policy.observations[index + 1])
        np.testing.assert_array_equal(arrays["frame"], arrays["obs"].reshape(12, 97)[-1])
        np.testing.assert_array_equal(arrays["previous_action"], arrays["frame"][68:97])
        np.testing.assert_array_equal(arrays["actions"], policy.actions[index + 1])
        np.testing.assert_array_equal(arrays["q"], q)
        np.testing.assert_array_equal(arrays["dq"], np.zeros(29))
        np.testing.assert_array_equal(arrays["quaternion"], [1., 0., 0., 0.])
        np.testing.assert_array_equal(arrays["gyro"], np.zeros(3))
        np.testing.assert_allclose(arrays["axes"], [.4, .5, -.2])
        assert arrays["command"][3] == 0.
        for name, value in (("target_q", snapshot.q), ("kp", snapshot.kp), ("kd", snapshot.kd)):
            np.testing.assert_array_equal(arrays[name], value)
        before, after = (1., 2.) if index == 1 else (0., 1.)
        for name in ("cache", "h", "height"):
            assert np.all(arrays[name + "_before"] == before)
            assert np.all(arrays[name + "_after"] == after)
    controls = recorder.decoded("control_step")
    assert len(controls) == len(keys) - 3
    for _, metadata, arrays in controls:
        assert metadata["mode"] in (int(Mode.DAMPING), int(Mode.DEFAULT))
        snapshot = snapshots[metadata["command_sequence"] - 1]
        np.testing.assert_array_equal(arrays["target_q"], snapshot.q)
    resets = recorder.decoded("policy_reset")
    assert resets[0][1]["reason"] == "startup_after_warmup"
    assert any(metadata["was_active"] for _, metadata, _ in resets)
    assert len(policy.saved) == 2  # Existing cache extraction is unchanged.
    assert all(len(payload) <= MAX_PAYLOAD_BYTES for _, _, payload in recorder.records)
    assert recorder.errors == []


def test_late_policy_result_logs_discard_and_pre_reset_memory(commands, contract, monkeypatch):
    recorder = Recorder()
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP, L2 | UP, 0, L2 | UP, 0, 0, L2 | UP)

    def emergency(policy, clock):
        if len(policy.observations) == 2:
            commands.emergency_generation.value += 1

    snapshots, _ = run_worker(monkeypatch, commands, contract, [(key, q) for key in keys],
                              during_infer=emergency, log_client=recorder)
    first, restarted = recorder.decoded("policy_step")
    _, metadata, arrays = first
    assert metadata["discarded"] is True and metadata["mode"] == int(Mode.DAMPING)
    assert metadata["inference_generation"] == 0 and metadata["generation"] == 1
    assert metadata["command_sequence"] == snapshots[4].sequence
    np.testing.assert_array_equal(arrays["target_q"], np.zeros(29))
    np.testing.assert_array_equal(arrays["kp"], np.zeros(29))
    assert np.all(arrays["cache_after"] == 1.)  # Captured before emergency reset.
    assert np.all(restarted[2]["cache_before"] == 0.)
    assert restarted[1]["discarded"] is False


@pytest.mark.parametrize("fault", ("drop", "raise"))
def test_logger_drop_or_exception_cannot_change_control_or_emergency(commands, contract, monkeypatch, fault):
    recorder = Recorder(drop=fault == "drop", fail=fault == "raise")
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP, 0, L2 | DOWN)
    snapshots, policy = run_worker(monkeypatch, commands, contract, [(key, q) for key in keys],
                                   log_client=recorder)
    assert snapshots[4].mode == snapshots[5].mode == Mode.POLICY
    assert snapshots[6].mode == Mode.DAMPING
    assert len(policy.observations) == 3
    assert commands.failed.value == 0
    assert bool(recorder.errors) == (fault == "raise")


def test_payload_encoding_failure_cannot_change_targets_or_stop_chord(commands, contract, monkeypatch):
    recorder = Recorder()

    def invalid_encoding(*args, **kwargs):
        raise ValueError("simulated encoding failure")

    monkeypatch.setattr(policy_log, "encode_record", invalid_encoding)
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP, 0, L2 | UP)
    snapshots, _ = run_worker(monkeypatch, commands, contract, [(key, q) for key in keys],
                              log_client=recorder)
    assert snapshots[4].mode == snapshots[5].mode == Mode.POLICY
    assert snapshots[6].mode == Mode.DAMPING
    assert commands.failed.value == 0
    assert recorder.records == [] and recorder.errors
    assert all("encoding failure" in message for message in recorder.errors)


def test_inference_exception_records_actual_input_and_memory_before_worker_failure(
    commands, contract, monkeypatch,
):
    recorder = Recorder()
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP)
    clock = SimpleNamespace(index=0, now=10.)

    class FailingPolicy:
        def __init__(self, path):
            self.calls = 0
            self.reset()

        def reset(self):
            self.cache = np.zeros((1, 90, 55), np.float32)
            self.h_in = np.zeros((1, 1, 350), np.float32)
            self.height_in = np.zeros((1, 160), np.float32)
            self.steps = 0

        def infer(self, observation):
            self.calls += 1
            if self.calls == 1:  # Successful startup warmup, excluded from log counts.
                return np.zeros(29, np.float32)
            self.cache.fill(3.)
            raise ArithmeticError("inference failed after cache mutation")

    class States:
        def read(self, previous):
            return RobotState(q, np.zeros(29, np.float32), np.array([1., 0., 0., 0.]),
                              np.zeros(3), keys[clock.index], (0., 0., 0.), clock.now)

    class Stop:
        def is_set(self):
            return clock.index >= len(keys)

        def wait(self, duration):
            clock.index += 1
            clock.now = 10. + clock.index * .02
            return self.is_set()

    commands.stop = Stop()
    commands.enabled.set()
    monkeypatch.setattr(cane_policy, "CanePolicy", FailingPolicy)
    monkeypatch.setattr(control_runtime.signal, "signal", lambda *args: None)
    monkeypatch.setattr(control_runtime.time, "monotonic", lambda: clock.now)
    control_runtime.control_worker(commands, States(), contract, .04, 3., (1., 1., 1.25),
                                   "unused.onnx", None, recorder)
    assert commands.ready.is_set() and commands.failed.value == 1
    assert recorder.decoded("policy_step") == []
    records = recorder.decoded("policy_error")
    assert len(records) == 1
    _, metadata, arrays = records[0]
    assert metadata["discarded"] is True and metadata["command_sequence"] is None
    assert metadata["model_count"] == 0 and "inference failed" in metadata["error"]
    assert metadata["model_started"] <= metadata["model_finished"]
    assert arrays["obs"].shape == (1, 1164)
    np.testing.assert_array_equal(arrays["cache_before"], np.zeros((1, 90, 55)))
    np.testing.assert_array_equal(arrays["cache_after"], np.full((1, 90, 55), 3.))
    assert "inference failed" in recorder.decoded("control_error")[0][1]["error"]
    assert recorder.decoded("control_stopped")[0][1]["failed"] is True
