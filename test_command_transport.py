"""Offline parity and invalidation checks; never opens DDS or a robot link."""
import dataclasses
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dds_runtime import configure_native_dds

configure_native_dds()
sys.path.insert(0, str(HERE / "vendor" / "unitree_sdk2_python"))
from cyclonedds.idl._support import Buffer, Endianness
from unitree_sdk2py.idl.default import (
    unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_,
)
from unitree_sdk2py.utils.crc import CRC
from command_transport import CommandWriter, FastCRC


def randomize(message, rng):
    """Visit every SDK field, including unused motors and reserved arrays."""
    def value(original, field):
        if dataclasses.is_dataclass(original):
            randomize(original, rng)
            return original
        if isinstance(original, list):
            return [value(item, field) for item in original]
        if isinstance(original, float):
            return rng.uniform(-100., 100.)
        if isinstance(original, int):
            if field in ("reserve", "sensor", "motorstate", "crc", "tick", "version"):
                return rng.randrange(2**32)
            if field == "temperature":
                return rng.randrange(-32768, 32768)
            return rng.randrange(256)
        raise AssertionError((field, type(original)))

    for field in dataclasses.fields(message):
        setattr(message, field.name, value(getattr(message, field.name), field.name))


@pytest.mark.parametrize("factory", (unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_))
def test_fast_crc_matches_sdk_for_randomized_complete_messages(factory):
    reference, fast, rng = CRC(), FastCRC(), random.Random(812)
    assert type(fast) is FastCRC  # SDK base singleton must not swallow subclass.
    for _ in range(25):
        message = factory()
        randomize(message, rng)
        assert fast.Crc(message) == reference.Crc(message)


def test_fast_crc_non_native_endian_fallback_keeps_explicit_little_endian(monkeypatch):
    message = unitree_hg_msg_dds__LowState_()
    randomize(message, random.Random(34))
    expected = CRC().Crc(message)
    monkeypatch.setattr(sys, "byteorder", "big")
    assert FastCRC().Crc(message) == expected


class RecordingPublisher:
    def __init__(self):
        self.payloads = []
        self.success = True

    def Write(self, command):
        self.payloads.append(command.serialize(use_version_2=False))
        return self.success


@pytest.fixture
def transport():
    command, crc, publisher = unitree_hg_msg_dds__LowCmd_(), FastCRC(), RecordingPublisher()
    raw_serialize = command.serialize
    calls = {"serialize": 0, "crc": 0}

    def serialize(*args, **kwargs):
        calls["serialize"] += 1
        return raw_serialize(*args, **kwargs)

    raw_crc = crc.Crc

    def compute_crc(message):
        calls["crc"] += 1
        return raw_crc(message)

    command.serialize, crc.Crc = serialize, compute_crc
    writer = CommandWriter(publisher, command=command, crc=crc)
    return writer, publisher, calls, raw_serialize


def inputs():
    return (SimpleNamespace(mode_machine=5), np.linspace(-1., 1., 29, dtype=np.float32),
            np.full(29, 40., dtype=np.float32), np.full(29, 2., dtype=np.float32))


def test_default_constructor_preserves_sdk_message_and_unused_motors():
    publisher = RecordingPublisher()
    writer = CommandWriter(publisher)
    writer.write(*inputs())
    decoded = type(writer.command).deserialize(publisher.payloads[-1])
    assert type(decoded) is type(unitree_hg_msg_dds__LowCmd_())
    assert decoded.mode_pr == 0
    assert all(motor.mode == 0 for motor in decoded.motor_cmd[29:])
    assert CRC().Crc(decoded) == decoded.crc


def test_unchanged_command_still_publishes_every_time_without_repacking(transport):
    writer, publisher, calls, _ = transport
    state, q, kp, kd = inputs()
    for _ in range(20):
        writer.write(state, q.copy(), kp.copy(), kd.copy())
    assert len(publisher.payloads) == 20
    assert calls == {"serialize": 1, "crc": 1}
    assert len(set(publisher.payloads)) == 1
    assert writer.last_prepare_seconds >= 0 and writer.last_write_seconds >= 0


@pytest.mark.parametrize("field", ("q", "kp", "kd", "mode"))
def test_any_command_change_invalidates_before_next_publish(transport, field):
    writer, publisher, calls, _ = transport
    state, q, kp, kd = inputs()
    writer.write(state, q, kp, kd)
    if field == "mode":
        state.mode_machine = 4
    else:
        target = {"q": q, "kp": kp, "kd": kd}[field]
        target[0] = np.nextafter(target[0], np.float32(np.inf))
    writer.write(state, q, kp, kd)
    assert calls == {"serialize": 2, "crc": 2}
    assert publisher.payloads[0] != publisher.payloads[1]


def test_damping_immediately_replaces_cached_policy_command(transport):
    writer, publisher, calls, _ = transport
    state, q, kp, kd = inputs()
    writer.write(state, q, kp, kd)
    writer.write(state, np.zeros(29, np.float32), np.zeros(29, np.float32),
                 np.full(29, 3., np.float32))
    decoded = type(writer.command).deserialize(publisher.payloads[-1])
    assert calls == {"serialize": 2, "crc": 2}
    for motor in decoded.motor_cmd[:29]:
        assert (motor.mode, motor.q, motor.dq, motor.tau, motor.kp, motor.kd) == (1, 0., 0., 0., 0., 3.)
    assert CRC().Crc(decoded) == decoded.crc


def test_cached_serialization_matches_original_for_each_wire_format(transport):
    writer, _, calls, raw_serialize = transport
    writer.write(*inputs())
    for version in (None, False, True):
        for endian in (None, Endianness.Little, Endianness.Big):
            expected = raw_serialize(use_version_2=version, endianness=endian)
            assert writer.command.serialize(use_version_2=version, endianness=endian) == expected
            count = calls["serialize"]
            assert writer.command.serialize(use_version_2=version, endianness=endian) == expected
            assert calls["serialize"] == count
    writer.invalidate()
    assert writer._serialized == {}
    count = calls["serialize"]
    writer.write(*inputs())
    assert calls["serialize"] == count + 1


def test_explicit_serialization_buffer_preserves_sdk_side_effects(transport):
    writer, _, calls, raw_serialize = transport
    writer.write(*inputs())
    actual, reference = Buffer(), Buffer()
    expected = raw_serialize(buffer=reference, use_version_2=False)
    count = calls["serialize"]
    assert writer.command.serialize(buffer=actual, use_version_2=False) == expected
    assert actual.tell() == reference.tell() > 0
    assert calls["serialize"] == count + 1


def test_bad_inputs_or_write_failure_are_not_silently_accepted(transport):
    writer, publisher, _, _ = transport
    state, q, kp, kd = inputs()
    with pytest.raises(ValueError, match="29"):
        writer.write(state, q[:28], kp, kd)
    q[0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        writer.write(state, q, kp, kd)
    assert not publisher.payloads
    publisher.success = False
    with pytest.raises(RuntimeError, match="DDS write failed"):
        writer.write(*inputs())
    assert len(publisher.payloads) == 1
