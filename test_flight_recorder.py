"""Flight recorder tests use temporary files/shared memory, never DDS."""
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import struct
import time

import pytest

import flight_recorder as flight


def make_recorder(path, **kwargs):
    return flight.Recorder(mp.get_context("spawn"), path, {"test": True}, **kwargs)


def emit_in_child(client, count):
    for index in range(count):
        payload = struct.pack("<I", index) + bytes([index % 256]) * 48000
        assert client.emit("policy_step", payload, timestamp_ns=1000 + index)
        time.sleep(.002)


def test_ring_is_nonblocking_when_full_and_preserves_dropped_sequence(tmp_path):
    recorder = make_recorder(tmp_path / "unused", capacities={"send": 2}, max_payload=32)
    client = recorder.clients["send"]
    assert client.emit("one", b"a", 10)
    assert client.emit("two", b"b", 20)
    started = time.monotonic()
    assert not client.emit("lost", b"c", 30)
    assert time.monotonic() - started < .05
    assert client.attempted == 3 and client.emitted == 2 and client.dropped == 1
    assert client._stats()["full_drops"] == 1
    assert client._take() == (1, 10, b"one", b"a")
    assert client.emit("four", b"d", 40)
    assert client._take() == (2, 20, b"two", b"b")
    assert client._take() == (4, 40, b"four", b"d")
    assert client._take() is None
    recorder.close()


@pytest.mark.parametrize("kind,payload,stamp", [
    ("x", b"x" * 33, 1), ("", b"x", 1), ("x", b"x", -1),
    ("x", b"x", float("nan")), ("x", bytearray(b"x"), 1),
])
def test_invalid_record_marks_source_failed_without_hiding_drop(tmp_path, kind, payload, stamp):
    recorder = make_recorder(tmp_path / "unused", max_payload=32)
    client = recorder.clients["send"]
    assert not client.emit(kind, payload, stamp)
    assert client.failed and recorder.failed
    assert client.dropped == client.attempted == 1
    assert client._stats()["invalid_drops"] == 1
    assert not client.emit("later", b"ok", 2)
    assert client._stats()["failed_drops"] == 1
    assert "invalid recording input" in recorder.error
    recorder.close()


def test_spawn_writer_drains_all_sources_and_large_policy_payloads(tmp_path):
    directory = tmp_path / "flight"
    recorder = make_recorder(directory)
    clients = recorder.start()
    try:
        assert (directory / "manifest.json").is_file()
        process = mp.get_context("spawn").Process(target=emit_in_child, args=(clients["policy"], 24))
        process.start()
        for index in range(30):
            assert clients["send"].emit("send", b"command" + struct.pack("<I", index))
            assert clients["state"].emit("state", b"state" + struct.pack("<I", index))
            time.sleep(.002)
        process.join(5.)
        assert process.exitcode == 0
    finally:
        summary = recorder.close()
    assert summary["healthy"] and summary["completed"] and not summary["errors"]
    records = list(flight.iter_records(directory))
    for source, count in (("send", 30), ("state", 30), ("policy", 24)):
        subset = [record for record in records if record["source"] == source]
        assert [record["sequence"] for record in subset] == list(range(1, count + 1))
        assert summary["sources"][source]["written"] == count
        assert summary["sources"][source]["unwritten"] == 0
    policies = [record for record in records if record["source"] == "policy"]
    for index, record in enumerate(policies):
        assert record["timestamp_ns"] == 1000 + index
        assert record["payload"] == struct.pack("<I", index) + bytes([index]) * 48000
    assert recorder.close() is summary
    assert not clients["send"].emit("after_close", b"x")
    assert clients["send"]._stats()["closed_drops"] == 1


def test_volume_rotation_is_bounded_and_manifest_is_finalized(tmp_path):
    directory = tmp_path / "flight"
    recorder = make_recorder(directory, max_payload=256, volume_bytes=600)
    clients = recorder.start()
    try:
        for index in range(10):
            assert clients["send"].emit("record", bytes([index]) * 200, index)
    finally:
        summary = recorder.close()
    assert summary["healthy"]
    assert len(summary["volumes"]) == 5
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["metadata"] == {"test": True}
    assert manifest["volumes"] == summary["volumes"]
    for volume in summary["volumes"]:
        assert volume["closed"]
        assert volume["uncompressed_bytes"] <= 600
        assert len(gzip.decompress((directory / volume["name"]).read_bytes())) == volume["uncompressed_bytes"]
        assert volume["compressed_bytes"] == (directory / volume["name"]).stat().st_size
    assert len(list(flight.iter_records(directory))) == 10


def test_source_encoding_error_does_not_stop_other_sources(tmp_path):
    recorder = make_recorder(tmp_path / "flight")
    clients = recorder.start()
    try:
        clients["policy"].record_error("cannot encode observation")
        assert not clients["policy"].emit("policy_step", b"bad")
        assert clients["send"].emit("send", b"good")
        assert recorder.failed
    finally:
        summary = recorder.close()
    assert summary["completed"] and not summary["healthy"]
    assert summary["sources"]["policy"]["dropped"] == 1
    assert summary["sources"]["send"]["written"] == 1
    assert any("cannot encode observation" in message for message in summary["errors"])


def test_start_failure_does_not_overwrite_existing_directory(tmp_path):
    directory = tmp_path / "already_used"
    directory.mkdir()
    marker = directory / "summary.json"
    marker.write_text("do not overwrite")
    recorder = make_recorder(directory)
    with pytest.raises(RuntimeError, match="initialization failed"):
        recorder.start()
    assert recorder.failed and not recorder.close()["healthy"]
    assert marker.read_text() == "do not overwrite"


def test_dead_writer_is_reported_and_future_emits_do_not_block(tmp_path):
    recorder = make_recorder(tmp_path / "flight")
    clients = recorder.start()
    recorder._process.terminate()
    recorder._process.join(3.)
    assert recorder.failed
    started = time.monotonic()
    assert not clients["send"].emit("send", b"x")
    assert time.monotonic() - started < .05
    summary = recorder.close()
    assert not summary["completed"] and not summary["healthy"]
    assert any("Writer exited" in error for error in summary["errors"])


def test_process_start_failure_is_reported_and_close_remains_safe(tmp_path, monkeypatch):
    recorder = make_recorder(tmp_path / "flight")

    class CannotStart:
        def start(self):
            raise OSError("process resources unavailable")

    monkeypatch.setattr(recorder.context, "Process", lambda **kwargs: CannotStart())
    with pytest.raises(RuntimeError, match="Cannot start flight writer"):
        recorder.start()
    assert recorder.failed
    summary = recorder.close()
    assert not summary["healthy"] and not summary["completed"]
    assert not recorder.logdir.exists()


def test_overflow_is_preserved_in_summary_and_record_sequence(tmp_path):
    recorder = make_recorder(tmp_path / "flight", capacities={"send": 1}, max_payload=32)
    client = recorder.clients["send"]
    assert client.emit("first", b"one", 1)
    assert not client.emit("dropped", b"two", 2)
    recorder.start()
    summary = recorder.close()
    assert summary["completed"] and not summary["healthy"]
    assert summary["sources"]["send"]["attempted"] == 2
    assert summary["sources"]["send"]["sequence_gaps"] == 1
    assert [r["sequence"] for r in flight.iter_records(recorder.logdir)] == [1]


def write_forged(directory, record, volume_name="volume_000001.g1log.gz"):
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps({
        "format_version": 1, "volumes": [{"name": volume_name}]}))
    if "/" not in volume_name:
        (directory / volume_name).write_bytes(gzip.compress(
            flight.VOLUME_HEADER.pack(flight.MAGIC, 1, 0, 1) + record))


@pytest.mark.parametrize("record", [
    b"partial", flight.RECORD_HEADER.pack(0, 0, 1, 1, 1, 100) + b"xshort",
    flight.RECORD_HEADER.pack(9, 0, 1, 1, 1, 0) + b"x",
    flight.RECORD_HEADER.pack(0, 0, 1, 1, 1, 65537) + b"x",
])
def test_reader_rejects_incomplete_or_invalid_records(tmp_path, record):
    directory = tmp_path / "forged"
    write_forged(directory, record)
    with pytest.raises(ValueError):
        list(flight.iter_records(directory))


def test_reader_rejects_path_escape_and_truncated_gzip(tmp_path):
    escaped = tmp_path / "escaped"
    write_forged(escaped, b"", "../other.gz")
    with pytest.raises(ValueError, match="volume name"):
        list(flight.iter_records(escaped))
    truncated = tmp_path / "truncated"
    record = flight.RECORD_HEADER.pack(0, 0, 1, 1, 1, 3) + b"xabc"
    write_forged(truncated, record)
    path = truncated / "volume_000001.g1log.gz"
    path.write_bytes(path.read_bytes()[:-5])
    with pytest.raises((EOFError, OSError, ValueError)):
        list(flight.iter_records(truncated))


def test_constructor_rejects_unbounded_or_unknown_schema(tmp_path):
    with pytest.raises(ValueError):
        make_recorder(tmp_path / "x", volume_bytes=64 * 1024 * 1024)
    with pytest.raises(ValueError):
        make_recorder(tmp_path / "x", capacities={"unknown": 1})
    with pytest.raises(ValueError):
        make_recorder(tmp_path / "x", max_payload=70000)
    with pytest.raises(ValueError):
        make_recorder(tmp_path / "x", capacities={"send": 0})
