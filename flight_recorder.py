"""Bounded, nonblocking G1 flight recording with a separate disk writer.

Each client has exactly one producer. The producer only copies into its own
shared-memory ring; gzip, filesystem operations and flushing run in a spawned
process. A full/busy ring drops explicitly instead of delaying motor control.
The on-disk format is versioned and contains bytes, never Python pickle.
"""
import ctypes
import gzip
import json
import math
import os
from pathlib import Path
import signal
import struct
import time

FORMAT_VERSION = 1
SOURCES = ("send", "state", "policy")
DEFAULT_CAPACITIES = {"send": 1024, "state": 1024, "policy": 128}
DEFAULT_PAYLOADS = {"send": 4096, "state": 4096, "policy": 65536}
MAX_KIND_BYTES = 128
MAX_PAYLOAD = 65536
MAX_VOLUME_BYTES = 32 * 1024 * 1024
MAGIC = b"G1LOG\x00\r\n"
VOLUME_HEADER = struct.Struct("<8sHHI")
RECORD_HEADER = struct.Struct("<BBHQQI")
SLOT_HEADER = struct.Struct("<QQHI")
_COUNTERS = ("attempted", "emitted", "dropped", "full_drops", "lock_drops",
             "invalid_drops", "closed_drops", "failed_drops", "error_count", "written")
_CI = {name: index for index, name in enumerate(_COUNTERS)}


def _read_text(buffer):
    return bytes(buffer).split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def _write_text(buffer, value):
    value = str(value).encode("utf-8", errors="replace")[:len(buffer) - 1]
    buffer.value = value


def _atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


class _Client:
    def __init__(self, context, source, capacity, max_payload, closed, writer_failed):
        self.source, self.capacity, self.max_payload = source, capacity, max_payload
        self.slot_size = SLOT_HEADER.size + MAX_KIND_BYTES + max_payload
        self._bytes = context.RawArray(ctypes.c_ubyte, capacity * self.slot_size)
        self._positions = context.RawArray(ctypes.c_uint64, 2)  # read, write
        self._counts = context.RawArray(ctypes.c_uint64, len(_COUNTERS))
        # Two POSIX semaphores provide ARM memory ordering without a shared
        # mutex. Only the producer owns write; only the consumer owns read.
        # Neither side ever waits in acquire(). A slot is reusable only after
        # the consumer has finished copying it out.
        self._empty = context.Semaphore(capacity)
        self._ready = context.Semaphore(0)
        self._error = context.RawArray(ctypes.c_char, 2048)
        self._failed = context.RawValue(ctypes.c_bool, False)
        self._closed, self._writer_failed = closed, writer_failed

    @property
    def attempted(self):
        return int(self._counts[_CI["attempted"]])

    @property
    def emitted(self):
        return int(self._counts[_CI["emitted"]])

    @property
    def dropped(self):
        return int(self._counts[_CI["dropped"]])

    @property
    def failed(self):
        return bool(self._failed.value or self._writer_failed.value)

    def record_error(self, message):
        self._counts[_CI["error_count"]] += 1
        _write_text(self._error, message)
        self._failed.value = True

    def _drop(self, reason):
        self._counts[_CI["dropped"]] += 1
        self._counts[_CI[reason]] += 1
        return False

    def emit(self, kind, payload, timestamp_ns=None):
        """Try one memory copy. Never wait for a lock, disk, or another process."""
        self._counts[_CI["attempted"]] += 1
        sequence = self.attempted
        if self._closed.value:
            return self._drop("closed_drops")
        if self.failed:
            return self._drop("failed_drops")
        try:
            if not isinstance(kind, str) or not isinstance(payload, bytes):
                raise ValueError("kind must be str and payload must be immutable bytes")
            encoded = kind.encode("utf-8")
            if not 0 < len(encoded) <= MAX_KIND_BYTES or len(payload) > self.max_payload:
                raise ValueError("kind or payload exceeds this source's fixed slot")
            stamp = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
            if isinstance(stamp, bool) or int(stamp) != stamp or not 0 <= stamp < 2**64:
                raise ValueError("timestamp_ns must be a nonnegative uint64")
            header = SLOT_HEADER.pack(sequence, int(stamp), len(encoded), len(payload))
        except (ValueError, TypeError, OverflowError, struct.error, UnicodeError) as error:
            self.record_error("invalid recording input: %s" % error)
            return self._drop("invalid_drops")
        if not self._empty.acquire(False):
            return self._drop("full_drops")
        write = self._positions[1]
        slot = write % self.capacity
        try:
            offset = slot * self.slot_size
            view = memoryview(self._bytes).cast("B")
            view[offset:offset + SLOT_HEADER.size] = header
            offset += SLOT_HEADER.size
            view[offset:offset + len(encoded)] = encoded
            offset += MAX_KIND_BYTES
            view[offset:offset + len(payload)] = payload
            self._positions[1] = write + 1
            self._counts[_CI["emitted"]] += 1
            self._ready.release()
            return True
        except BaseException:
            self._empty.release()
            raise

    def _take(self):
        if not self._ready.acquire(False):
            return None
        read = self._positions[0]
        slot = read % self.capacity
        try:
            offset = slot * self.slot_size
            view = memoryview(self._bytes).cast("B")
            sequence, stamp, kind_len, length = SLOT_HEADER.unpack_from(view, offset)
            offset += SLOT_HEADER.size
            kind = bytes(view[offset:offset + kind_len])
            offset += MAX_KIND_BYTES
            payload = bytes(view[offset:offset + length])
        finally:
            self._positions[0] = read + 1
            self._empty.release()
        return sequence, stamp, kind, payload

    def _stats(self):
        result = {name: int(self._counts[index]) for name, index in _CI.items()}
        result["last_error"] = _read_text(self._error) or None
        result["queued"] = max(0, int(self._positions[1]) - int(self._positions[0]))
        result["unwritten"] = max(0, result["emitted"] - result["written"])
        result["sequence_gaps"] = max(0, result["attempted"] - result["written"])
        return result


def _summary(clients, completed, writer_error, volumes, extra_errors=()):
    sources = {name: client._stats() for name, client in clients.items()}
    errors = list(extra_errors)
    if writer_error and writer_error not in errors:
        errors.append(writer_error)
    for name, stats in sources.items():
        if stats["last_error"]:
            errors.append("%s: %s" % (name, stats["last_error"]))
    healthy = (completed and not errors and
               all(s["dropped"] == 0 and s["unwritten"] == 0 for s in sources.values()))
    return {"format_version": FORMAT_VERSION, "completed": bool(completed),
            "healthy": bool(healthy), "errors": errors, "sources": sources,
            "volumes": volumes}


def _writer(logdir, metadata, clients, volume_bytes, stop, ready, completed,
            created, writer_failed, writer_error):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    path = Path(logdir)
    volumes, manifest = [], None
    raw = compressed = None
    current = None

    def manifest_write():
        _atomic_json(path / "manifest.json", manifest)

    def finish_volume():
        nonlocal raw, compressed
        if compressed is not None:
            compressed.close()
            compressed = None
        if raw is not None:
            raw.flush()
            os.fsync(raw.fileno())
            raw.close()
            raw = None
            current["compressed_bytes"] = (path / current["name"]).stat().st_size
            current["closed"] = True
            manifest_write()

    def open_volume():
        nonlocal raw, compressed, current
        number = len(volumes) + 1
        current = {"name": "volume_%06d.g1log.gz" % number, "closed": False,
                   "records": 0, "uncompressed_bytes": VOLUME_HEADER.size,
                   "compressed_bytes": None}
        raw = (path / current["name"]).open("xb")
        compressed = gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=raw, mtime=0)
        compressed.write(VOLUME_HEADER.pack(MAGIC, FORMAT_VERSION, 0, number))
        compressed.flush()
        raw.flush()
        volumes.append(current)
        manifest_write()

    try:
        path.mkdir(parents=True, exist_ok=False)
        created.value = True
        manifest = {
            "format_version": FORMAT_VERSION, "metadata": metadata,
            "volume_uncompressed_limit": volume_bytes,
            "sources": {name: {"id": SOURCES.index(name), "capacity": client.capacity,
                                "max_payload_bytes": client.max_payload}
                        for name, client in clients.items()},
            "binary_format": {"endianness": "little", "volume_header": VOLUME_HEADER.format,
                              "record_header": RECORD_HEADER.format,
                              "record_fields": ["source_id", "flags_zero", "kind_bytes", "sequence",
                                                "timestamp_ns", "payload_bytes"],
                              "record_body": "UTF-8 kind immediately followed by payload bytes",
                              "sequence": "Starts at 1 per source; every emit attempt consumes one sequence"},
            "volumes": volumes,
        }
        open_volume()
        ready.set()
        next_flush = time.monotonic() + .5
        while True:
            progress = False
            for name, client in clients.items():
                # Rotate between sources; at most eight records per source so
                # state/send traffic cannot starve the larger policy records.
                for _ in range(8):
                    item = client._take()
                    if item is None:
                        break
                    progress = True
                    sequence, stamp, kind, payload = item
                    record = RECORD_HEADER.pack(SOURCES.index(name), 0, len(kind), sequence,
                                                stamp, len(payload)) + kind + payload
                    if current["uncompressed_bytes"] + len(record) > volume_bytes:
                        finish_volume()
                        open_volume()
                    compressed.write(record)
                    client._counts[_CI["written"]] += 1
                    current["records"] += 1
                    current["uncompressed_bytes"] += len(record)
            if stop.is_set() and all(c._positions[0] == c._positions[1] for c in clients.values()):
                break
            now = time.monotonic()
            if now >= next_flush:
                compressed.flush()
                raw.flush()
                next_flush = now + .5
            if not progress:
                # Producers never wait on this event or perform a wakeup syscall.
                time.sleep(.001)
        finish_volume()
        completed.value = True
    except BaseException as error:
        writer_failed.value = True
        _write_text(writer_error, "%s: %s" % (type(error).__name__, error))
    finally:
        ready.set()
        if compressed is not None:
            try:
                compressed.close()
            except Exception:
                pass
        if raw is not None:
            try:
                raw.close()
            except Exception:
                pass
        if created.value:
            try:
                _atomic_json(path / "summary.json", _summary(
                    clients, completed.value, _read_text(writer_error), volumes))
            except Exception as error:
                completed.value = False
                writer_failed.value = True
                _write_text(writer_error, "Summary write failed: %s" % error)


class Recorder:
    def __init__(self, context, logdir, metadata, capacities=None, max_payload=None,
                 volume_bytes=16 * 1024 * 1024):
        self.context, self.logdir = context, Path(logdir)
        # Check serializability before taking ownership of a directory/robot.
        self.metadata = json.loads(json.dumps(metadata, allow_nan=False))
        capacities = dict(DEFAULT_CAPACITIES, **(capacities or {}))
        payloads = dict(DEFAULT_PAYLOADS)
        if isinstance(max_payload, dict):
            payloads.update(max_payload)
        elif max_payload is not None:
            payloads = dict.fromkeys(SOURCES, max_payload)
        if set(capacities) != set(SOURCES) or set(payloads) != set(SOURCES):
            raise ValueError("Unknown recorder source")
        for value in list(capacities.values()) + list(payloads.values()):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("Ring capacities and payload sizes must be positive integers")
        if max(payloads.values()) > MAX_PAYLOAD:
            raise ValueError("Maximum payload is 65536 bytes")
        minimum = VOLUME_HEADER.size + RECORD_HEADER.size + MAX_KIND_BYTES + max(payloads.values())
        if not isinstance(volume_bytes, int) or not minimum <= volume_bytes <= MAX_VOLUME_BYTES:
            raise ValueError("Volume limit must fit one maximum record and be <= 32 MiB")
        self.volume_bytes = volume_bytes
        self._accept_closed = context.RawValue(ctypes.c_bool, False)
        self._writer_failed = context.RawValue(ctypes.c_bool, False)
        self._writer_error = context.RawArray(ctypes.c_char, 4096)
        self._completed = context.RawValue(ctypes.c_bool, False)
        self._created = context.RawValue(ctypes.c_bool, False)
        self._ready, self._stop = context.Event(), context.Event()
        self.clients = {name: _Client(context, name, capacities[name], payloads[name],
                                     self._accept_closed, self._writer_failed) for name in SOURCES}
        self._process, self._closed_summary = None, None

    def _check_process(self):
        if (self._process is not None and self._process.exitcode is not None
                and (self._process.exitcode != 0 or not self._completed.value)
                and not self._writer_failed.value):
            self._writer_failed.value = True
            _write_text(self._writer_error, "Writer exited before completing (exitcode=%s)" % self._process.exitcode)

    @property
    def failed(self):
        self._check_process()
        return bool(self._writer_failed.value or any(c._failed.value for c in self.clients.values()))

    @property
    def error(self):
        self._check_process()
        return "; ".join(filter(None, [_read_text(self._writer_error)] +
                               ["%s: %s" % (n, _read_text(c._error)) for n, c in self.clients.items()
                                if c._failed.value]))

    def stats(self):
        return {"sources": {name: client._stats() for name, client in self.clients.items()},
                "failed": self.failed, "error": self.error}

    def start(self, timeout=10.):
        if self._process is not None or self._accept_closed.value:
            raise RuntimeError("Recorder cannot be started twice or after closing")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Start timeout must be positive and finite")
        self._process = self.context.Process(target=_writer, args=(
            str(self.logdir), self.metadata, self.clients, self.volume_bytes, self._stop,
            self._ready, self._completed, self._created, self._writer_failed, self._writer_error),
            name="g1-flight-writer", daemon=True)
        try:
            self._process.start()
        except Exception as error:
            self._writer_failed.value = True
            _write_text(self._writer_error, "Cannot start flight writer: %s" % error)
            self._process = None
            self._accept_closed.value = True
            raise RuntimeError(self.error) from error
        deadline = time.monotonic() + timeout
        while not self._ready.wait(min(.05, max(0., deadline - time.monotonic()))):
            if self.failed or time.monotonic() >= deadline:
                detail = self.error or "Flight recorder startup timed out"
                self.close(timeout=1.)
                raise RuntimeError(detail)
        if self.failed:
            detail = self.error
            self.close(timeout=1.)
            raise RuntimeError("Flight recorder initialization failed: " + detail)
        return self.clients

    def close(self, timeout=10.):
        """Stop accepting and flush; call after all producer processes stopped."""
        if self._closed_summary is not None:
            return self._closed_summary
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Close timeout must be nonnegative and finite")
        self._accept_closed.value = True
        self._stop.set()
        extra_errors, volumes = [], []
        if self._process is not None:
            self._process.join(timeout)
            if self._process.is_alive():
                extra_errors.append("Writer shutdown timed out; tail records may be missing")
                self._writer_failed.value = True
                self._completed.value = False
                self._process.terminate()
                self._process.join(1.)
            self._check_process()
        else:
            extra_errors.append("Recorder was not started")
        if self._created.value:
            try:
                volumes = json.loads((self.logdir / "manifest.json").read_text(encoding="utf-8"))["volumes"]
            except (OSError, ValueError, KeyError) as error:
                extra_errors.append("Cannot read volume manifest: %s" % error)
        completed = bool(self._completed.value and not self._writer_failed.value and not extra_errors)
        summary = _summary(self.clients, completed, _read_text(self._writer_error), volumes, extra_errors)
        if self._created.value and (self._process is None or not self._process.is_alive()):
            try:
                _atomic_json(self.logdir / "summary.json", summary)
            except (OSError, ValueError) as error:
                summary["completed"] = summary["healthy"] = False
                summary["errors"].append("Cannot save final summary: %s" % error)
                self._writer_failed.value = True
                _write_text(self._writer_error, summary["errors"][-1])
        self._closed_summary = summary
        return summary


def iter_records(logdir):
    """Yield complete records in writer order, rejecting damaged/unsafe input.

    Records from different producers need not be globally time-sorted. Missing
    source sequences and final summary counters expose drops. A truncated gzip
    may yield complete prefix records before raising an error; it is incomplete.
    """
    root = Path(logdir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported flight-log format version")
    volumes = manifest.get("volumes")
    if not isinstance(volumes, list) or not volumes:
        raise ValueError("Flight-log manifest has no volumes")
    previous_sequences = dict.fromkeys(SOURCES, 0)
    for number, volume in enumerate(volumes, 1):
        name = volume.get("name") if isinstance(volume, dict) else None
        if name != "volume_%06d.g1log.gz" % number:
            raise ValueError("Invalid/nonsequential flight-log volume name")
        path = root / name
        if path.is_symlink():
            raise ValueError("Flight-log volumes must not be symbolic links")
        with gzip.open(str(path), "rb") as stream:
            raw = stream.read(VOLUME_HEADER.size)
            if len(raw) != VOLUME_HEADER.size:
                raise ValueError("Truncated flight-log volume header")
            magic, version, reserved, index = VOLUME_HEADER.unpack(raw)
            if (magic, version, reserved, index) != (MAGIC, FORMAT_VERSION, 0, number):
                raise ValueError("Invalid flight-log volume header")
            total = VOLUME_HEADER.size
            while True:
                header = stream.read(RECORD_HEADER.size)
                if not header:
                    break
                if len(header) != RECORD_HEADER.size:
                    raise ValueError("Truncated flight-log record header")
                source_id, flags, kind_len, sequence, stamp, length = RECORD_HEADER.unpack(header)
                if (source_id >= len(SOURCES) or flags != 0 or not 0 < kind_len <= MAX_KIND_BYTES
                        or length > MAX_PAYLOAD):
                    raise ValueError("Invalid flight-log record length/source/flags")
                total += RECORD_HEADER.size + kind_len + length
                if total > MAX_VOLUME_BYTES:
                    raise ValueError("Flight-log volume exceeds format size limit")
                data = stream.read(kind_len + length)
                if len(data) != kind_len + length:
                    raise ValueError("Truncated flight-log record payload")
                source = SOURCES[source_id]
                if sequence <= previous_sequences[source]:
                    raise ValueError("Non-increasing source sequence in flight log")
                previous_sequences[source] = sequence
                yield {"source": source, "sequence": sequence,
                       "kind": data[:kind_len].decode("utf-8"), "timestamp_ns": stamp,
                       "payload": data[kind_len:]}
