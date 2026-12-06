"""Portable numeric flight-record payloads; no SDK, inference, or filesystem IO.

Payload: uint32 little-endian JSON-header length, UTF-8 JSON header, then packed
little-endian float32 arrays. Timestamps and sequence numbers remain JSON
numbers, rather than losing precision in the float32 numerical payload.
"""
import json
import math
import struct

import numpy as np


SCHEMA = "g1.policy.v1"
MAX_PAYLOAD_BYTES = 65536
_HEADER_LENGTH = struct.Struct("<I")


def encode_record(metadata, arrays):
    """Encode complete arrays, including nonfinite values useful for diagnosis."""
    chunks, descriptors, offset = [], [], 0
    for name, values in arrays.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Array names must be nonempty strings")
        value = np.ascontiguousarray(values, dtype="<f4")
        data = value.tobytes()
        descriptors.append({"name": name, "shape": list(value.shape),
                            "dtype": "<f4", "offset": offset, "nbytes": len(data)})
        chunks.append(data)
        offset += len(data)
    header = json.dumps({"schema": SCHEMA, "metadata": metadata, "arrays": descriptors},
                        ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    size = _HEADER_LENGTH.size + len(header) + offset
    if size > MAX_PAYLOAD_BYTES:
        raise ValueError("Policy record exceeds {} bytes: {}".format(MAX_PAYLOAD_BYTES, size))
    return _HEADER_LENGTH.pack(len(header)) + header + b"".join(chunks)


def decode_record(payload):
    """Return ``(metadata, arrays)`` with independent writable NumPy arrays."""
    if len(payload) < _HEADER_LENGTH.size or len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("Invalid policy payload length")
    header_size = _HEADER_LENGTH.unpack_from(payload)[0]
    start = _HEADER_LENGTH.size + header_size
    if start > len(payload):
        raise ValueError("Truncated policy header")
    try:
        header = json.loads(payload[_HEADER_LENGTH.size:start].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError("Invalid policy JSON header") from error
    if not isinstance(header, dict) or header.get("schema") != SCHEMA:
        raise ValueError("Unsupported policy record schema")
    if not isinstance(header.get("metadata"), dict) or not isinstance(header.get("arrays"), list):
        raise ValueError("Invalid policy metadata or descriptors")
    arrays, expected_offset = {}, 0
    for descriptor in header["arrays"]:
        if not isinstance(descriptor, dict):
            raise ValueError("Invalid array descriptor")
        name, shape = descriptor.get("name"), descriptor.get("shape")
        if not isinstance(name, str) or not name or name in arrays:
            raise ValueError("Invalid or duplicate array name")
        if not isinstance(shape, list) or any(type(value) is not int or value < 0 for value in shape):
            raise ValueError("Invalid array shape")
        count = math.prod(shape)
        nbytes = count * 4
        if (descriptor.get("dtype") != "<f4" or descriptor.get("offset") != expected_offset
                or descriptor.get("nbytes") != nbytes or start + expected_offset + nbytes > len(payload)):
            raise ValueError("Invalid array extent")
        arrays[name] = np.frombuffer(payload, dtype="<f4", count=count,
                                    offset=start + expected_offset).reshape(shape).copy()
        expected_offset += nbytes
    if start + expected_offset != len(payload):
        raise ValueError("Unexpected trailing array bytes")
    return header["metadata"], arrays
