"""Decode complete G1 packets retained from the SDK's CRC packing operation.

These are NOT CycloneDDS CDR bytes or captured Ethernet/UDP packets. The encoding
is exactly the little-endian, explicitly padded ``struct.pack`` layout used by
unitree_sdk2_python's CRC helper for unitree_hg LowState (2092 bytes) and LowCmd
(1004 bytes). The final uint32 is the message CRC. Decoders check packet length,
but intentionally do not validate CRC, so recorded rejected states remain useful.

Returned dictionaries mirror all SDK dataclass fields, including 35 motors and
reserved fields. Fixed arrays become lists; float values are decoded float32
values represented as Python floats. PACKET_SCHEMAS documents all field offsets
and record sizes. This module uses only the standard library and works offline.
"""

import struct


LOWCMD_FORMAT = "<2B2x" + "B3x5fI" * 35 + "5I"
LOWSTATE_FORMAT = "<2I2B2xI" + "13fh2x" + "B3x4f2hf7I" * 35 + "40B5I"
LOWCMD_SIZE = struct.calcsize(LOWCMD_FORMAT)
LOWSTATE_SIZE = struct.calcsize(LOWSTATE_FORMAT)
RAW_PACKET_ENCODING = "unitree_sdk2_crc_packed_little_endian_v1"


def _field(offset, scalar_type, count=1):
    return {"offset": offset, "type": scalar_type, "count": count}


PACKET_SCHEMAS = {
    "LowCmd": {
        "encoding": RAW_PACKET_ENCODING,
        "size": LOWCMD_SIZE,
        "struct_format": LOWCMD_FORMAT,
        "fields": {
            "mode_pr": _field(0, "uint8"),
            "mode_machine": _field(1, "uint8"),
            "motor_cmd": {
                "offset": 4, "count": 35, "stride": 28,
                "struct_format": "<B3x5fI",
                "fields": {
                    "mode": _field(0, "uint8"),
                    "q": _field(4, "float32"),
                    "dq": _field(8, "float32"),
                    "tau": _field(12, "float32"),
                    "kp": _field(16, "float32"),
                    "kd": _field(20, "float32"),
                    "reserve": _field(24, "uint32"),
                },
            },
            "reserve": _field(984, "uint32", 4),
            "crc": _field(1000, "uint32"),
        },
    },
    "LowState": {
        "encoding": RAW_PACKET_ENCODING,
        "size": LOWSTATE_SIZE,
        "struct_format": LOWSTATE_FORMAT,
        "fields": {
            "version": _field(0, "uint32", 2),
            "mode_pr": _field(8, "uint8"),
            "mode_machine": _field(9, "uint8"),
            "tick": _field(12, "uint32"),
            "imu_state": {
                "offset": 16, "size": 56, "struct_format": "<13fh2x",
                "fields": {
                    "quaternion": _field(0, "float32", 4),
                    "gyroscope": _field(16, "float32", 3),
                    "accelerometer": _field(28, "float32", 3),
                    "rpy": _field(40, "float32", 3),
                    "temperature": _field(52, "int16"),
                },
            },
            "motor_state": {
                "offset": 72, "count": 35, "stride": 56,
                "struct_format": "<B3x4f2hf7I",
                "fields": {
                    "mode": _field(0, "uint8"),
                    "q": _field(4, "float32"),
                    "dq": _field(8, "float32"),
                    "ddq": _field(12, "float32"),
                    "tau_est": _field(16, "float32"),
                    "temperature": _field(20, "int16", 2),
                    "vol": _field(24, "float32"),
                    "sensor": _field(28, "uint32", 2),
                    "motorstate": _field(36, "uint32"),
                    "reserve": _field(40, "uint32", 4),
                },
            },
            "wireless_remote": _field(2032, "uint8", 40),
            "reserve": _field(2072, "uint32", 4),
            "crc": _field(2088, "uint32"),
        },
    },
}

_CMD_HEADER = struct.Struct("<2B2x")
_CMD_MOTOR = struct.Struct("<B3x5fI")
_STATE_HEADER = struct.Struct("<2I2B2xI")
_IMU = struct.Struct("<13fh2x")
_STATE_MOTOR = struct.Struct("<B3x4f2hf7I")
_TAIL = struct.Struct("<5I")


def _packet_view(packet, size, name):
    try:
        view = memoryview(packet)
    except TypeError as error:
        raise ValueError("{} requires a bytes-like SDK CRC packet".format(name)) from error
    if view.nbytes != size or not view.c_contiguous:
        raise ValueError("{} requires exactly {} contiguous bytes".format(name, size))
    return view


def decode_lowcmd_packet(packet):
    """Decode every LowCmd field from its 1004-byte SDK CRC-layout packet."""
    view = _packet_view(packet, LOWCMD_SIZE, "LowCmd")
    mode_pr, mode_machine = _CMD_HEADER.unpack_from(view)
    motors = []
    for index in range(35):
        data = _CMD_MOTOR.unpack_from(view, 4 + index * _CMD_MOTOR.size)
        motors.append(dict(zip(("mode", "q", "dq", "tau", "kp", "kd", "reserve"), data)))
    tail = _TAIL.unpack_from(view, 984)
    return {"mode_pr": mode_pr, "mode_machine": mode_machine,
            "motor_cmd": motors, "reserve": list(tail[:4]), "crc": tail[4]}


def decode_lowstate_packet(packet):
    """Decode every LowState field from its 2092-byte SDK CRC-layout packet."""
    view = _packet_view(packet, LOWSTATE_SIZE, "LowState")
    version0, version1, mode_pr, mode_machine, tick = _STATE_HEADER.unpack_from(view)
    imu = _IMU.unpack_from(view, 16)
    motors = []
    for index in range(35):
        data = _STATE_MOTOR.unpack_from(view, 72 + index * _STATE_MOTOR.size)
        motors.append({
            "mode": data[0], "q": data[1], "dq": data[2], "ddq": data[3],
            "tau_est": data[4], "temperature": list(data[5:7]), "vol": data[7],
            "sensor": list(data[8:10]), "motorstate": data[10],
            "reserve": list(data[11:15]),
        })
    remote = list(struct.unpack_from("<40B", view, 2032))
    tail = _TAIL.unpack_from(view, 2072)
    return {
        "version": [version0, version1], "mode_pr": mode_pr,
        "mode_machine": mode_machine, "tick": tick,
        "imu_state": {
            "quaternion": list(imu[:4]), "gyroscope": list(imu[4:7]),
            "accelerometer": list(imu[7:10]), "rpy": list(imu[10:13]),
            "temperature": imu[13],
        },
        "motor_state": motors, "wireless_remote": remote,
        "reserve": list(tail[:4]), "crc": tail[4],
    }
