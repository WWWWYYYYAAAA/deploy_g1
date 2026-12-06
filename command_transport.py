"""Reduce repeated command preparation while preserving every SDK DDS write.

CommandWriter exclusively owns its LowCmd object. Any external field mutation
must be followed by invalidate() before publishing it again.
"""
import ctypes
import struct
import sys
import time

import numpy as np

from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_


class FastCRC(CRC):
    """SDK CRC packing/calculation without its Python byte-to-word loop."""

    def __new__(cls):
        # The SDK singleton can otherwise return an existing base CRC instance
        # when CRC() was constructed before this subclass.
        return object.__new__(cls)

    def __init__(self):
        super().__init__()
        self.last_packed = None

    def _CRC__Trans(self, packed):
        # Retain the exact SDK CRC-layout bytes without a second pack or copy.
        # For incoming states the final word is the received CRC; for outgoing
        # commands it is the old CRC until CommandWriter replaces that word.
        self.last_packed = packed
        # SDK excludes the final CRC word and interprets all preceding words
        # explicitly as little endian, on both supported CPU architectures.
        count = len(packed) // 4 - 1
        if self.platform == "Linux" and sys.byteorder == "little":
            return (ctypes.c_uint32 * count).from_buffer_copy(packed)
        return struct.unpack("<%dI" % count, packed[:-4])

    def _CRC__Crc32(self, data):
        if self.platform == "Linux" and isinstance(data, ctypes.Array):
            return self.crc_lib.crc32_core(data, len(data))
        return super()._CRC__Crc32(data)


class CommandWriter:
    """Cache unchanged q/PD messages; publisher.Write still runs every call.

    ``write_versioned`` additionally trusts its caller's immutable version:
    changing any target/PD value requires a different version or invalidate().
    It only publishes the already validated packet while that version matches.
    """

    def __init__(self, publisher, command=None, crc=None):
        if command is None:
            command = unitree_hg_msg_dds__LowCmd_()
            command.mode_pr = 0
        if crc is None:
            crc = FastCRC()
        self.command, self.crc, self.publisher = command, crc, publisher
        self._original_serialize = command.serialize
        self._serialized = {}
        self._signature = None
        self._version_key = None
        self.last_prepare_seconds = 0.
        self.last_write_seconds = 0.
        # Last fully prepared SDK CRC-layout packet, not DDS CDR serialization.
        # A custom CRC implementation without last_packed leaves this as None.
        self.last_packet = None
        self.last_write_attempted = False
        self.last_attempt_packet = None
        # Keep the original SDK IDL object/type. CycloneDDS DataWriter calls
        # this method through its normal write path, including DDS timestamps.
        command.serialize = self._serialize

    def invalidate(self):
        self._signature = None
        self._version_key = None
        self._serialized.clear()

    def _serialize(self, buffer=None, endianness=None, use_version_2=None):
        if buffer is not None:
            # A caller-supplied buffer has observable mutations; preserve them.
            return self._original_serialize(buffer=buffer, endianness=endianness,
                                            use_version_2=use_version_2)
        key = (endianness, use_version_2)
        if key not in self._serialized:
            self._serialized[key] = self._original_serialize(
                endianness=endianness, use_version_2=use_version_2)
        return self._serialized[key]

    def write(self, state, target, kp, kd):
        started = time.perf_counter()
        self.last_write_attempted, self.last_attempt_packet = False, None
        self.last_prepare_seconds = self.last_write_seconds = 0.
        # Even an unsuccessful ordinary write must revoke the version shortcut.
        self._version_key = None
        values = tuple(np.asarray(value) for value in (target, kp, kd))
        if any(value.shape != (29,) or value.dtype.kind not in "fiu" for value in values):
            raise ValueError("Expected exactly 29 numeric position/Kp/Kd values")
        signature = (int(state.mode_machine),) + tuple(
            (value.dtype.str, value.tobytes()) for value in values)
        if signature != self._signature:
            if any(not np.isfinite(value).all() for value in values):
                raise ValueError("Nonfinite position/Kp/Kd values")
            self.invalidate()
            self.command.mode_machine = int(state.mode_machine)
            for index in range(29):
                motor = self.command.motor_cmd[index]
                motor.mode, motor.q = 1, float(values[0][index])
                motor.dq, motor.tau = 0., 0.
                motor.kp, motor.kd = float(values[1][index]), float(values[2][index])
            self.command.crc = self.crc.Crc(self.command)
            packed = getattr(self.crc, "last_packed", None)
            if packed is not None and len(packed) != 1004:
                raise RuntimeError("Expected a 1004-byte SDK LowCmd CRC packet")
            packet = (packed[:-4] + struct.pack("<I", self.command.crc)
                      if packed is not None else None)
            # Commit the diagnostic snapshot only after complete preparation.
            # Unchanged writes reuse this same immutable bytes object.
            self.last_packet = packet
            self._signature = signature
        self.last_prepare_seconds = time.perf_counter() - started
        self._publish()

    def write_versioned(self, state, target, kp, kd, version):
        """Republish a validated version without inspecting its arrays again.

        The version identifies the complete q/Kp/Kd command, including damping.
        A changed machine mode always takes the validated preparation path.
        Calls to ordinary write() or invalidate() revoke this shortcut.
        """
        started = time.perf_counter()
        self.last_write_attempted, self.last_attempt_packet = False, None
        self.last_prepare_seconds = self.last_write_seconds = 0.
        key = (version, int(state.mode_machine))
        if key != self._version_key:
            self.write(state, target, kp, kd)
            self._version_key = key
            return
        self.last_prepare_seconds = time.perf_counter() - started
        self._publish()

    def _publish(self):
        started = time.perf_counter()
        self.last_write_attempted = True
        self.last_attempt_packet = self.last_packet
        try:
            if not self.publisher.Write(self.command):
                raise RuntimeError("LowCmd DDS write failed")
        finally:
            self.last_write_seconds = time.perf_counter() - started
