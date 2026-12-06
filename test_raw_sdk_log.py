"""Complete SDK CRC-layout decoding checks without DDS or robot access."""

import dataclasses
import json
from pathlib import Path
import random
import struct
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dds_runtime import configure_native_dds

configure_native_dds()
sys.path.insert(0, str(HERE / "vendor" / "unitree_sdk2_python"))
from unitree_sdk2py.idl.default import (
    unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_,
)
from unitree_sdk2py.utils.crc import CRC
from command_transport import FastCRC
from raw_sdk_log import (
    LOWCMD_SIZE, LOWSTATE_SIZE, PACKET_SCHEMAS,
    decode_lowcmd_packet, decode_lowstate_packet,
)
from test_command_transport import randomize


def assert_all_fields(decoded, original):
    if dataclasses.is_dataclass(original):
        assert set(decoded) == {field.name for field in dataclasses.fields(original)}
        for field in dataclasses.fields(original):
            assert_all_fields(decoded[field.name], getattr(original, field.name))
    elif isinstance(original, list):
        assert len(decoded) == len(original)
        for actual, expected in zip(decoded, original):
            assert_all_fields(actual, expected)
    elif isinstance(original, float):
        assert decoded == struct.unpack("<f", struct.pack("<f", original))[0]
    else:
        assert decoded == original


def assign_decoded(message, decoded):
    for field in dataclasses.fields(message):
        original, value = getattr(message, field.name), decoded[field.name]
        if dataclasses.is_dataclass(original):
            assign_decoded(original, value)
        elif isinstance(original, list) and original and dataclasses.is_dataclass(original[0]):
            for child, item in zip(original, value):
                assign_decoded(child, item)
        else:
            setattr(message, field.name, value)


@pytest.mark.parametrize("factory,decoder,size", (
    (unitree_hg_msg_dds__LowCmd_, decode_lowcmd_packet, 1004),
    (unitree_hg_msg_dds__LowState_, decode_lowstate_packet, 2092),
))
def test_complete_randomized_packets_roundtrip_all_fields_and_crc(factory, decoder, size):
    fast, reference, rng = FastCRC(), CRC(), random.Random(2092)
    for _ in range(25):
        message = factory()
        randomize(message, rng)
        message.crc = reference.Crc(message)
        assert fast.Crc(message) == message.crc
        packet = fast.last_packed
        assert len(packet) == size
        decoded = decoder(packet)
        assert_all_fields(decoded, message)
        reconstructed = factory()
        assign_decoded(reconstructed, decoded)
        assert fast.Crc(reconstructed) == reconstructed.crc
        assert fast.last_packed == packet


def check_schema_fields(schema, decoded, packet, base=0):
    formats = {"uint8": "B", "uint32": "I", "int16": "h", "float32": "f"}
    assert set(schema["fields"]) == set(decoded)
    for name, field in schema["fields"].items():
        offset = base + field["offset"]
        if "fields" in field:
            if "stride" in field:
                assert len(decoded[name]) == field["count"]
                for index, record in enumerate(decoded[name]):
                    check_schema_fields(field, record, packet, offset + index * field["stride"])
            else:
                check_schema_fields(field, decoded[name], packet, offset)
        else:
            values = struct.unpack_from("<{}{}".format(field["count"], formats[field["type"]]), packet, offset)
            expected = values[0] if field["count"] == 1 else list(values)
            assert decoded[name] == expected


@pytest.mark.parametrize("name,factory,decoder", (
    ("LowCmd", unitree_hg_msg_dds__LowCmd_, decode_lowcmd_packet),
    ("LowState", unitree_hg_msg_dds__LowState_, decode_lowstate_packet),
))
def test_public_schema_offsets_match_each_decoded_field(name, factory, decoder):
    crc, message = FastCRC(), factory()
    randomize(message, random.Random(1004))
    crc.Crc(message)
    packet = crc.last_packed
    schema = PACKET_SCHEMAS[name]
    assert schema["size"] == len(packet) == struct.calcsize(schema["struct_format"])
    check_schema_fields(schema, decoder(packet), packet)
    assert json.loads(json.dumps(schema)) == schema


@pytest.mark.parametrize("decoder,size", ((decode_lowcmd_packet, LOWCMD_SIZE),
                                         (decode_lowstate_packet, LOWSTATE_SIZE)))
def test_decoder_rejects_wrong_lengths_noncontiguous_buffers_and_nonbytes(decoder, size):
    for bad in (b"", bytes(size - 1), bytes(size + 1), memoryview(bytes(size * 2))[::2], "text"):
        with pytest.raises(ValueError, match="bytes"):
            decoder(bad)
    assert decoder(bytearray(size)) == decoder(memoryview(bytes(size)))


def test_decoding_does_not_hide_received_bad_crc():
    packet = bytearray(LOWSTATE_SIZE)
    struct.pack_into("<I", packet, LOWSTATE_SIZE - 4, 0x87654321)
    assert decode_lowstate_packet(packet)["crc"] == 0x87654321


def test_decoder_module_imports_without_numpy_sdk_or_site_packages():
    script = """
import importlib.util
import sys
spec = importlib.util.spec_from_file_location('raw_sdk_log', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert len(module.decode_lowstate_packet(bytes(2092))['motor_state']) == 35
assert len(module.decode_lowcmd_packet(bytes(1004))['motor_cmd']) == 35
assert 'numpy' not in sys.modules
assert not any(name.startswith(('unitree_sdk2py', 'cyclonedds')) for name in sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", script, str(HERE / "raw_sdk_log.py")], check=True)
