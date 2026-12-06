"""Version 1 binary envelopes around original SDK CRC-packed G1 packets.

This module uses only the standard library, and never initializes DDS.
Packets are SDK little-endian CRC layouts, not CDR/network captures.
"""
import json
import struct

STATE_HEADER = struct.Struct("<dB")
SEND_HEADER = struct.Struct("<ddQQQBBBB7dQ")
STATE_OUTCOMES = {0: "accepted", 1: "duplicate_tick", 2: "rejected"}
SEND_FIELDS = (
    "write_started", "write_finished", "command_sequence", "epoch", "generation",
    "mode", "success", "simulated", "write_attempted", "state_received",
    "command_sampled", "command_produced", "work_seconds", "prepare_seconds",
    "write_seconds", "wake_lateness", "missed_slots",
)
RUNTIME_LOG_SCHEMA = {
    "version": 1,
    "state": {"header": "<dB", "fields": ["received", "outcome"],
              "outcomes": STATE_OUTCOMES, "packet": "SDK CRC-packed LowState, 2092 bytes"},
    "send": {"header": "<ddQQQBBBB7dQ", "fields": SEND_FIELDS,
             "packet": "SDK CRC-packed LowCmd, 1004 bytes; absent if preparation failed or simulated"},
    "time_units": "seconds on local monotonic clock; record timestamps use monotonic nanoseconds",
    "actual_send_definition": "send.success and not send.simulated; SDK Write return, not hardware acknowledgement",
    "event_and_rates": "UTF-8 JSON, no pickle",
}


def encode_state_record(packet, received, outcome):
    if len(packet) != 2092 or outcome not in STATE_OUTCOMES:
        raise ValueError("Invalid LowState logging packet/outcome")
    return STATE_HEADER.pack(received, outcome) + packet


def decode_state_record(payload):
    if len(payload) != STATE_HEADER.size + 2092:
        raise ValueError("Invalid state log length")
    received, outcome = STATE_HEADER.unpack_from(payload)
    if outcome not in STATE_OUTCOMES:
        raise ValueError("Invalid state log outcome")
    return {"received": received, "outcome": outcome,
            "outcome_name": STATE_OUTCOMES[outcome], "packet": payload[STATE_HEADER.size:]}


def encode_send_record(packet, *, write_started, write_finished, command_sequence,
                       epoch, generation, mode, success, simulated, state_received,
                       command_sampled, command_produced, work_seconds, prepare_seconds,
                       write_seconds, wake_lateness, missed_slots, write_attempted=True):
    packet = packet or b""
    if len(packet) not in (0, 1004):
        raise ValueError("Invalid LowCmd logging packet")
    return SEND_HEADER.pack(
        write_started, write_finished, command_sequence, epoch, generation,
        int(mode), bool(success), bool(simulated), bool(write_attempted), state_received, command_sampled,
        command_produced, work_seconds, prepare_seconds, write_seconds,
        wake_lateness, missed_slots,
    ) + packet


def decode_send_record(payload):
    if len(payload) not in (SEND_HEADER.size, SEND_HEADER.size + 1004):
        raise ValueError("Invalid send log length")
    result = dict(zip(SEND_FIELDS, SEND_HEADER.unpack_from(payload)))
    if any(result[key] not in (0, 1) for key in ("success", "simulated", "write_attempted")):
        raise ValueError("Invalid send log flags")
    result["success"], result["simulated"] = bool(result["success"]), bool(result["simulated"])
    result["write_attempted"] = bool(result["write_attempted"])
    result["packet"] = payload[SEND_HEADER.size:] or None
    return result


def json_payload(values):
    return json.dumps(values, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def record_log_error(client, message):
    """Diagnostics must never mask a transport fault or interrupt shutdown."""
    if client is not None:
        try:
            client.record_error(message)
        except Exception:
            pass


def log_json(client, kind, values):
    if client is None:
        return
    try:
        client.emit(kind, json_payload(values))
    except Exception as error:
        record_log_error(client, "%s logging failed: %s" % (kind, error))
