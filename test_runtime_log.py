"""Log the actual SDK attempt; failed diagnostics cannot affect robot control."""
from types import SimpleNamespace

import numpy as np
import pytest

import g1_cane_controller as controller
from command_transport import CommandWriter
from control_runtime import CommandSnapshot
from raw_sdk_log import decode_lowcmd_packet, decode_lowstate_packet
from runtime_log import decode_send_record, decode_state_record, log_json
from test_controller import sdk_state_receiver


class Client:
    def __init__(self, fail=False):
        self.records, self.errors, self.fail = [], [], fail

    def emit(self, kind, payload, timestamp_ns=None):
        if self.fail:
            raise RuntimeError("logger emit broke")
        self.records.append((kind, payload, timestamp_ns))
        return True

    def record_error(self, message):
        if self.fail:
            raise RuntimeError("logger error channel broke")
        self.errors.append(message)


def frame(sequence=5, value=.2):
    return CommandSnapshot(np.full(29, value, np.float32), np.full(29, 40., np.float32),
                           np.full(29, 2., np.float32), sequence=sequence,
                           mode=controller.Mode.POLICY, epoch=2, generation=1,
                           sampled=10., produced=10.003)


def scheduler():
    return SimpleNamespace(lateness=.0001, missed=3)


def test_each_sdk_write_is_logged_with_identical_complete_replay_packet():
    calls = []
    publisher = SimpleNamespace(Write=lambda command: calls.append(command.crc) or True)
    robot = SimpleNamespace(transport=CommandWriter(publisher))
    status = SimpleNamespace(mode_machine=5, received=10.)
    client, target = Client(), frame()
    for _ in range(10):
        controller.publish_frame(robot, status, target, client, scheduler(), .0002)
    assert len(calls) == len(client.records) == 10
    packets = []
    for kind, payload, stamp in client.records:
        data = decode_send_record(payload)
        assert kind == "send" and data["success"] and data["write_attempted"]
        assert not data["simulated"]
        assert (data["command_sequence"], data["epoch"], data["generation"]) == (5, 2, 1)
        assert data["write_started"] <= data["write_finished"]
        assert stamp == int(data["write_finished"] * 1e9)
        assert data["state_received"] == 10. and data["missed_slots"] == 3
        decoded = decode_lowcmd_packet(data["packet"])
        for motor in decoded["motor_cmd"][:29]:
            assert motor["q"] == pytest.approx(.2)
            assert (motor["kp"], motor["kd"], motor["dq"], motor["tau"]) == (40., 2., 0., 0.)
        packets.append(data["packet"])
    assert all(packet == packets[0] for packet in packets)


def test_failed_preparation_has_no_old_packet_but_failed_dds_attempt_has_current_packet():
    okay = [True]
    robot = SimpleNamespace(transport=CommandWriter(SimpleNamespace(Write=lambda _: okay[0])))
    status, client = SimpleNamespace(mode_machine=5, received=10.), Client()
    controller.publish_frame(robot, status, frame(), client, scheduler())
    with pytest.raises(ValueError, match="Nonfinite"):
        controller.publish_frame(robot, status, frame(6, float("nan")), client, scheduler())
    failed = decode_send_record(client.records[-1][1])
    assert not failed["success"] and not failed["write_attempted"]
    assert failed["packet"] is None
    assert failed["prepare_seconds"] == failed["write_seconds"] == 0.
    okay[0] = False
    with pytest.raises(RuntimeError, match="LowCmd DDS write failed"):
        controller.publish_frame(robot, status, frame(7, .4), client, scheduler())
    failed = decode_send_record(client.records[-1][1])
    assert failed["write_attempted"] and not failed["success"]
    assert decode_lowcmd_packet(failed["packet"])["motor_cmd"][0]["q"] == pytest.approx(.4)


def test_broken_log_emit_and_error_reporting_preserve_original_dds_failure():
    robot = SimpleNamespace(transport=CommandWriter(SimpleNamespace(Write=lambda _: False)))
    status = SimpleNamespace(mode_machine=5, received=10.)
    with pytest.raises(RuntimeError, match="LowCmd DDS write failed"):
        controller.publish_frame(robot, status, frame(), Client(fail=True), scheduler())
    log_json(Client(fail=True), "event", {"message": "exiting safely"})


def test_dry_run_records_cannot_be_counted_as_sdk_writes():
    client = Client()
    controller.publish_frame(None, SimpleNamespace(received=10.), frame(), client, scheduler())
    data = decode_send_record(client.records[0][1])
    assert data["simulated"] and not data["success"] and not data["write_attempted"]
    assert data["packet"] is None


def test_forced_receiver_shutdown_marks_log_incomplete():
    calls, client = [], Client()
    robot = controller.RobotDDS.__new__(controller.RobotDDS)
    robot.receiver = SimpleNamespace(stop=SimpleNamespace(set=lambda: calls.append("stop")))
    robot.receiver_process = SimpleNamespace(
        join=lambda _: calls.append("join"), is_alive=lambda: True,
        terminate=lambda: calls.append("terminate"))
    robot.receiver_log_client = client
    robot.publisher = SimpleNamespace(Close=lambda: calls.append("close"))
    robot.close()
    assert calls == ["stop", "join", "terminate", "join", "close"]
    assert len(client.errors) == 1 and "tail records" in client.errors[0]


def test_receiver_logs_full_accepted_duplicate_and_crc_rejected_packets(sdk_state_receiver):
    _, message = sdk_state_receiver
    receiver, client = controller.StateDecoder(record_packets=True), Client()
    receiver.on_state(message)
    controller.record_received_state(client, receiver)
    assert receiver.last_outcome == 0
    message.motor_state[34].tau_est = 17.
    message.crc = receiver.crc.Crc(message)
    receiver.on_state(message)  # Same tick: not a fresh control state, but log it.
    controller.record_received_state(client, receiver)
    assert receiver.last_outcome == 1
    message.tick += 1
    receiver.on_state(message)  # Deliberately retain CRC from the preceding tick.
    controller.record_received_state(client, receiver)
    assert receiver.last_outcome == 2
    records = [decode_state_record(payload) for kind, payload, _ in client.records if kind == "state"]
    assert [item["outcome"] for item in records] == [0, 1, 2]
    assert decode_lowstate_packet(records[1]["packet"])["motor_state"][34]["tau_est"] == 17.
    assert decode_lowstate_packet(records[2]["packet"])["tick"] == message.tick
    assert any(kind == "state_rejected" for kind, _, _ in client.records)
    previous = receiver.latest
    controller.record_received_state(Client(fail=True), receiver)
    assert receiver.latest is previous


@pytest.mark.parametrize("decoder", (decode_state_record, decode_send_record))
def test_truncated_runtime_record_rejected(decoder):
    with pytest.raises(ValueError):
        decoder(b"partial")
