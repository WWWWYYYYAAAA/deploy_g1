"""Offline input-diagnostic regressions: no DDS participant or robot traffic."""
import json
import signal
import struct
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import diagnose_inputs as diagnose
import g1_cane_controller as controller
from command_transport import FastCRC
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_


def message(tick=1, axes=(.3, .5, -.4), keys=controller.L2 | controller.UP):
    value = unitree_hg_msg_dds__LowState_()
    value.mode_machine, value.mode_pr, value.tick = 5, 0, tick
    value.imu_state.quaternion = [1., 0., 0., 0.]
    value.imu_state.gyroscope = [.1, -.2, .3]
    for index, motor in enumerate(value.motor_state[:29]):
        motor.q, motor.dq = index*.01, index*-.02
    remote = bytearray(40)
    struct.pack_into('<H', remote, 2, keys)
    for offset, axis in zip((4, 20, 8), axes):
        struct.pack_into('<f', remote, offset, axis)
    value.wireless_remote = list(remote)
    value.crc = FastCRC().Crc(value)
    return value


def test_real_decoder_pairing_duplicates_rejection_and_shutdown(monkeypatch):
    clock = SimpleNamespace(now=10.)
    monkeypatch.setattr(diagnose.time, 'monotonic', lambda: clock.now)
    receiver = diagnose.InputReceiver()
    receiver.on_state(message(tick=51))
    first, stats = receiver.snapshot()
    assert (first.tick, first.sequence, first.state.received) == (51, 1, 10.)
    np.testing.assert_allclose(first.state.q, np.arange(29)*.01)
    np.testing.assert_allclose(first.state.axes, (.3, .5, -.4))
    clock.now = 10.5
    receiver.on_state(message(tick=51))
    repeated, stats = receiver.snapshot()
    assert repeated is first and stats['duplicate_ticks'] == 1
    broken = message(tick=52)
    broken.crc ^= 1
    receiver.on_state(broken)
    assert receiver.snapshot()[0] is first
    assert receiver.snapshot()[1]['rejected_states'] == 1
    receiver.on_state(message(tick=53))
    latest, stats = receiver.snapshot()
    assert (latest.tick, latest.sequence, latest.state.received) == (53, 2, 10.5)
    receiver.freeze()
    receiver.on_state(message(tick=54))
    assert receiver.snapshot()[0] is latest
    assert receiver.snapshot()[1] == stats


def test_recording_preserves_missing_stale_and_repeated_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose.time, 'monotonic', lambda: 10.)
    receiver = diagnose.InputReceiver()
    recording = diagnose.InputRecording(9.98, limits=(.3, .2, .3))
    recording.append(9.98, None)
    receiver.on_state(message())
    packet, stats = receiver.snapshot()
    first = recording.append(10., packet)
    repeated = recording.append(10.02, packet)
    stale = recording.append(10.2, packet)
    np.testing.assert_allclose(first['command'], (.3*(.5-.08)/.92, -.2*(.3-.08)/.92,
                                                  .3*(.4-.08)/.92, 0.), atol=1e-7)
    np.testing.assert_allclose(first['gravity'], (0., 0., -1.))
    assert first['new_tick'] and first['fresh']
    assert repeated['fresh'] and not repeated['new_tick']
    assert not stale['fresh'] and stale['state_age'] == pytest.approx(.2)
    assert 'STALE' in diagnose.format_status(stale, stats)
    assert 'lx,ly,rx' in diagnose.format_status(first, stats)
    path = tmp_path / 'inputs.npz'
    summary_path = diagnose.save_recording(recording, path, stats, .22, 'signal', {})
    with np.load(path, allow_pickle=False) as arrays:
        assert arrays['q'].shape == (4, 29)
        assert arrays['command'].shape == (4, 4)
        assert arrays['quat'].shape == (4, 4)
        assert arrays['present'].tolist() == [False, True, True, True]
        assert arrays['fresh'].tolist() == [False, True, True, False]
        assert arrays['new_tick'].tolist() == [False, True, False, False]
        assert np.isnan(arrays['q'][0]).all()
        assert arrays['tick'].tolist() == [-1, 1, 1, 1]
        assert arrays['keys'][1] == controller.L2 | controller.UP
        np.testing.assert_array_equal(arrays['command'][1:], np.tile(first['command'], (3, 1)))
    summary = json.loads(summary_path.read_text())
    assert summary['read_only'] and summary['sends_commands'] is False
    assert summary['fresh_samples'] == 2 and summary['stale_samples'] == 1
    assert summary['missing_samples'] == 1 and summary['new_tick_samples'] == 1
    assert summary['command_limits'] == [.3, .2, .3]


def test_empty_recording_is_loadable_and_summary_has_no_nonfinite_json(tmp_path):
    receiver = diagnose.InputReceiver()
    recording = diagnose.InputRecording(0.)
    path = tmp_path / 'empty.npz'
    summary = diagnose.save_recording(recording, path, receiver.snapshot()[1], 0., 'error', {}, 'No state')
    with np.load(path, allow_pickle=False) as arrays:
        assert arrays['q'].shape == (0, 29)
        assert arrays['quat'].shape == (0, 4)
        assert arrays['tick'].shape == (0,)
    result = json.loads(summary.read_text(), parse_constant=lambda value: pytest.fail(value))
    assert result['max_abs_dq'] is None and result['axes_min'] is None


def test_capture_uses_50hz_samples_and_stops_on_signal(monkeypatch):
    clock = SimpleNamespace(now=5., waits=0)
    monkeypatch.setattr(diagnose.time, 'monotonic', lambda: clock.now)
    receiver = diagnose.InputReceiver()
    receiver.on_state(message())
    recording = diagnose.InputRecording(5.)

    class Stop:
        def is_set(self):
            return clock.waits >= 3

        def wait(self, duration):
            clock.now += duration
            clock.waits += 1

    logs = []
    reason = diagnose.capture(receiver, recording, 10., Stop(), log=logs.append)
    assert reason == 'signal'
    np.testing.assert_allclose(recording.arrays()['elapsed'], (0., .02, .04), atol=1e-12)
    assert len(logs) == 1


def test_cli_creates_only_lowstate_subscriber_and_saves_on_sigterm(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=10., waits=0)
    monkeypatch.setattr(diagnose.time, 'monotonic', lambda: clock.now)
    monkeypatch.setattr(diagnose, 'environment_metadata', lambda value: {'git_commit': None})
    calls, handlers = [], {}

    def install_handler(number, handler):
        previous = handlers.get(number, signal.SIG_DFL)
        handlers[number] = handler
        return previous

    monkeypatch.setattr(diagnose.signal, 'signal', install_handler)

    class Stop:
        stopped = False

        def set(self):
            self.stopped = True

        def is_set(self):
            return self.stopped

        def wait(self, duration):
            clock.now += duration
            clock.waits += 1
            if clock.waits == 3:
                handlers[signal.SIGTERM](signal.SIGTERM, None)

    monkeypatch.setattr(diagnose.threading, 'Event', Stop)
    fake_channel = ModuleType('unitree_sdk2py.core.channel')
    fake_channel.ChannelFactoryInitialize = lambda domain, interface: calls.append(('init', domain, interface))

    class Subscriber:
        def __init__(self, topic, data_type):
            calls.append(('subscriber', topic, data_type.__name__))

        def Init(self, callback, queue_length):
            calls.append(('subscribe', queue_length))
            self.callback = callback
            callback(message())

        def Close(self):
            calls.append(('close',))
            self.callback(message(tick=2))  # Late SDK callback must be ignored after freeze.

    fake_channel.ChannelSubscriber = Subscriber
    # Any accidental publisher/factory command import would fail: this fake API
    # exposes only initialization and LowState subscription, with no real DDS.
    monkeypatch.setitem(sys.modules, 'unitree_sdk2py.core.channel', fake_channel)
    output = tmp_path / 'capture'
    assert diagnose.main(['enp3s0', '--duration', '10', '--output', str(output)]) == 0
    assert calls == [('init', 0, 'enp3s0'), ('subscriber', 'rt/lowstate', 'LowState_'),
                     ('subscribe', 0), ('close',)]
    summary = json.loads(output.with_suffix('.json').read_text())
    assert summary['stop_reason'] == 'signal' and summary['sample_count'] == 3
    assert summary['receiver']['accepted_states'] == 1
    assert handlers[signal.SIGTERM] == signal.SIG_DFL
    assert handlers[signal.SIGINT] == signal.SIG_DFL


def test_provenance_handles_missing_git_and_does_not_hash_model_by_default(monkeypatch):
    def missing_git(*args, **kwargs):
        assert args[0][:3] == ['git', '-C', str(diagnose.HERE)]
        raise FileNotFoundError('git')

    hashed = []
    monkeypatch.setattr(diagnose.subprocess, 'run', missing_git)
    monkeypatch.setattr(diagnose, '_sha256', lambda path: hashed.append(path) or 'digest')
    result = diagnose.environment_metadata()
    assert result['git_commit'] is None and result['model_sha256'] is None
    assert result['contract_sha256'] == 'digest'
    assert hashed == [diagnose.HERE / 'policy_contract.json']
    assert result['python'] and result['architecture']
    diagnose.environment_metadata(True)
    assert hashed[-1] == diagnose.MODEL
