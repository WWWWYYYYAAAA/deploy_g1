"""Offline control-contract regressions. No DDS, network, or motor writes.

Run: python -E -m pytest -q deploy/test_controller.py
The two real-model tests skip when the requested ONNX file is unavailable.
"""

from __future__ import annotations

from dataclasses import replace
import multiprocessing as mp
from pathlib import Path
import struct
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cane_policy as policy_module
import g1_cane_controller as controller
from cane_policy import CanePolicy, ObservationHistory, compose_observation, projected_gravity_wxyz
from g1_cane_controller import (
    ControlCore, DOWN, L2, Mode, PolicyResult, RobotDDS, RobotState, UP,
)


@pytest.fixture
def contract():
    return controller.load_contract(Path(__file__).with_name("policy_contract.json"))


@pytest.fixture
def core(contract):
    return ControlCore(contract, init_seconds=1., state_timeout=.1, policy_timeout=.1)


def state(core, now, keys=0, q=None):
    return RobotState(
        core.default.copy() if q is None else np.array(q, dtype=np.float32),
        np.zeros(29, dtype=np.float32), np.array([1., 0., 0., 0.]),
        np.zeros(3), keys, (0., 0., 0.), now,
    )


def to_default(core):
    core.tick(0., state(core, 0.))  # Release the startup interlock.
    core.tick(.01, state(core, .01, L2 | UP))
    assert core.mode == Mode.DEFAULT


def to_policy(core):
    to_default(core)
    core.tick(1.02, state(core, 1.02))
    core.tick(1.03, state(core, 1.03, L2 | UP))
    assert core.mode == Mode.POLICY


def result(core, now, action=None, epoch=None):
    return PolicyResult(
        np.zeros(29, np.float32) if action is None else np.array(action, np.float32),
        now, core.epoch if epoch is None else epoch, .001, 1,
    )


def assert_damping(core, output):
    q, kp, kd = output
    assert core.mode == Mode.DAMPING
    np.testing.assert_array_equal(q, np.zeros(29))
    np.testing.assert_array_equal(kp, np.zeros(29))
    np.testing.assert_array_equal(kd, np.full(29, core.damping_kd))


def test_startup_held_buttons_cannot_move_and_up_requires_new_edge(core):
    for now in (0., .5, 1.5):
        assert_damping(core, core.tick(now, state(core, now, L2 | UP)))
    core.tick(2., state(core, 2.))
    core.tick(2.01, state(core, 2.01, L2 | UP))
    assert core.mode == Mode.DEFAULT
    epoch = core.epoch
    # Keeping the same chord held across initialization must not start policy.
    core.tick(4., state(core, 4., L2 | UP))
    assert core.mode == Mode.DEFAULT and core.epoch == epoch
    core.tick(4.01, state(core, 4.01))
    core.tick(4.02, state(core, 4.02, L2 | UP))
    assert core.mode == Mode.POLICY


def test_early_second_press_and_unreached_default_require_another_press(core):
    to_default(core)
    core.tick(.1, state(core, .1))
    core.tick(.2, state(core, .2, L2 | UP))
    assert core.mode == Mode.DEFAULT
    core.tick(1.1, state(core, 1.1, L2 | UP))
    assert core.mode == Mode.DEFAULT
    core.tick(1.2, state(core, 1.2))
    q = core.default.copy()
    q[3] += .3
    core.tick(1.21, state(core, 1.21, L2 | UP, q))
    assert core.mode == Mode.DEFAULT and "not reached" in core.reason
    core.tick(1.22, state(core, 1.22, L2 | UP))
    assert core.mode == Mode.DEFAULT
    core.tick(1.23, state(core, 1.23))
    core.tick(1.24, state(core, 1.24, L2 | UP))
    assert core.mode == Mode.POLICY


@pytest.mark.parametrize("starting_mode", (Mode.DAMPING, Mode.DEFAULT, Mode.POLICY))
def test_emergency_down_has_priority_over_up_in_every_mode(core, starting_mode):
    if starting_mode == Mode.DEFAULT:
        to_default(core)
    elif starting_mode == Mode.POLICY:
        to_policy(core)
    core.tick(2., state(core, 2.), result(core, 2.))
    assert core.mode == starting_mode
    output = core.tick(2.01, state(core, 2.01, L2 | UP | DOWN), result(core, 2.01))
    assert_damping(core, output)
    assert core.reason == "L2+Down"
    # Releasing Down alone leaves Up held; no implicit default transition.
    assert_damping(core, core.tick(2.02, state(core, 2.02, L2 | UP)))


def test_policy_up_requires_release_then_new_press_to_damp_and_reinitialize(core):
    to_policy(core)
    policy_epoch = core.epoch
    # The button that entered POLICY may remain held across several model steps.
    for now in (1.04, 1.06, 1.08):
        core.tick(now, state(core, now, L2 | UP), result(core, now))
        assert core.mode == Mode.POLICY and core.epoch == policy_epoch
    core.tick(1.09, state(core, 1.09), result(core, 1.09))
    late = result(core, 1.10, np.ones(29))
    assert_damping(core, core.tick(1.10, state(core, 1.10, L2 | UP), late))
    assert core.reason == "L2+Up" and core.epoch > policy_epoch
    assert_damping(core, core.tick(1.11, state(core, 1.11, L2 | UP), late))
    assert_damping(core, core.tick(1.12, state(core, 1.12), late))
    _, kp, _ = core.tick(1.13, state(core, 1.13, L2 | UP), late)
    assert core.mode == Mode.DEFAULT
    np.testing.assert_array_equal(kp, core.kp * 3.)


def test_sender_emergency_cannot_use_pre_stop_state_as_button_release(core):
    to_policy(core)
    before_stop = state(core, 1.04)
    core.tick(1.04, before_stop, result(core, 1.04))
    assert_damping(core, core.tick(1.05, before_stop, force_damping=True))
    # In-flight inference/receiver contention can leave this old unpressed
    # packet visible after the sender already saw the emergency Up press.
    assert_damping(core, core.tick(1.06, before_stop))
    assert_damping(core, core.tick(1.07, state(core, 1.07, L2 | UP)))
    assert_damping(core, core.tick(1.08, state(core, 1.08, L2 | UP)))
    assert_damping(core, core.tick(1.09, state(core, 1.09)))
    core.tick(1.10, state(core, 1.10, L2 | UP))
    assert core.mode == Mode.DEFAULT


def test_default_interpolates_from_entry_pose_with_three_times_pd(core):
    initial = core.default + np.linspace(-.2, .2, 29, dtype=np.float32)
    core.tick(0., state(core, 0., q=initial))
    q, kp, kd = core.tick(.01, state(core, .01, L2 | UP, initial))
    np.testing.assert_allclose(q, initial)
    np.testing.assert_allclose(kp, core.kp * 3.)
    np.testing.assert_allclose(kd, core.kd * 3.)
    # A changing measured pose must not change the interpolation's saved start.
    q, _, _ = core.tick(.51, state(core, .51, q=initial + .1))
    np.testing.assert_allclose(q, (initial + core.default) / 2., atol=1e-7)
    q, _, _ = core.tick(1.51, state(core, 1.51))
    np.testing.assert_allclose(q, core.default)


def test_policy_waist_command_zero_preserves_three_learned_motor_targets(core):
    command = controller.joystick_command((.5, .8, -.6))
    assert command[3] == 0.
    assert command[0] > 0 and command[1] < 0 and command[2] > 0
    to_policy(core)
    action = np.zeros(29, np.float32)
    action[12:15] = (.2, -.3, .4)
    before = action.copy()
    q, kp, kd = core.tick(1.04, state(core, 1.04), result(core, 1.04, action))
    np.testing.assert_allclose(q[12:15], core.default[12:15] + action[12:15] * core.scale[12:15])
    assert np.count_nonzero(q[12:15]) == 3
    np.testing.assert_allclose(kp, core.kp)
    np.testing.assert_allclose(kd, core.kd)
    np.testing.assert_array_equal(action, before)


def test_policy_only_clamps_training_waist_yaw_target_and_retains_raw_action(core):
    to_policy(core)
    action = np.zeros(29, np.float32)
    action[12:15] = (100., .3, -.4)
    output = result(core, 1.04, action)
    q, _, _ = core.tick(1.04, state(core, 1.04), output)
    assert q[12] == pytest.approx(core.waist_limits[1])
    np.testing.assert_allclose(q[13:15], core.default[13:15] + action[13:15] * core.scale[13:15])
    np.testing.assert_array_equal(output.actions, action)


def test_worker_stall_cannot_block_down_and_stale_result_triggers_damping(core, contract):
    to_policy(core)
    old = result(core, 1.04)
    core.tick(1.04, state(core, 1.04), old)
    # No new inference arrives; the state machine still prioritizes damping.
    assert_damping(core, core.tick(1.05, state(core, 1.05, L2 | DOWN), old))
    # Independently test the timeout with a live worker but frozen output.
    core = ControlCore(contract, init_seconds=1.)
    to_policy(core)
    old = result(core, 1.04)
    assert_damping(core, core.tick(1.15, state(core, 1.15), old))
    assert core.reason == "stale policy output"


@pytest.mark.parametrize("fault", ("worker", "state", "nonfinite", "future", "missing"))
def test_faults_force_damping(core, fault):
    to_policy(core)
    now = 1.04 if fault != "missing" else 1.15
    sensor = state(core, now)
    output = result(core, now)
    if fault == "state":
        sensor = replace(sensor, received=now - .11)
    elif fault == "nonfinite":
        output.actions[2] = np.nan
    elif fault == "future":
        output = replace(output, sampled=now + .01)
    elif fault == "missing":
        output = None
    assert_damping(core, core.tick(now, sensor, output, worker_ok=fault != "worker"))


def test_old_epoch_output_is_never_applied_after_policy_restart(core):
    to_policy(core)
    old = result(core, 1.04, np.ones(29))
    core.tick(1.04, state(core, 1.04, L2 | DOWN), old)
    core.tick(1.05, state(core, 1.05))
    core.tick(1.06, state(core, 1.06, L2 | UP))
    core.tick(2.07, state(core, 2.07))
    q, _, _ = core.tick(2.08, state(core, 2.08, L2 | UP), replace(old, sampled=2.08))
    assert core.mode == Mode.POLICY and core.epoch != old.epoch
    np.testing.assert_array_equal(q, core.default)
    assert_damping(core, core.tick(2.19, state(core, 2.19), replace(old, sampled=2.19)))
    assert core.reason == "no first policy output"


def test_remote_wire_layout_and_joystick_deadzone():
    remote = bytearray(40)
    struct.pack_into("<H", remote, 2, L2 | DOWN)
    for offset, value in ((4, .25), (20, .5), (8, -.75)):
        struct.pack_into("<f", remote, offset, value)
    keys, axes = controller.parse_remote(remote)
    assert keys == L2 | DOWN
    assert axes == (.25, .5, -.75)
    np.testing.assert_array_equal(controller.joystick_command((.07, -.08, 0)), np.zeros(4))
    with pytest.raises(ValueError):
        controller.parse_remote(bytes(39))


def test_position_packets_contain_zero_torque_zero_velocity_and_requested_pd():
    from command_transport import CommandWriter
    dds = RobotDDS.__new__(RobotDDS)
    sent = []
    dds.publisher = SimpleNamespace(Write=lambda command: sent.append(command) or True)
    dds.transport = CommandWriter(dds.publisher)
    q, kp, kd = np.arange(29) * .01, np.arange(29) + 10, np.arange(29) + 1
    dds.write(SimpleNamespace(mode_machine=5), q, kp, kd)
    command = sent[0]
    assert len(sent) == 1 and command.mode_pr == 0 and command.mode_machine == 5
    for index, motor in enumerate(command.motor_cmd[:29]):
        assert (motor.mode, motor.q, motor.dq, motor.tau, motor.kp, motor.kd) == (
            1, q[index], 0., 0., kp[index], kd[index],
        )


@pytest.fixture
def sdk_state_receiver():
    """Use the real IDL and CRC, bypassing RobotDDS's network constructor."""
    defaults = pytest.importorskip("unitree_sdk2py.idl.default")
    from unitree_sdk2py.utils.crc import CRC
    receiver = controller.StateDecoder()
    message = defaults.unitree_hg_msg_dds__LowState_()
    message.mode_machine, message.mode_pr, message.tick = 5, 0, 42
    message.imu_state.quaternion = [.9238795325, 0., .3826834324, 0.]
    message.imu_state.gyroscope = [.1, -.2, .3]
    # Different fields must not accidentally be used in place of quaternion/gyro.
    message.imu_state.rpy = [.8, .9, 1.]
    message.imu_state.accelerometer = [4., 5., 6.]
    for index, motor in enumerate(message.motor_state):
        motor.q, motor.dq = index * .01, index * -.02
    remote = bytearray(40)
    struct.pack_into("<H", remote, 2, L2 | UP)
    for offset, value in ((4, .25), (20, .5), (8, -.75)):
        struct.pack_into("<f", remote, offset, value)
    message.wireless_remote = list(remote)
    message.crc = receiver.crc.Crc(message)
    return receiver, message


def test_actual_sdk_lowstate_pelvis_imu_joint_fields_and_duplicate_tick(sdk_state_receiver, monkeypatch):
    receiver, message = sdk_state_receiver
    monkeypatch.setattr(controller.time, "monotonic", lambda: 123.)
    receiver.on_state(message)
    sensor = receiver.latest
    assert sensor is not None and sensor.received == 123.
    assert sensor.mode_machine == 5 and receiver.last_tick == 42 and receiver.bad_states == 0
    np.testing.assert_allclose(sensor.q, np.arange(29) * .01, atol=1e-7)
    np.testing.assert_allclose(sensor.dq, np.arange(29) * -.02, atol=1e-7)
    np.testing.assert_allclose(sensor.quaternion, message.imu_state.quaternion, atol=1e-7)
    np.testing.assert_allclose(sensor.gyro, [.1, -.2, .3], atol=1e-7)
    np.testing.assert_allclose(projected_gravity_wxyz(sensor.quaternion),
                               [2**-.5, 0., -(2**-.5)], atol=1e-7)
    assert sensor.keys == L2 | UP and sensor.axes == (.25, .5, -.75)
    # Duplicated state packets cannot make old sensors appear fresh.
    message.motor_state[0].q = 1.
    message.crc = receiver.crc.Crc(message)
    monkeypatch.setattr(controller.time, "monotonic", lambda: 124.)
    receiver.on_state(message)
    assert receiver.latest is sensor and sensor.received == 123.
    assert receiver.bad_states == 0


def test_older_and_repeated_ticks_preserve_latest_state_until_a_newer_packet(
    sdk_state_receiver, monkeypatch,
):
    receiver, message = sdk_state_receiver
    message.tick = 2000
    message.crc = receiver.crc.Crc(message)
    monkeypatch.setattr(controller.time, "monotonic", lambda: 10.)
    receiver.on_state(message)
    good = receiver.latest
    # A valid CRC does not make an older physical sample fresh. Neither its
    # pose nor its changed buttons may replace the last accepted packet.
    message.motor_state[12].q = -.9
    remote = bytearray(message.wireless_remote)
    struct.pack_into("<H", remote, 2, L2 | DOWN)
    message.wireless_remote = list(remote)
    for tick, now, outcome in ((1000, 10.02, 2), (2000, 10.04, 1)):
        message.tick = tick
        message.crc = receiver.crc.Crc(message)
        monkeypatch.setattr(controller.time, "monotonic", lambda: now)
        receiver.on_state(message)
        assert receiver.latest is good and receiver.last_tick == 2000
        assert good.received == 10. and good.keys == L2 | UP
        assert receiver.last_outcome == outcome
        assert receiver.bad_states == 1
        if outcome == 2:
            assert "Non-forward LowState tick" in receiver.last_error
            assert "current=1000 previous=2000" in receiver.last_error
    message.tick = 2001
    message.crc = receiver.crc.Crc(message)
    monkeypatch.setattr(controller.time, "monotonic", lambda: 10.06)
    receiver.on_state(message)
    assert receiver.latest is not good and receiver.last_tick == 2001
    assert receiver.latest.received == 10.06
    assert receiver.latest.keys == L2 | DOWN
    assert receiver.latest.q[12] == np.float32(-.9)
    assert receiver.last_outcome == 0 and receiver.bad_states == 1


def test_lowstate_uint32_tick_wrap_is_forward(sdk_state_receiver, monkeypatch):
    receiver, message = sdk_state_receiver
    for tick, now in ((0xffffffff, 10.), (0, 10.001), (1, 10.002)):
        message.tick = tick
        message.crc = receiver.crc.Crc(message)
        monkeypatch.setattr(controller.time, "monotonic", lambda: now)
        receiver.on_state(message)
        assert receiver.last_tick == tick and receiver.latest.received == now
        assert receiver.last_outcome == 0 and receiver.bad_states == 0


@pytest.mark.parametrize("first_tick,old_tick", (
    (2000, 2000 + 0x80000000),  # Exactly half range has no safe ordering.
    (0x70000000, 10),          # Large reverse jump, as after a reboot.
    (2000, 0),                # Typical counter reset.
    (0, 0xffffffff),          # Last sample before a completed wrap is old.
))
def test_reverse_or_ambiguous_ticks_expire_into_damping(
    sdk_state_receiver, monkeypatch, core, first_tick, old_tick,
):
    receiver, message = sdk_state_receiver
    # Keep the example SDK packet's UP chord from changing the state machine.
    message.wireless_remote = [0] * 40
    message.tick = first_tick
    message.crc = receiver.crc.Crc(message)
    monkeypatch.setattr(controller.time, "monotonic", lambda: 10.)
    receiver.on_state(message)
    good = receiver.latest
    to_policy(core)
    core.tick(10., good, result(core, 10.))
    assert core.mode == Mode.POLICY
    for now in (10.02, 10.06, 10.101):
        message.tick = old_tick
        message.crc = receiver.crc.Crc(message)
        monkeypatch.setattr(controller.time, "monotonic", lambda: now)
        receiver.on_state(message)
        assert receiver.latest is good and receiver.last_tick == first_tick
        assert receiver.last_outcome == 2
        assert "Non-forward LowState tick" in receiver.last_error
    assert receiver.bad_states == 3
    assert_damping(core, core.tick(10.101, receiver.latest, result(core, 10.101)))
    assert core.reason == "stale LowState"


@pytest.mark.parametrize("fault", ("crc", "machine", "pr", "quaternion", "q_nan", "gyro_inf"))
def test_actual_sdk_rejected_lowstates_do_not_refresh_last_good_state(sdk_state_receiver, fault):
    receiver, message = sdk_state_receiver
    receiver.on_state(message)
    good = receiver.latest
    message.tick += 1
    if fault == "machine":
        message.mode_machine = 4
    elif fault == "pr":
        message.mode_pr = 1
    elif fault == "quaternion":
        message.imu_state.quaternion = [0., 0., 0., 0.]
    elif fault == "q_nan":
        message.motor_state[4].q = float("nan")
    elif fault == "gyro_inf":
        message.imu_state.gyroscope[1] = float("inf")
    message.crc = receiver.crc.Crc(message)
    if fault == "crc":
        message.crc ^= 1
    receiver.on_state(message)
    assert receiver.latest is good
    assert receiver.last_tick == 42 and receiver.bad_states == 1


@pytest.mark.parametrize("checks,release_status,expected_released,expected_release_calls,error", (
    ([(-1, {})], 0, False, 0, "CheckMode"),
    ([(0, {"name": "sport"}), (-1, {})], 0, True, 1, "CheckMode"),
    ([(0, {"name": "sport"})], -1, False, 1, "ReleaseMode"),
    ([(0, {"name": ""})], 0, True, 0, None),
    ([(0, {"name": "sport"}), (0, {"name": ""})], 0, True, 1, None),
    ([(0, {"name": "sport"})] * 5, 0, True, 5, "five release attempts"),
))
def test_motion_release_lifecycle_tracks_success_before_later_failure(
    monkeypatch, checks, release_status, expected_released, expected_release_calls, error,
):
    sdk_module = pytest.importorskip("unitree_sdk2py.comm.motion_switcher.motion_switcher_client")
    remaining = iter(checks)
    calls = SimpleNamespace(releases=0, initialized=False, timeout=None)

    class MockMotionSwitcher:
        def SetTimeout(self, timeout):
            calls.timeout = timeout

        def Init(self):
            calls.initialized = True

        def CheckMode(self):
            return next(remaining)

        def ReleaseMode(self):
            calls.releases += 1
            return release_status, None

    monkeypatch.setattr(sdk_module, "MotionSwitcherClient", MockMotionSwitcher)
    monkeypatch.setattr(controller.time, "sleep", lambda duration: None)
    receiver = RobotDDS.__new__(RobotDDS)
    receiver.released = False
    if error:
        with pytest.raises(RuntimeError, match=error):
            receiver.release_motion()
    else:
        receiver.release_motion()
    assert receiver.released is expected_released
    assert calls.releases == expected_release_calls
    assert calls.initialized and calls.timeout == 2.


def test_receiver_shared_state_preserves_order_timestamps_and_button_priority(core):
    shared = controller.SharedRobotState(mp.get_context("spawn"))
    assert shared.read(None) is None
    original = state(core, 10., L2 | DOWN, np.arange(29) * .01)
    original = replace(original, dq=np.arange(29, dtype=np.float32),
                       gyro=np.array([1., 2., 3.]), axes=(.1, .2, .3))
    shared.publish(original)
    restored = shared.read(None)
    for field in ("q", "dq", "quaternion", "gyro"):
        np.testing.assert_array_equal(getattr(restored, field), getattr(original, field))
    assert restored.keys == L2 | DOWN and restored.axes == original.axes
    assert restored.received == 10. and restored.mode_machine == 5
    # Reading the same packet cannot refresh the watchdog or copy it again.
    assert shared.read(restored) is restored
    assert shared.received_count.value == 1
    to_policy(core)
    assert_damping(core, core.tick(10.001, restored, result(core, 10.)))
    assert core.reason == "L2+Down"
    shared.errors.close()


def test_stalled_receiver_lock_cannot_block_sender_and_old_state_expires(core):
    shared = controller.SharedRobotState(mp.get_context("spawn"))
    shared.publish(state(core, 2.))
    previous = shared.read(None)
    acquired, release = threading.Event(), threading.Event()

    def holder():
        with shared.data.get_lock():
            acquired.set()
            release.wait(2.)

    thread = threading.Thread(target=holder)
    thread.start()
    assert acquired.wait(1.)
    started = time.monotonic()
    try:
        assert shared.read(previous) is previous
        assert time.monotonic() - started < .1
        to_policy(core)
        assert_damping(core, core.tick(2.11, previous, result(core, 2.11)))
        assert core.reason == "stale LowState"
    finally:
        release.set()
        thread.join(2.)
        shared.errors.close()


def test_history_backfill_chronology_reset_and_observation_offsets():
    history = ObservationHistory()
    frame = compose_observation(np.arange(3), np.arange(3) + 3, np.arange(4) + 6,
                                np.arange(29) + 10, np.arange(29) + 39,
                                np.arange(29) + 68, np.zeros(29))
    np.testing.assert_array_equal(frame, np.arange(97))
    np.testing.assert_array_equal(history.append(frame).reshape(12, 97), np.tile(frame, (12, 1)))
    newer = frame + 100
    obs = history.append(newer).reshape(12, 97)
    np.testing.assert_array_equal(obs[:-1], np.tile(frame, (11, 1)))
    np.testing.assert_array_equal(obs[-1], newer)
    history.reset()
    np.testing.assert_array_equal(history.append(newer).reshape(12, 97), np.tile(newer, (12, 1)))
    np.testing.assert_allclose(projected_gravity_wxyz([1., 0., 0., 0.]), [0., 0., -1.])
    np.testing.assert_allclose(projected_gravity_wxyz([2**-.5, 2**-.5, 0., 0.]), [0., -1., 0.], atol=1e-6)


def test_loop_rates_use_elapsed_time_and_distinguish_idle_worker_from_model_calls():
    meter = controller.LoopRateMeter(10., send_count=200, worker_count=80, model_count=10)
    assert meter.sample(10.5, 450, 105, 10) is None
    # Initialization/damping still run the inference loop, without model calls.
    assert meter.sample(11., 700, 130, 10) == (500., 50., 0.)
    # Use actual elapsed time instead of assuming every report is exactly 1 s.
    assert meter.sample(12.25, 1325, 190, 70) == (500., 48., 48.)
    # A stalled worker must visibly report zero while sending continues.
    assert meter.sample(13.25, 1825, 190, 70) == (500., 0., 0.)


@pytest.fixture
def actual_policy():
    if not controller.MODEL.is_file():
        pytest.skip("Requested model is not present on this computer")
    pytest.importorskip("onnxruntime")
    return CanePolicy(controller.MODEL)


def test_real_model_cache_feedback_extraction_reset_and_four_threads(actual_policy, tmp_path):
    policy = actual_policy
    options = policy.session.get_session_options()
    assert options.intra_op_num_threads == 4 and options.inter_op_num_threads == 1
    assert options.execution_mode.name == "ORT_SEQUENTIAL"
    observation = np.zeros((1, 1164), np.float32)
    policy.infer(observation)
    first = policy.snapshot()
    assert policy.steps == 1
    assert np.count_nonzero(first["cache"][:, :-1]) == 0
    assert np.count_nonzero(first["cache"][:, -1]) > 0
    policy.infer(observation)
    np.testing.assert_array_equal(policy.cache[:, :-1], first["cache"][:, 1:])
    assert np.count_nonzero(policy.h_in) and np.count_nonzero(policy.height_in)
    path = policy.save_snapshot(tmp_path / "state.npz", observation_history=observation)
    with np.load(path, allow_pickle=False) as saved:
        for key in ("cache", "h_in", "height_in"):
            np.testing.assert_array_equal(saved[key], getattr(policy, key))
        assert saved["policy_steps"] == 2
        assert str(saved["model_sha256"]) == policy.model_sha256
    policy.reset()
    assert policy.steps == 0
    for key in ("cache", "h_in", "height_in"):
        assert np.count_nonzero(getattr(policy, key)) == 0
    assert np.count_nonzero(first["cache"]) > 0  # Snapshot remains independent.


def test_invalid_model_output_does_not_commit_partial_recurrent_state(actual_policy):
    policy = actual_policy
    policy.infer(np.zeros((1, 1164), np.float32))
    original = policy.snapshot()
    outputs = [np.ones(shape, np.float32) for shape in policy_module.OUTPUT_SHAPES.values()]
    outputs[-1][0, 0] = np.nan
    policy.session = SimpleNamespace(run=lambda *args: outputs)
    with pytest.raises(ValueError, match="height_out"):
        policy.infer(np.zeros((1, 1164), np.float32))
    assert policy.steps == 1
    for key in ("cache", "h_in", "height_in"):
        np.testing.assert_array_equal(getattr(policy, key), original[key])
