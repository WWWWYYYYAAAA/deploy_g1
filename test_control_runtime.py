"""Offline regressions for 50 Hz command generation and the 500 Hz sender.

No DDS participant is created and no robot command is transmitted.
"""
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import cane_policy
import control_runtime as runtime
import g1_cane_controller as controller
from control_runtime import CommandGuard, SharedCommands
from g1_cane_controller import DOWN, L2, Mode, RobotState, UP


@pytest.fixture
def commands():
    value = SharedCommands(mp.get_context("spawn"))
    yield value
    value.errors.close()


@pytest.fixture
def contract():
    return controller.load_contract(Path(__file__).with_name("policy_contract.json"))


def status(now=10., keys=0):
    return SimpleNamespace(keys=keys, received=now, mode_machine=5)


def publish(commands, now=10., value=.1, mode=Mode.POLICY, generation=None,
            entry_up_count=-1):
    if generation is None:
        generation = commands.emergency_generation.value
    commands.publish(
        np.full(29, value, np.float32), np.full(29, 40., np.float32),
        np.full(29, 2., np.float32), mode=mode, epoch=2,
        generation=generation, sampled=now, produced=now,
        model_count=7, infer_seconds=.001,
        entry_up_count=entry_up_count,
    )
    return commands.read(None)


def assert_damping(command):
    assert command.mode == Mode.DAMPING
    np.testing.assert_array_equal(command.q, np.zeros(29))
    np.testing.assert_array_equal(command.kp, np.zeros(29))
    np.testing.assert_array_equal(command.kd, np.full(29, 3.))


def test_command_snapshot_is_immutable_and_preserves_metadata(commands):
    assert commands.read(None) is None
    first = publish(commands)
    assert (first.mode, first.epoch, first.generation) == (Mode.POLICY, 2, 0)
    assert (first.sampled, first.produced, first.model_count, first.infer_seconds) == (10., 10., 7, .001)
    for field, value in (("q", .1), ("kp", 40.), ("kd", 2.)):
        data = getattr(first, field)
        np.testing.assert_array_equal(data, np.full(29, value, np.float32))
        assert not data.flags.writeable
        with pytest.raises(ValueError):
            data[0] = 99.
    assert commands.read(first) is first
    second = publish(commands, now=10.02, value=.2)
    assert second.sequence > first.sequence
    assert commands.read(first).sequence == second.sequence
    np.testing.assert_array_equal(first.q, np.full(29, .1, np.float32))


def test_stalled_command_writer_cannot_block_sender(commands):
    previous = publish(commands)
    acquired, release = threading.Event(), threading.Event()

    def holder():
        with commands.data.get_lock():
            acquired.set()
            release.wait(2.)

    thread = threading.Thread(target=holder)
    thread.start()
    assert acquired.wait(1.)
    try:
        started = time.monotonic()
        assert commands.read(previous) is previous
        assert time.monotonic() - started < .1
    finally:
        release.set()
        thread.join(2.)


@pytest.mark.parametrize("fault", ("q_nan", "kp_inf", "wrong_shape", "invalid_timestamp"))
def test_invalid_control_output_cannot_replace_last_complete_command(commands, fault):
    previous = publish(commands)
    q, kp, kd = (np.array(value, copy=True) for value in (previous.q, previous.kp, previous.kd))
    produced = 10.02
    if fault == "q_nan":
        q[0] = np.nan
    elif fault == "kp_inf":
        kp[1] = np.inf
    elif fault == "wrong_shape":
        kd = kd[:28]
    else:
        produced = np.nan
    with pytest.raises(ValueError):
        commands.publish(q, kp, kd, mode=Mode.POLICY, epoch=2, generation=0,
                         sampled=10.02, produced=produced)
    assert commands.read(previous) is previous


def test_sender_status_reads_only_fresh_scalar_fields_without_waiting_for_receiver(contract):
    states = controller.SharedRobotState(mp.get_context("spawn"))
    sample = RobotState(np.array(contract["default_joint_pos"], np.float32),
                        np.zeros(29, np.float32), np.array([1., 0., 0., 0.]),
                        np.zeros(3), L2 | DOWN, (0., 0., 0.), 10.)
    states.publish(sample)
    previous = states.read_status(None)
    assert previous.keys == L2 | DOWN and previous.received == 10.
    assert previous.mode_machine == 5 and previous.sequence == 1
    assert previous.down_presses == 1
    assert not hasattr(previous, "q")
    assert states.read_status(previous) is previous
    # Independent full-state and scalar-state consumers cannot consume each
    # other's update or change its original receiver timestamp.
    assert states.read(None).received == 10.
    acquired, release = threading.Event(), threading.Event()

    def holder():
        with states.data.get_lock():
            acquired.set()
            release.wait(2.)

    thread = threading.Thread(target=holder)
    thread.start()
    assert acquired.wait(1.)
    try:
        started = time.monotonic()
        assert states.read_status(previous) is previous
        assert time.monotonic() - started < .1
    finally:
        release.set()
        thread.join(2.)
        states.errors.close()


def test_received_down_then_release_is_preserved_for_next_sender_read(commands, contract):
    states = controller.SharedRobotState(mp.get_context("spawn"))
    sensor = RobotState(np.array(contract["default_joint_pos"], np.float32),
                        np.zeros(29), np.array([1., 0., 0., 0.]), np.zeros(3),
                        0, (0., 0., 0.), 10.)
    guard = CommandGuard(commands, damping_kd=3.)
    policy = publish(commands, now=10.)
    try:
        states.publish(sensor)
        observed = states.read_status(None)
        assert observed.down_presses == 0
        assert guard.select(10., observed, policy) is policy
        # Both valid receive callbacks run before the sender can read again.
        states.publish(replace(sensor, keys=L2 | DOWN, received=10.002))
        states.publish(replace(sensor, keys=0, received=10.006))
        observed = states.read_status(observed)
        assert observed.keys == 0 and observed.received == 10.006
        assert observed.down_presses == 1
        assert_damping(guard.select(10.008, observed, policy))
        assert guard.reason == "L2+Down"
        assert commands.emergency_generation.value == 1
        assert_damping(guard.select(10.010, observed, policy))
        assert commands.emergency_generation.value == 1
    finally:
        states.errors.close()


def test_down_counter_tracks_chord_edges_and_long_hold_is_one_stop(commands, contract):
    states = controller.SharedRobotState(mp.get_context("spawn"))
    sensor = RobotState(np.array(contract["default_joint_pos"], np.float32),
                        np.zeros(29), np.array([1., 0., 0., 0.]), np.zeros(3),
                        0, (0., 0., 0.), 10.)
    guard = CommandGuard(commands, damping_kd=3.)
    policy = publish(commands, now=10.)
    try:
        states.publish(sensor)
        observed = states.read_status(None)
        assert guard.select(10., observed, policy) is policy
        # Individual buttons are not the chord; repeating a held chord is one
        # edge. A second press remains observable while already inhibited.
        for index, (keys, presses) in enumerate((
            (L2, 0), (DOWN, 0), (L2 | DOWN, 1), (L2 | DOWN, 1),
            (L2 | DOWN, 1), (0, 1), (L2 | DOWN, 2), (L2 | DOWN, 2),
        ), 1):
            now = 10. + .002 * index
            states.publish(replace(sensor, keys=keys, received=now))
            observed = states.read_status(observed)
            assert observed.down_presses == presses
            selected = guard.select(now, observed, policy)
            if presses:
                assert_damping(selected)
                assert commands.emergency_generation.value == presses
        # The extension retains the original four-argument status constructor.
        assert controller.RobotStatus(0, 10., 5, 1).down_presses == 0
    finally:
        states.errors.close()


def test_ten_sender_ticks_hold_identical_position_pd_then_step_to_new_target(commands):
    guard = CommandGuard(commands, damping_kd=3.)
    first = publish(commands, value=.25)
    for index in range(10):
        now = 10. + index * .002
        held = commands.read(first)
        selected = guard.select(now, status(now), held, worker_ok=True)
        assert selected is first
        assert selected.q is first.q and selected.kp is first.kp and selected.kd is first.kd
    second = publish(commands, now=10.02, value=-.5)
    selected = guard.select(10.02, status(10.02), second, worker_ok=True)
    assert selected is second
    np.testing.assert_array_equal(selected.q, np.full(29, -.5, np.float32))
    np.testing.assert_array_equal(first.q, np.full(29, .25, np.float32))


@pytest.mark.parametrize("fault", (
    "worker", "state_missing", "state_stale", "state_future", "command_missing",
    "sample_stale", "sample_future", "produced_stale", "produced_future",
))
def test_sender_watchdogs_force_damping_without_inference(commands, fault):
    guard = CommandGuard(commands, damping_kd=3.)
    command, sensor = publish(commands), status()
    if fault == "state_missing":
        sensor = None
    elif fault == "state_stale":
        sensor.received = 9.89
    elif fault == "state_future":
        sensor.received = 10.01
    elif fault == "command_missing":
        command = None
    elif fault == "sample_stale":
        command = replace(command, sampled=9.89)
    elif fault == "sample_future":
        command = replace(command, sampled=10.01)
    elif fault == "produced_stale":
        command = replace(command, produced=9.89)
    elif fault == "produced_future":
        command = replace(command, produced=10.01)
    assert_damping(guard.select(10., sensor, command, worker_ok=fault != "worker"))
    generation = commands.emergency_generation.value
    assert generation == 1
    # A persistent fault is one emergency episode, not a new epoch each tick.
    assert_damping(guard.select(10., sensor, command, worker_ok=fault != "worker"))
    assert commands.emergency_generation.value == generation


@pytest.mark.parametrize("stop_key", (DOWN, UP))
def test_released_stop_chord_cannot_reenable_late_old_generation_policy(commands, stop_key):
    guard = CommandGuard(commands, damping_kd=3.)
    old = publish(commands)
    assert guard.select(10., status(), old, worker_ok=True) is old
    assert_damping(guard.select(10.002, status(10.002, L2 | stop_key), old, worker_ok=True))
    generation = commands.emergency_generation.value
    assert generation == old.generation + 1
    late = publish(commands, now=10.004, value=.8, generation=old.generation)
    assert_damping(guard.select(10.004, status(10.004), late, worker_ok=True))
    assert commands.emergency_generation.value == generation
    # The worker must have completed a damping round before acknowledging this
    # generation; the sender need not observe every intermediate command.
    commands.publish(np.zeros(29, np.float32), np.zeros(29, np.float32),
                     np.full(29, 3., np.float32), mode=Mode.DAMPING, epoch=3,
                     generation=generation, sampled=10.008, produced=10.008)
    acknowledged = commands.read(None)
    assert_damping(guard.select(10.008, status(10.008), acknowledged, worker_ok=True))
    newer = publish(commands, now=10.01, value=.3, mode=Mode.DEFAULT, generation=generation)
    assert guard.select(10.01, status(10.01), newer, worker_ok=True) is newer


def test_sender_held_entry_up_does_not_exit_but_next_up_damps_without_worker_progress(commands):
    guard = CommandGuard(commands, damping_kd=3.)
    initial = publish(commands, mode=Mode.DEFAULT)
    # Observe the entry press while the previous 50 Hz DEFAULT frame is still
    # being sent; the resulting POLICY frame must not turn it into another edge.
    assert guard.select(10., status(), initial) is initial
    assert guard.select(10.002, status(10.002, L2 | UP), initial) is initial
    policy = publish(commands, now=10.004)
    for tick in range(10):
        now = 10.004 + .002 * tick
        assert guard.select(now, status(now, L2 | UP), policy) is policy
    assert commands.emergency_generation.value == 0
    assert guard.select(10.026, status(10.026), policy) is policy
    assert_damping(guard.select(10.028, status(10.028, L2 | UP), policy))
    assert guard.reason == "L2+Up"
    assert commands.emergency_generation.value == 1
    # It is already damped before any new 50 Hz model result or acknowledgement.
    assert_damping(guard.select(10.030, status(10.030, L2 | UP), policy))
    assert commands.emergency_generation.value == 1


def test_sender_down_has_priority_when_new_up_and_down_arrive_together(commands):
    guard = CommandGuard(commands, damping_kd=3.)
    policy = publish(commands)
    assert guard.select(10., status(), policy) is policy
    assert_damping(guard.select(10.002, status(10.002, L2 | UP | DOWN), policy))
    assert guard.reason == "L2+Down" and commands.emergency_generation.value == 1


@pytest.mark.parametrize("saw_default", (False, True))
def test_counted_policy_entry_up_can_stay_held_without_exiting(commands, saw_default):
    guard = CommandGuard(commands, damping_kd=3.)
    if saw_default:
        default = publish(commands, mode=Mode.DEFAULT)
        assert guard.select(10., controller.RobotStatus(0, 10., 5, 1, 0, 1), default) is default
    policy = publish(commands, now=10.002, entry_up_count=2)
    assert policy.entry_up_count == 2
    for index in range(10):
        now = 10.002 + index * .002
        sensor = controller.RobotStatus(L2 | UP, now, 5, index + 2, 0, 2)
        assert guard.select(now, sensor, policy) is policy
    assert commands.emergency_generation.value == 0


@pytest.mark.parametrize("extra_presses", (1, 2))
def test_short_up_after_policy_entry_survives_latest_state_overwrite(
    commands, contract, extra_presses,
):
    states = controller.SharedRobotState(mp.get_context("spawn"))
    sensor = RobotState(np.array(contract["default_joint_pos"], np.float32),
                        np.zeros(29), np.array([1., 0., 0., 0.]), np.zeros(3),
                        0, (0., 0., 0.), 10.)
    guard = CommandGuard(commands, damping_kd=3.)
    try:
        # Two startup Up presses; the second is the POLICY entry baseline.
        for keys in (0, L2 | UP, 0, L2 | UP):
            states.publish(replace(sensor, keys=keys))
        observed = states.read_status(None)
        assert observed.up_presses == states.read(None).up_presses == 2
        policy = publish(commands, entry_up_count=2)
        assert guard.select(10., observed, policy) is policy
        states.publish(replace(sensor, keys=0, received=10.002))
        for index in range(extra_presses):
            states.publish(replace(sensor, keys=L2 | UP, received=10.004 + index * .004))
            states.publish(replace(sensor, keys=0, received=10.006 + index * .004))
        observed = states.read_status(observed)
        assert observed.keys == 0 and observed.up_presses == 2 + extra_presses
        assert_damping(guard.select(10.012, observed, policy))
        assert guard.reason == "L2+Up"
        assert commands.emergency_generation.value == 1
        for now in (10.014, 10.016, 10.018):
            assert_damping(guard.select(now, observed, policy))
            assert commands.emergency_generation.value == 1
    finally:
        states.errors.close()


@pytest.mark.parametrize("observed_up_count", (1, 2, 3))
def test_first_policy_frame_uses_its_entry_baseline_not_previous_sender_mode(
    commands, observed_up_count,
):
    guard = CommandGuard(commands, damping_kd=3.)
    default = publish(commands, mode=Mode.DEFAULT)
    assert guard.select(10., controller.RobotStatus(0, 10., 5, 1, 0, 1), default) is default
    policy = publish(commands, now=10.002, entry_up_count=2)
    sensor = controller.RobotStatus(0, 10.004, 5, 2, 0, observed_up_count)
    selected = guard.select(10.004, sensor, policy)
    if observed_up_count > 2:
        assert_damping(selected)
        assert commands.emergency_generation.value == 1
    else:
        # A receiver-status read can lag behind the finalized command. That
        # does not constitute an exit; a later count still stops this epoch.
        assert selected is policy
        later = controller.RobotStatus(0, 10.006, 5, 3, 0, 3)
        assert_damping(guard.select(10.006, later, policy))


def test_new_policy_epoch_uses_new_up_baseline_and_down_keeps_priority(commands):
    guard = CommandGuard(commands, damping_kd=3.)
    policy = publish(commands, entry_up_count=2)
    assert guard.select(10., controller.RobotStatus(L2 | UP, 10., 5, 1, 0, 2), policy) is policy
    assert_damping(guard.select(10.002, controller.RobotStatus(0, 10.002, 5, 2, 0, 3), policy))
    ack = publish(commands, now=10.004, mode=Mode.DAMPING)
    assert guard.select(10.004, controller.RobotStatus(0, 10.004, 5, 3, 0, 3), ack) is ack
    restarted = publish(commands, now=10.006, entry_up_count=5)
    assert guard.select(10.006, controller.RobotStatus(L2 | UP, 10.006, 5, 4, 0, 5), restarted) is restarted
    both = controller.RobotStatus(L2 | UP | DOWN, 10.008, 5, 5, 1, 6)
    assert_damping(guard.select(10.008, both, restarted))
    assert guard.reason == "L2+Down" and commands.emergency_generation.value == 2


def test_second_stop_invalidates_resumed_default_even_if_sender_missed_first_ack(
    commands, contract,
):
    """Real worker transitions during a 60 ms sender scheduling pause.

    The second stop is observed by the sender, but falls between the worker's
    samples. It must revoke the newly acknowledged generation's DEFAULT target.
    """
    core = controller.ControlCore(contract, init_seconds=.001)
    guard = CommandGuard(commands, damping_kd=3.)

    def sample(now, keys=0):
        return RobotState(core.default.copy(), np.zeros(29),
                          np.array([1., 0., 0., 0.]), np.zeros(3),
                          keys, (0., 0., 0.), now)

    def publish_core(now, output, generation):
        commands.publish(*output, mode=core.mode, epoch=core.epoch,
                         generation=generation, sampled=now, produced=now)
        return commands.read(None)

    core.tick(9.90, sample(9.90))
    core.tick(9.91, sample(9.91, L2 | UP))
    core.tick(9.92, sample(9.92))
    core.tick(9.93, sample(9.93, L2 | UP))
    assert core.mode == Mode.POLICY
    result = controller.PolicyResult(np.zeros(29), 10., core.epoch, .001, 1)
    old = publish_core(10., core.tick(10., sample(10.), result), 0)
    assert guard.select(10., status(10.), old) is old
    assert_damping(guard.select(10.002, status(10.002, L2 | DOWN), old))
    assert commands.emergency_generation.value == 1

    # Mirror the worker's actual response, release interlock and restart path.
    core.damping("sender emergency")
    publish_core(10.020, core.tick(10.020, sample(10.020), force_damping=True), 1)
    publish_core(10.040, core.tick(10.040, sample(10.040)), 1)
    resumed = publish_core(10.060, core.tick(10.060, sample(10.060, L2 | UP)), 1)
    assert resumed.mode == Mode.DEFAULT

    # Sender resumes without ever reading the first damping acknowledgement.
    assert_damping(guard.select(10.062, status(10.062, L2 | DOWN), resumed))
    assert commands.emergency_generation.value == 2
    assert_damping(guard.select(10.064, status(10.064, L2 | DOWN), resumed))
    assert commands.emergency_generation.value == 2  # Held level does not grow it.
    assert_damping(guard.select(10.066, status(10.066), resumed))
    assert guard.reason == "waiting for control acknowledgement"

    # The 50 Hz worker missed Down itself; generation still makes it stop.
    core.damping("sender emergency")
    ack = publish_core(10.080, core.tick(10.080, sample(10.080), force_damping=True), 2)
    assert_damping(ack)
    assert_damping(guard.select(10.082, status(10.082, L2 | DOWN), ack))
    assert commands.emergency_generation.value == 2
    assert_damping(guard.select(10.084, status(10.084), ack))
    assert_damping(guard.select(10.086, status(10.086), resumed))
    assert commands.emergency_generation.value == 2


def run_worker(monkeypatch, commands, contract, frames, *, init_seconds=.04,
               before_frame=None, during_infer=None, cache_dir=None, log_client=None):
    """Exercise the actual worker loop with a spy model and deterministic clock."""
    states = controller.SharedRobotState(mp.get_context("spawn"))
    clock = SimpleNamespace(now=10., index=0, states=states)
    snapshots, policies = [], []

    class SpyPolicy:
        def __init__(self, path):
            self.observations, self.actions, self.memory_before = [], [], []
            self.saved, self.reset_count = [], 0
            self.reset()
            policies.append(self)

        def reset(self):
            self.memory = 0
            self.reset_count += 1
            self.cache = np.zeros((1, 90, 55), np.float32)
            self.h_in = np.zeros((1, 1, 350), np.float32)
            self.height_in = np.zeros((1, 160), np.float32)
            self.steps = 0

        def infer(self, observation):
            self.observations.append(observation.copy())
            self.memory_before.append(self.memory)
            self.memory += 1
            self.steps += 1
            for array in (self.cache, self.h_in, self.height_in):
                array.fill(self.memory)
            action = np.arange(29, dtype=np.float32) + len(self.observations)
            self.actions.append(action.copy())
            if during_infer is not None:
                during_infer(self, clock)
            return action

        def save_snapshot(self, path, **diagnostics):
            self.saved.append((Path(path), self.memory, {
                key: np.array(value, copy=True) for key, value in diagnostics.items()
            }))

    def supply_frame():
        keys, q = frames[clock.index]
        states.publish(RobotState(
            np.array(q, dtype=np.float32), np.zeros(29, np.float32),
            np.array([1., 0., 0., 0.], np.float32), np.zeros(3, np.float32),
            keys, (.4, .5, -.2), clock.now,
        ))
        if before_frame is not None:
            before_frame(clock.index, clock)

    class Stop:
        def is_set(self):
            return clock.index >= len(frames)

        def wait(self, duration):
            snapshots.append(commands.read(None))
            clock.index += 1
            clock.now = 10. + clock.index * .02
            if not self.is_set():
                supply_frame()
            return self.is_set()

    commands.stop = Stop()
    commands.enabled.set()
    supply_frame()
    monkeypatch.setattr(cane_policy, "CanePolicy", SpyPolicy)
    monkeypatch.setattr(runtime.signal, "signal", lambda *args: None)
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock.now)
    try:
        runtime.control_worker(commands, states, contract, init_seconds, 3.,
                               (1., 1., 1.25), "unused.onnx", cache_dir, log_client)
        assert commands.ready.is_set()
        assert commands.failed.value == 0
        assert commands.loops.value == len(frames)
        assert all(command is not None for command in snapshots)
    finally:
        states.errors.close()
    return snapshots, policies[0]


def test_worker_initialization_updates_once_per_control_step_and_sender_only_holds(
    commands, contract, monkeypatch,
):
    default = np.array(contract["default_joint_pos"], np.float32)
    initial = default + np.linspace(-.2, .2, 29, dtype=np.float32)
    frames = [(0, initial), (L2 | UP, initial), (0, default), (0, default), (0, default)]
    snapshots, spy = run_worker(monkeypatch, commands, contract, frames)
    assert [item.mode for item in snapshots] == [Mode.DAMPING] + [Mode.DEFAULT] * 4
    np.testing.assert_allclose(snapshots[1].q, initial, atol=1e-7)
    np.testing.assert_allclose(snapshots[2].q, (initial + default) / 2., atol=1e-7)
    np.testing.assert_allclose(snapshots[3].q, default, atol=1e-7)
    np.testing.assert_allclose(snapshots[1].kp, np.array(contract["stiffness"]) * 3., rtol=1e-6)
    np.testing.assert_allclose(snapshots[1].kd, np.array(contract["damping"]) * 3., rtol=1e-6)
    assert len(spy.observations) == 1  # Warmup only, no policy during initialization.
    guard = CommandGuard(commands, damping_kd=3.)
    for item in snapshots[1:]:
        for tick in range(10):
            now = item.produced + tick * .002
            assert guard.select(now, status(now), item, worker_ok=True) is item


def test_worker_freezes_policy_entry_count_when_later_short_up_is_not_sampled(
    commands, contract, monkeypatch,
):
    q = np.array(contract["default_joint_pos"], np.float32)
    frames = [(keys, q) for keys in (0, L2 | UP, 0, 0, L2 | UP, 0, 0)]

    def extra_up(index, clock):
        if index == 5:
            for keys, received in ((L2 | UP, clock.now-.002), (0, clock.now-.001)):
                clock.states.publish(RobotState(q.copy(), np.zeros(29),
                    np.array([1., 0., 0., 0.]), np.zeros(3), keys, (0., 0., 0.), received))

    snapshots, _ = run_worker(monkeypatch, commands, contract, frames, before_frame=extra_up)
    assert all(item.entry_up_count == -1 for item in snapshots[:4])
    assert all(item.mode == Mode.POLICY and item.entry_up_count == 2 for item in snapshots[4:])
    guard = CommandGuard(commands, damping_kd=3.)
    # Counter reached three while the worker only saw released keys; its
    # immutable episode baseline still lets the sender stop immediately.
    last = snapshots[-1]
    sensor = controller.RobotStatus(0, last.produced, 5, 10, 0, 3)
    assert_damping(guard.select(last.produced, sensor, last))
    assert guard.reason == "L2+Up"


@pytest.mark.parametrize("stop_key", (DOWN, UP))
def test_worker_keeps_raw_previous_actions_and_resets_cache_history_at_new_episode(
    commands, contract, monkeypatch, tmp_path, stop_key,
):
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP, 0, L2 | stop_key, 0, L2 | UP, 0, 0, L2 | UP)
    snapshots, spy = run_worker(monkeypatch, commands, contract,
                                [(key, q) for key in keys], cache_dir=tmp_path)
    assert len(spy.observations) == 4  # Warmup, two policy steps, restarted first step.
    assert spy.memory_before == [0, 0, 1, 0]
    first, second, restarted = [obs.reshape(12, 97) for obs in spy.observations[1:]]
    np.testing.assert_array_equal(first, np.tile(first[-1], (12, 1)))
    np.testing.assert_array_equal(first[:, 68:97], np.zeros((12, 29)))
    np.testing.assert_array_equal(second[-1, 68:97], spy.actions[1])
    np.testing.assert_array_equal(second[-1, 80:83], spy.actions[1][12:15])
    np.testing.assert_array_equal(restarted, np.tile(restarted[-1], (12, 1)))
    np.testing.assert_array_equal(restarted[:, 68:97], np.zeros((12, 29)))
    np.testing.assert_array_equal(first[:, 9], np.zeros(12))  # Waist command stays zero.
    assert snapshots[4].mode == snapshots[5].mode == snapshots[-1].mode == Mode.POLICY
    assert snapshots[4].entry_up_count == snapshots[5].entry_up_count == 2
    assert snapshots[-1].entry_up_count == (5 if stop_key == UP else 4)
    assert snapshots[-1].epoch > snapshots[5].epoch
    assert snapshots[-1].model_count == 3
    assert_damping(snapshots[6])
    assert len(spy.saved) == 2  # Damping transition and final diagnostic extraction.
    _, memory, diagnostics = spy.saved[0]
    assert memory == 2
    np.testing.assert_array_equal(diagnostics["previous_action"], spy.actions[2])
    np.testing.assert_array_equal(diagnostics["observation_history"], second)


def test_new_emergency_generation_forces_one_damping_round_and_consumes_held_up(
    commands, contract, monkeypatch,
):
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP, L2 | UP, 0, L2 | UP, 0, 0, L2 | UP)

    def emergency(index, clock):
        if index == 4:
            commands.emergency_generation.value += 1

    snapshots, spy = run_worker(monkeypatch, commands, contract,
                                [(key, q) for key in keys], before_frame=emergency)
    assert_damping(snapshots[4])
    assert_damping(snapshots[5])  # Holding Up after acknowledgement cannot move.
    assert_damping(snapshots[6])
    assert snapshots[4].generation == 1
    assert snapshots[7].mode == Mode.DEFAULT  # Release and a new Up edge reinitialize.
    assert snapshots[8].mode == snapshots[9].mode == Mode.DEFAULT
    assert snapshots[10].mode == Mode.POLICY
    assert len(spy.observations) == 2  # Warmup and only the final policy entry.


def test_emergency_during_inference_discards_active_target_and_resets_recurrent_state(
    commands, contract, monkeypatch,
):
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP, L2 | UP, 0, L2 | UP, 0, 0, L2 | UP)

    def emergency(spy, clock):
        if len(spy.observations) == 2:  # First real inference, after warmup.
            commands.emergency_generation.value += 1

    snapshots, spy = run_worker(monkeypatch, commands, contract,
                                [(key, q) for key in keys], during_infer=emergency)
    assert_damping(snapshots[4])
    assert snapshots[4].generation == 1 and snapshots[4].model_count == 1
    assert_damping(snapshots[5])
    assert snapshots[-1].mode == Mode.POLICY
    assert spy.memory_before == [0, 0, 0]
    restarted = spy.observations[-1].reshape(12, 97)
    np.testing.assert_array_equal(restarted[:, 68:97], np.zeros((12, 29)))


def test_sender_up_during_inference_stops_now_discards_result_and_preserves_restart_interlock(
    commands, contract, monkeypatch,
):
    q = np.array(contract["default_joint_pos"], np.float32)
    keys = (0, L2 | UP, 0, 0, L2 | UP, 0, L2 | UP, L2 | UP, 0,
            L2 | UP, 0, 0, L2 | UP)
    guard = CommandGuard(commands, damping_kd=3.)
    stopped, prior = [], []

    def before_frame(index, clock):
        if index == 5:
            command = commands.read(None)
            assert command.mode == Mode.POLICY
            assert guard.select(clock.now, status(clock.now), command) is command
            prior.append(command)

    def during_infer(spy, clock):
        if len(spy.observations) == 3:  # Warmup + previous result + in-flight result.
            clock.now += .001
            stopped.append(guard.select(clock.now, status(clock.now, L2 | UP), prior[0]))
            assert_damping(stopped[-1])
            assert guard.reason == "L2+Up" and commands.emergency_generation.value == 1

    snapshots, spy = run_worker(monkeypatch, commands, contract,
                                [(key, q) for key in keys], before_frame=before_frame,
                                during_infer=during_infer)
    assert len(stopped) == 1
    assert_damping(snapshots[5])  # Inference result never became an active target.
    assert snapshots[5].generation == 1 and snapshots[5].model_count == 2
    assert_damping(snapshots[6])  # The stop Up remains held: no implicit DEFAULT.
    assert_damping(snapshots[7])
    assert_damping(snapshots[8])
    assert snapshots[9].mode == Mode.DEFAULT
    assert snapshots[10].mode == snapshots[11].mode == Mode.DEFAULT
    assert snapshots[12].mode == Mode.POLICY
    assert snapshots[12].epoch > snapshots[4].epoch
    assert spy.memory_before == [0, 0, 1, 0]
    restarted = spy.observations[-1].reshape(12, 97)
    np.testing.assert_array_equal(restarted[:, 68:97], np.zeros((12, 29)))
    np.testing.assert_array_equal(restarted, np.tile(restarted[-1], (12, 1)))
