"""Offline simulator physics/protocol checks. Never initializes DDS."""
import csv
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sim_physics import (
    DOWN, L2, UP, DelayLine, G1Plant, MotorCommand, compute_pd, gain_mode,
)
from simulate_g1 import (
    AutomaticScenario, CommandInbox, RemoteInput, TraceWriter, arguments,
    fill_lowstate, pack_remote,
)

HERE = Path(__file__).resolve().parent


def contract(profile="cane"):
    name = "policy_contract.json" if profile == "cane" else "policy_contract_velocity.json"
    return json.loads((HERE / name).read_text())


def plant(profile="cane", **kwargs):
    pytest.importorskip("mujoco")
    return G1Plant(HERE / "sim_assets" / ("g1_%s.xml" % profile), contract(profile), **kwargs)


def command(q=None, kp=None, kd=None, tau=None, enabled=None):
    z = np.zeros(29)
    return MotorCommand.from_arrays(z if q is None else q, z,
        z if kp is None else kp, z if kd is None else kd,
        z if tau is None else tau, enabled=enabled)


def sdk():
    from dds_runtime import configure_native_dds
    configure_native_dds()
    sys.path.insert(0, str(HERE / "vendor" / "unitree_sdk2_python"))
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.utils.crc import CRC
    from command_transport import FastCRC
    return unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_, CRC, FastCRC


def test_single_pd_formula_effort_clipping_and_motor_disable():
    q, dq = np.linspace(-1, 1, 29), np.linspace(-2, 2, 29)
    active = np.ones(29); active[13] = 0
    cmd = command(q=np.ones(29), kp=np.full(29, 4.), kd=np.full(29, 2.),
                  tau=np.full(29, .5), enabled=active)
    raw, clipped = compute_pd(cmd, q, dq, np.full(29, 3.))
    expected = (.5 + 4. * (1. - q) - 2. * dq) * active
    np.testing.assert_allclose(raw, expected)
    np.testing.assert_allclose(clipped, np.clip(expected, -3., 3.))
    assert clipped[13] == 0


@pytest.mark.parametrize("kind", ("shape", "nan", "gain", "mode"))
def test_invalid_commands_rejected_before_physics(kind):
    q, kp, enabled = np.zeros(29), np.zeros(29), np.ones(29)
    if kind == "shape": q = q[:28]
    if kind == "nan": q[12] = np.nan
    if kind == "gain": kp[14] = -1.
    if kind == "mode": enabled[13] = 2
    with pytest.raises(ValueError): command(q=q, kp=kp, enabled=enabled)


def test_commands_copy_arrays_and_are_immutable():
    q = np.ones(29)
    cmd = command(q=q)
    q[:] = 4.
    np.testing.assert_array_equal(cmd.q, np.ones(29))
    with pytest.raises(ValueError): cmd.q[0] = 9.


def test_delay_never_exposes_future_samples_and_holds_last_delivered():
    delay = DelayLine(.015)
    delay.put(1., "a")
    delay.put(1.01, "b")
    assert delay.get(1.014) is None
    assert delay.get(1.016) == "a"
    assert delay.get(1.024) == "a"
    assert delay.get(1.026) == "b"
    assert delay.get(100.) == "b"
    with pytest.raises(ValueError): delay.put(.9, "past")


def test_delay_overflow_is_counted_not_silently_complete():
    delay = DelayLine(1., capacity=2)
    for i in range(3): delay.put(i * .1, i)
    assert delay.dropped == 1
    assert delay.get(1.01) is None
    assert delay.get(1.11) == 1


@pytest.mark.parametrize("profile", ("cane", "velocity"))
def test_model_maps_contract_joints_and_pd_is_not_present_twice(profile):
    p = plant(profile)
    np.testing.assert_allclose(p.data.qpos[p.qadr], p.default)
    np.testing.assert_allclose(p.model.actuator_gainprm[p.actuator_ids, 0], 1.)
    np.testing.assert_allclose(p.model.actuator_biasprm[p.actuator_ids], 0.)
    q = p.default + np.linspace(-.02, .02, 29)
    kp = np.asarray(p.contract["stiffness"])
    cmd = command(q=q, kp=kp)
    expected = kp * (q - p.default)
    sample = p.step(cmd, support=True)
    np.testing.assert_allclose(p.requested, expected, atol=1e-12)
    np.testing.assert_allclose(p.applied, expected, atol=1e-12)
    np.testing.assert_allclose(p.data.ctrl[p.actuator_ids], expected, atol=1e-12)
    assert sample["support"] is True
    assert sample["tick"] == 1
    assert sample["quaternion"].shape == (4,)
    assert sample["gyro"].shape == (3,)


def test_named_mapping_works_when_contract_order_is_reversed():
    pytest.importorskip("mujoco")
    c = contract()
    for key in ("joint_names", "default_joint_pos", "stiffness", "damping", "effort_limits_training"):
        c[key] = c[key][::-1]
    p = G1Plant(HERE / "sim_assets" / "g1_cane.xml", c)
    assert p.model.joint(int(p.joint_ids[0])).name == "right_wrist_yaw_joint"
    assert p.actuator_ids[0] != 0
    target = p.default.copy(); target[0] += .01
    p.step(command(q=target, kp=np.ones(29)), support=True)
    assert abs(p.data.ctrl[p.actuator_ids[0]] - .01) < 1e-10
    np.testing.assert_allclose(p.data.ctrl[p.actuator_ids[1:]], 0., atol=1e-10)


def test_saturation_and_motor_lag_are_distinct_and_measurable():
    p = plant(effort_scale=.5, motor_tau_seconds=.02)
    cmd = command(tau=np.full(29, 10000.))
    sample = p.step(cmd, support=True)
    assert sample["saturated"].all()
    np.testing.assert_allclose(p.clipped, p.limits)
    expected = p.limits * -np.expm1(-p.dt / .02)
    np.testing.assert_allclose(p.applied, expected)
    p.step(command(enabled=np.zeros(29)), support=True)
    np.testing.assert_allclose(p.applied, 0.)


def test_support_does_not_remain_after_release():
    p = plant()
    initial = p.data.qpos[:7].copy()
    for _ in range(3): p.step(MotorCommand.damping(), support=True)
    np.testing.assert_allclose(p.data.qpos[:7], initial, atol=.003)
    assert p.data.eq_active[p.support_id]
    p.step(MotorCommand.damping(), support=False)
    assert not np.array_equal(p.data.qpos[:7], initial)
    assert not p.data.eq_active[p.support_id]
    assert not p.sample()["support"]


def test_sdk_lowstate_has_valid_crc_modes_tick_and_coherent_joint_imu_data():
    _, state_factory, CRC, FastCRC = sdk()
    p = plant()
    sample = p.step(MotorCommand.damping(), support=True)
    remote = pack_remote(L2 | UP, (.25, -.4, .7))
    message = fill_lowstate(state_factory(), sample, remote, FastCRC())
    decoded = type(message).deserialize(message.serialize(use_version_2=False))
    assert decoded.mode_pr == 0 and decoded.mode_machine == 5 and decoded.tick == 1
    assert decoded.crc == CRC().Crc(decoded)
    np.testing.assert_allclose([m.q for m in decoded.motor_state[:29]], sample["q"], atol=1e-7)
    np.testing.assert_allclose(decoded.imu_state.quaternion, sample["quaternion"], atol=1e-7)
    from g1_cane_controller import StateDecoder, parse_remote
    validator = StateDecoder()
    validator.on_state(decoded)
    assert validator.latest is not None and validator.bad_states == 0
    keys, axes = parse_remote(decoded.wireless_remote)
    assert keys == L2 | UP
    np.testing.assert_allclose(axes, (.25, -.4, .7), atol=1e-7)


def test_command_inbox_rejects_crc_and_ab_without_changing_valid_command():
    command_factory, _, _, FastCRC = sdk()
    message = command_factory()
    message.mode_pr, message.mode_machine = 0, 5
    for i, motor in enumerate(message.motor_cmd[:29]):
        motor.mode, motor.q, motor.kp, motor.kd = 1, .01*i, 10., 1.
    crc = FastCRC()
    message.crc = crc.Crc(message)
    inbox = CommandInbox(FastCRC())
    inbox.on_command(message)
    first = inbox.latest
    assert first is not None and inbox.received == 1
    np.testing.assert_allclose(first.q, np.arange(29) * .01)
    message.crc ^= 1
    inbox.on_command(message)
    assert inbox.rejected == 1 and inbox.latest is first
    message.mode_pr = 1
    message.crc = crc.Crc(message)
    inbox.on_command(message)
    assert inbox.rejected == 2 and inbox.latest is first
    assert len(inbox.drain()) == 1 and not inbox.drain()


def test_automatic_scenario_sends_distinct_button_edges_and_waits_for_default():
    s = AutomaticScenario("walk")
    assert s.remote(.1, None, "DAMPING")[0] == 0
    assert s.remote(.36, 0., "DAMPING")[0] == L2 | UP
    assert s.remote(.56, 0., "DEFAULT")[0] == 0
    assert s.remote(4.1, 0., "DEFAULT")[0] == L2 | UP
    assert s.remote(4.3, 0., "POLICY")[0] == 0
    assert s.remote(6.4, 0., "POLICY")[1][1] == pytest.approx(.08 + .92*.13)
    assert s.remote(9.4, 0., "POLICY")[1][1] == pytest.approx(.08 + .92*.4)
    assert s.remote(12.4, 0., "POLICY")[1][1] == 0.


def test_gain_mode_only_labels_matching_transmitted_pd():
    c = contract()
    assert gain_mode(MotorCommand.damping(), c) == "DAMPING"
    assert gain_mode(command(kp=np.asarray(c["stiffness"])*3, kd=np.asarray(c["damping"])*3), c) == "DEFAULT"
    assert gain_mode(command(kp=c["stiffness"], kd=c["damping"]), c) == "POLICY"
    assert gain_mode(command(kp=np.ones(29), kd=np.ones(29)), c) == "OTHER"


def test_fixed_entrypoint_profile_cannot_be_overridden_and_network_has_no_cli_override():
    args = arguments(["--headless", "--scenario", "stand"], policy_profile="velocity")
    assert args.policy == "velocity" and args.joystick == "none"
    for override in (["--policy", "cane"], ["--interface", "eth0"], ["--domain", "0"]):
        with pytest.raises(SystemExit): arguments(override, policy_profile="velocity")


def test_xbox_lt_dpad_and_axes_match_sdk_remote_layout():
    source = RemoteInput()
    source.pygame = SimpleNamespace(event=SimpleNamespace(pump=lambda: None))
    axes = [.2, -.4, 1., -.3, 0., -1.]
    source.joystick = SimpleNamespace(get_init=lambda: True, get_axis=lambda i: axes[i],
                                    get_numhats=lambda: 1, get_hat=lambda i: (0, 1))
    keys, values = source.read(0.)
    assert keys == L2 | UP
    np.testing.assert_allclose(values, (.2, .4, -.3))
    source.joystick.get_hat = lambda i: (0, -1)
    assert source.read(0.)[0] == L2 | DOWN


def test_first_space_releases_initial_support_and_keyboard_stop_works_with_xbox():
    source = RemoteInput()
    source.key_callback(ord(" "))
    assert source.support_override is False
    source.pygame = SimpleNamespace(event=SimpleNamespace(pump=lambda: None))
    source.joystick = SimpleNamespace(get_init=lambda: True, get_axis=lambda i: -1. if i == 2 else 0.,
                                     get_numhats=lambda: 1, get_hat=lambda i: (0, 0))
    source.key_callback(ord("2"))
    assert source.read(0.)[0] == L2 | DOWN


@pytest.mark.parametrize("profile", ("cane", "velocity"))
def test_default_three_times_pd_has_no_numeric_oscillation_and_support_has_gravity(profile):
    p = plant(profile)
    c = p.contract
    cmd = command(q=p.default, kp=3*np.asarray(c["stiffness"]), kd=3*np.asarray(c["damping"]))
    maximum_speed = 0.
    late = []
    for step in range(1500):
        sample = p.step(cmd, support=True)
        maximum_speed = max(maximum_speed, float(np.max(np.abs(sample["dq"]))))
        if step >= 1400:
            late.append(sample["q"])
    assert maximum_speed < 3.
    assert np.max(np.abs(sample["q"]-p.default)) < .1
    assert np.max(np.ptp(late, axis=0)) < .005
    assert sample["accelerometer"][2] > 8.
    assert np.linalg.norm(p.data.qacc[:3]) < 1.


def test_trace_drains_and_retains_support_and_per_joint_values(tmp_path):
    p = plant()
    sample = p.step(MotorCommand.damping(), support=True)
    output = tmp_path / "physics.csv.gz"
    trace = TraceWriter(output)
    for i in range(3): trace.emit(i*.005, sample, MotorCommand.damping(), "DAMPING", 0, (0.,0.,0.), 0.)
    trace.close()
    assert trace.error is None and trace.dropped == 0 and trace.written == 3
    with gzip.open(output, "rt") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and rows[0]["support"] == "1"
    assert float(rows[0]["q_13"]) == sample["q"][13]
    assert float(rows[0]["applied_tau_14"]) == sample["applied_tau"][14]
