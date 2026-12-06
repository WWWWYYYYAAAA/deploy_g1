"""Velocity profile alignment against saved training configuration/checkpoint.

All tests are offline: no DDS participant or robot connection is created.
"""
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import control_runtime as runtime
import g1_cane_controller as controller
import velocity_policy as velocity
from g1_cane_controller import DOWN, L2, Mode, RobotState, UP
from test_control_runtime import commands
from test_policy_log import Recorder

ROOT = Path(__file__).resolve().parent


@pytest.fixture
def contract():
    return controller.load_contract(ROOT / "policy_contract_velocity.json")


@pytest.fixture(scope="module")
def policy():
    return velocity.VelocityPolicy(ROOT / "models/g1_velocity.onnx")


def training_config():
    # Read tagged source YAML as data, never instantiate training Python objects.
    class Loader(yaml.SafeLoader):
        pass

    def tagged(loader, suffix, node):
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor("tag:yaml.org,2002:python/", tagged)
    return yaml.load((ROOT / "config/velocity_training_env.yaml").read_text(), Loader=Loader)


def test_bundled_contract_matches_original_joint_pose_pd_and_scale(contract):
    source = training_config()
    robot = source["scene"]["entities"]["robot"]
    names = contract["joint_names"]
    assert contract["motor_indices"] == list(range(29))
    assert names == contract["model_metadata"]["joint_names"].split(",")
    for index, name in enumerate(names):
        matches = [a for a in robot["articulation"]["actuators"]
                   if any(re.fullmatch(pattern, name) for pattern in a["target_names_expr"])]
        assert len(matches) == 1
        for key, contract_key in (("stiffness", "stiffness"), ("damping", "damping"),
                                  ("armature", "armature_training"),
                                  ("effort_limit", "effort_limits_training")):
            assert contract[contract_key][index] == matches[0][key]
        poses = [value for pattern, value in robot["init_state"]["joint_pos"].items()
                 if re.fullmatch(pattern, name)]
        assert contract["default_joint_pos"][index] == (poses[0] if poses else 0.)
        scales = [value for pattern, value in source["actions"]["joint_pos"]["scale"].items()
                  if re.fullmatch(pattern, name)]
        assert len(scales) == 1 and contract["action_scale"][index] == scales[0]
    assert contract["default_joint_pos"][15:19] == [.35, .18, 0., .87]
    assert contract["default_joint_pos"][22:26] == [.35, -.18, 0., .87]
    assert contract["action_target_limits"] == [None] * 29
    assert contract["action"]["waist_yaw_target_limit_fraction"] is None
    assert contract["control_dt"] == source["decimation"] * source["sim"]["mujoco"]["timestep"]
    for key in ("onnx", "env_yaml", "agent_yaml"):
        entry = contract["sources"][key]
        assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


def test_original_checkpoint_actions_and_phase_match_deployment(policy):
    reference = json.loads((ROOT / "config/velocity_reference_cases.json").read_text())
    assert policy.model_sha256 == reference["model_sha256"]
    for case in reference["cases"]:
        observation = np.array(case["observation"], np.float32)
        np.testing.assert_allclose(velocity.gait_phase(case["episode_step"], observation[6:9]),
                                   case["phase"], rtol=0., atol=1e-7)
        np.testing.assert_allclose(policy.infer(observation[None]), case["checkpoint_action"],
                                   rtol=0., atol=3e-6)
    options = policy.session.get_session_options()
    assert options.intra_op_num_threads == 4 and options.inter_op_num_threads == 1
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"


def test_observation_slices_and_phase_clock_continue_while_standing(contract):
    default = np.array(contract["default_joint_pos"], np.float32)
    q = default + np.arange(29, dtype=np.float32) * .01
    dq, previous = np.arange(29, dtype=np.float32), -np.arange(29, dtype=np.float32)
    observation = velocity.compose_observation([1, 2, 3], [0, 0, -1], [.2, .3, .4],
                                             q, dq, previous, default, step=25)
    np.testing.assert_array_equal(observation[:9], np.array([1, 2, 3, 0, 0, -1, .2, .3, .4], np.float32))
    np.testing.assert_allclose(observation[9:11], [-np.sqrt(3.) / 2., .5], atol=1e-6)
    np.testing.assert_array_equal(observation[11:40], q - default)
    np.testing.assert_array_equal(observation[40:69], dq)
    np.testing.assert_array_equal(observation[69:98], previous)
    for step in range(50):
        np.testing.assert_array_equal(velocity.gait_phase(step, [0, 0, 0]), [0, 0])
    np.testing.assert_allclose(velocity.gait_phase(50, [.2, 0, 0]),
                               [-np.sqrt(3.) / 2., -.5], atol=1e-6)
    np.testing.assert_array_equal(velocity.gait_phase(0, [.2, 0, 0]), [0, 1])
    np.testing.assert_array_equal(velocity.gait_phase(1, [.099, 0, 0]), [0, 0])
    assert np.linalg.norm(velocity.gait_phase(1, [.101, 0, 0])) > .99


def test_stateless_actor_reset_and_snapshot_do_not_invent_cane_cache(policy, tmp_path):
    policy.reset()
    first = policy.infer(np.zeros((1, 98), np.float32))
    policy.infer(np.ones((1, 98), np.float32))
    np.testing.assert_array_equal(policy.infer(np.zeros((1, 98), np.float32)), first)
    assert policy.steps == 3
    path = policy.save_snapshot(tmp_path / "velocity.npz", previous_action=first)
    with np.load(path, allow_pickle=False) as snapshot:
        assert not bool(snapshot["recurrent_state_present"])
        assert int(snapshot["policy_steps"]) == 3
        assert not {"cache", "h_in", "height_in"}.intersection(snapshot.files)
    policy.reset()
    assert policy.steps == 0
    with pytest.raises(ValueError):
        policy.infer(np.zeros((1, 1164), np.float32))
    assert policy.steps == 0
    history = velocity.SingleObservation()
    first = history.append(np.ones(98, np.float32))
    history.append(np.full(98, 2., np.float32))
    assert first.shape == (1, 98) and np.all(first == 1.)
    assert np.all(history.snapshot() == 2.)
    history.reset()
    assert np.all(history.snapshot() == 0.)


def test_actual_worker_uses_98_obs_raw_previous_action_and_resets_phase(
    commands, contract, monkeypatch, tmp_path,
):
    states = controller.SharedRobotState(mp.get_context("spawn"))
    clock = SimpleNamespace(now=10., index=0)
    recorder, snapshots, policies = Recorder(), [], []
    keys = (0, L2 | UP, 0, 0, L2 | UP, 0, L2 | DOWN, 0, L2 | UP, 0, 0, L2 | UP)
    q = np.array(contract["default_joint_pos"], np.float32)

    class SpyVelocity:
        def __init__(self, path):
            self.steps, self.observations, self.actions, self.saved = 0, [], [], []
            policies.append(self)

        def reset(self):
            self.steps = 0

        def infer(self, obs):
            self.observations.append(obs.copy())
            self.steps += 1
            action = np.arange(29, dtype=np.float32) * .01 + self.steps * .1
            self.actions.append(action.copy())
            return action

        def save_snapshot(self, path, **diagnostics):
            self.saved.append((self.steps, {key: np.array(value, copy=True)
                                            for key, value in diagnostics.items()}))

    def supply_frame():
        states.publish(RobotState(q, np.zeros(29, np.float32), np.array([1., 0., 0., 0.], np.float32),
                                  np.zeros(3, np.float32), keys[clock.index], (.4, .5, -.2), clock.now))

    class Stop:
        def is_set(self):
            return clock.index >= len(keys)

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
    monkeypatch.setattr(velocity, "VelocityPolicy", SpyVelocity)
    monkeypatch.setattr(runtime.signal, "signal", lambda *args: None)
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock.now)
    try:
        runtime.control_worker(commands, states, contract, .04, 3., (1., 1., 1.),
                               "unused.onnx", tmp_path, recorder)
        assert commands.failed.value == 0
        assert commands.ready.is_set()
    finally:
        states.errors.close()
    spy = policies[0]
    assert len(spy.observations) == 4  # warmup plus three actual policy steps
    records = recorder.decoded("policy_step")
    assert len(records) == 3
    for index, ((_, metadata, arrays), frame) in enumerate(zip(records, (4, 5, 11))):
        assert snapshots[frame].mode == Mode.POLICY
        assert arrays["obs"].shape == (1, 98) and arrays["frame"].shape == (98,)
        assert not any(name.startswith(("cache_", "h_", "height_")) for name in arrays)
        np.testing.assert_array_equal(arrays["obs"], spy.observations[index + 1])
        np.testing.assert_array_equal(arrays["obs"][0, 69:], arrays["previous_action"])
        np.testing.assert_array_equal(arrays["obs"][0, 69:], spy.actions[1] if index == 1 else np.zeros(29))
        np.testing.assert_allclose(arrays["obs"][0, 9:11],
                                   velocity.gait_phase(1 if index == 1 else 0, arrays["command"][:3]))
        assert metadata["policy_steps_before"] == (1 if index == 1 else 0)
        np.testing.assert_allclose(arrays["target_q"], q + np.array(contract["action_scale"]) * arrays["actions"], atol=1e-7)
    assert [snapshot[0] for snapshot in spy.saved] == [2, 1]
    assert all(item[1]["observation_history"].shape == (1, 98) for item in spy.saved)
    assert snapshots[6].mode == Mode.DAMPING
    assert not recorder.errors
