"""Simulation selection cannot silently become hardware control; no DDS."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from g1_cane_controller import (
    ControlCore, Mode, PolicyResult, RobotState, connection_settings, load_contract,
)


def test_simulation_is_fixed_to_local_independent_domain():
    assert connection_settings(None, simulation=True) == ("lo", 195)
    assert connection_settings("eth0") == ("eth0", 0)
    assert connection_settings(None, dry_run=True) == (None, None)


@pytest.mark.parametrize("interface,dry_run", [("eth0", False), ("lo", False), (None, True)])
def test_simulation_rejects_any_interface_or_dry_run(interface, dry_run):
    with pytest.raises(ValueError):
        connection_settings(interface, simulation=True, dry_run=dry_run)


@pytest.mark.parametrize("interface,dry_run", [(None, False), (" ", False), ("eth0", True)])
def test_ambiguous_connection_is_rejected(interface, dry_run):
    with pytest.raises(ValueError):
        connection_settings(interface, dry_run=dry_run)


def test_profile_preserves_original_training_target_clamping():
    cane = load_contract(Path(__file__).with_name("policy_contract.json"))
    velocity = deepcopy(cane)
    velocity["action"]["waist_yaw_target_limit_fraction"] = None
    for contract, expected_yaw in ((cane, 2.40856), (velocity, 10 * cane["action_scale"][12])):
        core = ControlCore(contract)
        core.mode = Mode.POLICY
        core.since = 1.
        state = RobotState(core.default.copy(), np.zeros(29), np.array([1., 0., 0., 0.]),
                           np.zeros(3), 0, (0., 0., 0.), 1.)
        actions = np.zeros(29, np.float32)
        actions[12] = 10
        q, kp, kd = core.tick(1., state, PolicyResult(actions, 1., core.epoch, .001, 1))
        assert q[12] == pytest.approx(expected_yaw)
        np.testing.assert_array_equal(kp, core.kp)
        np.testing.assert_array_equal(kd, core.kd)


@pytest.mark.parametrize("entry,wrong_contract", [
    ("g1_cane_controller.py", "policy_contract_velocity.json"),
    ("g1_velocity_controller.py", "policy_contract.json"),
])
def test_independent_entries_reject_crossed_contract_before_loading_model(entry, wrong_contract):
    root = Path(__file__).resolve().parent
    result = subprocess.run(
        [sys.executable, "-E", str(root / entry), "--dry-run", "--contract", str(root / wrong_contract)],
        cwd=str(root), capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 2
    assert "Deployment entry point and contract policy_type do not match" in result.stderr
