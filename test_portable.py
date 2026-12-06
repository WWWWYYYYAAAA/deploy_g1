"""Check the files needed when only this deployment directory is cloned."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1_cane_controller import MODEL


@pytest.mark.parametrize("name", ("onnx", "torchscript", "env_yaml", "agent_yaml"))
def test_bundled_models_and_training_configs_match_contract(name):
    contract = json.loads((HERE / "policy_contract.json").read_text())
    source = contract["sources"][name]
    path = HERE / source["path"]
    path.resolve().relative_to(HERE)  # Raises ValueError if the path escapes the package.
    assert not path.is_symlink()
    assert path.is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]


@pytest.mark.parametrize("name", ("onnx", "env_yaml", "agent_yaml"))
def test_velocity_bundled_sources_match_independent_contract(name):
    contract = json.loads((HERE / "policy_contract_velocity.json").read_text())
    source = contract["sources"][name]
    path = HERE / source["path"]
    path.resolve().relative_to(HERE)
    assert not path.is_symlink()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]


def test_default_model_and_sdk_are_inside_the_deployment_directory():
    assert MODEL == HERE / "models" / "policy_model_20000.onnx"
    sdk = HERE / "vendor" / "unitree_sdk2_python"
    for name in ("LICENSE", "setup.py", "pyproject.toml", "unitree_sdk2py/core/channel.py",
                 "unitree_sdk2py/utils/lib/crc_amd64.so", "unitree_sdk2py/utils/lib/crc_aarch64.so"):
        assert (sdk / name).is_file()


@pytest.mark.parametrize("entry", ("g1_cane_controller.py", "g1_velocity_controller.py"))
def test_launch_from_foreign_cwd_ignores_host_pythonpath(tmp_path, entry):
    poison = tmp_path / "unrelated host python"
    poison.mkdir()
    (poison / "numpy.py").write_text("raise RuntimeError('host PYTHONPATH leaked')\n")
    env = dict(os.environ, PYTHONPATH=str(poison))
    result = subprocess.run([sys.executable, "-E", str(HERE / entry), "--help"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "interface" in result.stdout and "--dry-run" in result.stdout
    assert "--interface" not in result.stdout


@pytest.mark.parametrize("arguments, message", (
    ([], "Provide the network interface"),
    (["enp3s0", "--dry-run"], "cannot be combined"),
    ([""], "must not be empty"),
    (["enp3s0", "--model", "missing-model.onnx"], "Model not found"),
))
def test_cli_requires_one_explicit_mode_before_any_robot_connection(tmp_path, arguments, message):
    # The missing model stops the valid positional-interface case before DDS.
    result = subprocess.run([sys.executable, "-E", str(HERE / "g1_cane_controller.py"), *arguments],
                            cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert result.returncode == 2
    assert message in result.stderr
