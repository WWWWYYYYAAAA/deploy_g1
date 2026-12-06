"""Installer architecture selection and local native DDS loader checks."""
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dds_runtime
import install


@pytest.mark.parametrize("machine,binding_present,force,source_build", (
    ("aarch64", False, False, True),
    ("aarch64", True, False, False),
    ("x86_64", False, False, False),
    ("x86_64", True, True, True),
))
def test_installer_selects_native_source_only_when_needed(tmp_path, monkeypatch,
                                                        machine, binding_present, force, source_build):
    (tmp_path / "requirements.txt").touch()
    venv = tmp_path / ".venv"
    venv.mkdir()
    python = venv / "bin/python"
    prefix = venv / "native/cyclonedds"
    commands, prepared = [], []
    monkeypatch.setattr(install, "ROOT", tmp_path)
    monkeypatch.setattr(install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(install.platform, "machine", lambda: machine)
    monkeypatch.setattr(install, "probe", lambda executable: {"version": [3, 8]})
    monkeypatch.setattr(install, "validate_environment", lambda *args: python)
    monkeypatch.setattr(install, "binding_works", lambda executable: binding_present)
    monkeypatch.setattr(install.shutil, "which", lambda name: "/bin/uv")
    monkeypatch.setattr(install, "prepare_native_dds", lambda *args: prepared.append(args) or prefix)
    monkeypatch.setattr(install, "run", lambda args, **kwargs: commands.append((args, kwargs)) or SimpleNamespace(stdout=""))
    monkeypatch.setattr(sys, "argv", ["install.py", "--uv"] + (["--build-dds"] if force else []))
    install.main()
    assert bool(prepared) is source_build
    builds = [(args, kwargs) for args, kwargs in commands if "--no-binary" in args]
    assert bool(builds) is source_build
    if source_build:
        args, kwargs = builds[0]
        assert "--no-cache" in args and "--reinstall-package" in args
        assert kwargs["extra_env"]["CYCLONEDDS_HOME"] == prefix


def test_installer_rejects_reusing_python310_environment_for_python38(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/python").touch()
    monkeypatch.setattr(install, "probe", lambda executable: {"version": [3, 10]})
    with pytest.raises(RuntimeError, match="Python 3.10.*Python 3.8"):
        install.validate_environment(tmp_path, [3, 8])


@pytest.mark.parametrize("with_sim", (False, True))
def test_simulation_dependencies_are_opt_in_and_validation_never_launches_dds(
        tmp_path, monkeypatch, with_sim):
    (tmp_path / "requirements.txt").touch()
    if with_sim:
        (tmp_path / "requirements-sim.txt").write_text("mujoco==3.2.3\n")
    venv = tmp_path / ".venv"
    venv.mkdir()
    python = venv / "bin/python"
    commands = []
    monkeypatch.setattr(install, "ROOT", tmp_path)
    monkeypatch.setattr(install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(install, "probe", lambda executable: {"version": [3, 8]})
    monkeypatch.setattr(install, "validate_environment", lambda *args: python)
    monkeypatch.setattr(install.shutil, "which", lambda name: "/bin/uv")
    monkeypatch.setattr(install, "run", lambda args, **kwargs:
                        commands.append([str(arg) for arg in args]) or SimpleNamespace(stdout=""))
    monkeypatch.setattr(sys, "argv", ["install.py", "--uv"] + (["--sim"] if with_sim else []))
    install.main()
    extra_requirements = str(tmp_path / "requirements-sim.txt")
    assert any(extra_requirements in command for command in commands) is with_sim
    assert any("import mujoco;" in " ".join(command) for command in commands) is with_sim
    assert not any("--loopback" in command or "--sim" in command for command in commands)
    assert not any(str(tmp_path / "simulate_g1.py") in command for command in commands)


@pytest.mark.parametrize("entry_name,is_link", (("../outside", False), ("/absolute", False), ("link", True)))
def test_source_archive_rejects_escaping_paths_and_links(tmp_path, entry_name, is_link):
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(str(archive), "w:gz") as bundle:
        entry = tarfile.TarInfo(entry_name)
        if is_link:
            entry.type, entry.linkname = tarfile.SYMTYPE, "/tmp/outside"
            bundle.addfile(entry)
        else:
            entry.size = 1
            bundle.addfile(entry, io.BytesIO(b"x"))
    with pytest.raises(RuntimeError, match="unsafe path|link or special file"):
        install.extract_dds(archive, tmp_path / "source")


def test_native_runtime_uses_only_current_environment_and_rejects_moved_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(dds_runtime.platform, "machine", lambda: "aarch64")
    monkeypatch.setenv("CYCLONEDDS_HOME", "/old/system/dds")
    assert dds_runtime.configure_native_dds() is None
    prefix = tmp_path / "native/cyclonedds"
    (prefix / "lib").mkdir(parents=True)
    (prefix / "lib/libddsc.so").touch()
    marker = prefix / ".g1-dds-build.json"
    marker.write_text(json.dumps({"prefix": str(prefix), "machine": "aarch64"}))
    assert dds_runtime.configure_native_dds() == prefix
    assert install.os.environ["CYCLONEDDS_HOME"] == str(prefix)
    marker.write_text(json.dumps({"prefix": "/moved/environment", "machine": "aarch64"}))
    with pytest.raises(RuntimeError, match="moved"):
        dds_runtime.configure_native_dds()


def test_source_archive_integrity_is_checked_before_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(install.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"wrong source"))
    with pytest.raises(RuntimeError, match="SHA256"):
        install.download_dds(tmp_path / "source.tar.gz")
    assert not (tmp_path / "source.tar.gz").exists()
