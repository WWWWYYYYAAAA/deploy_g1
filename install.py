#!/usr/bin/env python3
"""Optional dependency installer; never opens a robot connection.

Run with Linux Python 3.8 through 3.12. By default use the
standard-library venv module and pip. --uv optionally uses an installed uv.
An existing Python environment with the requirements installed needs no installer.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request


ROOT = Path(__file__).resolve().parent
DDS_VERSION = "0.10.5"
DDS_URL = "https://codeload.github.com/eclipse-cyclonedds/cyclonedds/tar.gz/refs/tags/0.10.5"
DDS_SHA256 = "ec3ec898c52b02f939a969cd1a276e219420e5e8419b21cea276db35b4821848"
PROBE = (
    "import json, sys; print(json.dumps({'version':list(sys.version_info[:2]),"
    "'prefix':sys.prefix,'base_prefix':sys.base_prefix}))"
)


def clean_environment():
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def run(arguments, *, capture=False, extra_env=None):
    env = clean_environment()
    if extra_env:
        env.update({key: str(value) for key, value in extra_env.items()})
    return subprocess.run(
        [str(arg) for arg in arguments], check=True, cwd=ROOT,
        env=env, text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )


def probe(python):
    info = json.loads(run([python, "-E", "-c", PROBE], capture=True).stdout)
    if not (3, 8) <= tuple(info["version"]) <= (3, 12):
        raise RuntimeError(f"{python}: expected Python 3.8 through 3.12")
    return info


def validate_environment(venv, expected_version=None):
    python = venv / "bin" / "python"
    if not python.exists():
        raise RuntimeError("The existing .venv has no working Python executable")
    info = probe(python)
    if expected_version is not None and tuple(info["version"]) != tuple(expected_version):
        actual = ".".join(str(part) for part in info["version"])
        requested = ".".join(str(part) for part in expected_version)
        raise RuntimeError(f"The existing environment uses Python {actual}, but this installer is running with Python {requested}")
    if Path(info["prefix"]).resolve() != venv or info["prefix"] == info["base_prefix"]:
        raise RuntimeError("The existing environment uses an incorrect Python prefix")
    marker = venv / ".g1-deploy-location"
    if marker.exists() and marker.read_text().strip() != str(venv):
        raise RuntimeError("The environment was copied or moved from another directory")
    # Detect a copied environment created before our location marker existed.
    activation = venv / "bin" / "activate"
    if activation.exists():
        for line in activation.read_text().splitlines():
            if line.startswith("VIRTUAL_ENV=") and "$" not in line:
                value = shlex.split(line.partition("=")[2])
                if value and Path(value[0]).resolve() != venv:
                    raise RuntimeError("The activation script still points to the old environment path")
                break
    return python


def binding_works(python):
    """Read/import only: never create a DDS participant or robot connection."""
    try:
        run([python, "-E", "-c", (
            "from dds_runtime import configure_native_dds; configure_native_dds(); "
            "import importlib.metadata, cyclonedds.internal; "
            "assert importlib.metadata.version('cyclonedds') == '0.10.2'"
        )], capture=True)
        return True
    except subprocess.CalledProcessError:
        return False


def check_build_tools(python):
    missing = [name for name in ("cmake", "make") if shutil.which(name) is None]
    if not any(shutil.which(name) for name in ("cc", "gcc", "clang")):
        missing.append("C compiler")
    include = Path(run([python, "-E", "-c", "import sysconfig; print(sysconfig.get_path('include'))"],
                       capture=True).stdout.strip())
    if not (include / "Python.h").is_file():
        missing.append("Python.h")
    if missing:
        version = ".".join(str(x) for x in probe(python)["version"])
        raise RuntimeError(
            "Building CycloneDDS requires " + ", ".join(missing) + ". "
            "On Debian/Ubuntu prepare: sudo apt install build-essential cmake "
            f"python{version}-dev. The installer itself does not use sudo."
        )


def valid_native_prefix(prefix):
    return ((prefix / "include/dds/dds.h").is_file()
            and (prefix / "lib/libddsc.so").is_file() and (prefix / "bin").is_dir())


def download_dds(archive):
    if archive.is_file() and hashlib.sha256(archive.read_bytes()).hexdigest() == DDS_SHA256:
        return
    temporary = archive.with_suffix(".download")
    try:
        with urllib.request.urlopen(DDS_URL, timeout=60) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != DDS_SHA256:
            raise RuntimeError("CycloneDDS source archive SHA256 mismatch")
        temporary.replace(archive)
    finally:
        if temporary.exists():
            temporary.unlink()


def extract_dds(archive, destination):
    """Python 3.8 compatible extraction of files/directories only."""
    destination = destination.resolve()
    with tarfile.open(str(archive), "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            try:
                (destination / member.name).resolve().relative_to(destination)
            except ValueError as error:
                raise RuntimeError("CycloneDDS archive contains an unsafe path") from error
            if not (member.isfile() or member.isdir()):
                raise RuntimeError("CycloneDDS archive contains a link or special file")
        bundle.extractall(str(destination), members=members)


def prepare_native_dds(venv, python):
    check_build_tools(python)
    native = venv / "native"
    prefix = native / "cyclonedds"
    marker = prefix / ".g1-dds-build.json"
    if valid_native_prefix(prefix) and marker.is_file():
        info = json.loads(marker.read_text())
        if info.get("prefix") == str(prefix) and info.get("machine") == platform.machine():
            return prefix
    native.mkdir(parents=True, exist_ok=True)
    configured = os.environ.get("CYCLONEDDS_HOME")
    external = Path(configured).expanduser().resolve() if configured else None
    # Reuse explicitly supplied native files, copying them inside this venv so
    # the deployment does not depend on that external build directory afterwards.
    if external is not None and external != prefix and valid_native_prefix(external):
        print(f"Copying native CycloneDDS from {external} into {prefix}", flush=True)
        shutil.copytree(external / "include", prefix / "include", dirs_exist_ok=True)
        (prefix / "lib").mkdir(parents=True, exist_ok=True)
        (prefix / "bin").mkdir(parents=True, exist_ok=True)
        for library in (external / "lib").glob("libddsc.so*"):
            shutil.copy2(library, prefix / "lib" / library.name)
        provenance = {"source": "CYCLONEDDS_HOME", "version": "external"}
    else:
        archive = native / f"cyclonedds-{DDS_VERSION}.tar.gz"
        print(f"Preparing native CycloneDDS {DDS_VERSION} for {platform.machine()}", flush=True)
        download_dds(archive)
        with tempfile.TemporaryDirectory(prefix="dds-build-", dir=str(native)) as temporary:
            work = Path(temporary)
            extract_dds(archive, work)
            source, build = work / f"cyclonedds-{DDS_VERSION}", work / "build"
            run(["cmake", "-S", source, "-B", build,
                 "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={prefix}",
                 "-DCMAKE_INSTALL_LIBDIR=lib", "-DBUILD_IDLC=OFF", "-DBUILD_DDSPERF=OFF",
                 "-DBUILD_TESTING=OFF", "-DBUILD_EXAMPLES=OFF", "-DENABLE_SSL=OFF", "-DENABLE_SECURITY=OFF"])
            run(["cmake", "--build", build, "--parallel", "2"])
            run(["cmake", "--install", build])
        # cyclonedds-python's prefix detection requires bin/ even without IDLC.
        (prefix / "bin").mkdir(parents=True, exist_ok=True)
        provenance = {"source": DDS_URL, "sha256": DDS_SHA256, "version": DDS_VERSION}
    if not valid_native_prefix(prefix):
        raise RuntimeError("Native CycloneDDS build did not provide headers and lib/libddsc.so")
    marker.write_text(json.dumps(dict(provenance, prefix=str(prefix), machine=platform.machine()), indent=2) + "\n")
    return prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="also install requirements-dev.txt")
    parser.add_argument("--sim", action="store_true",
                        help="also install MuJoCo for the local DDS simulator")
    parser.add_argument("--uv", action="store_true", help="use an already installed uv instead of pip")
    parser.add_argument("--build-dds", action="store_true",
                        help="build the native DDS/Python binding from source (automatic on ARM when needed)")
    parser.add_argument("--recreate", action="store_true",
                        help="back up the existing .venv and build a fresh one")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        parser.error("This deployment package requires Linux x86_64 or aarch64")
    base_python = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    base_info = probe(base_python)
    requirements = [ROOT / "requirements.txt"]
    if args.dev:
        requirements.append(ROOT / "requirements-dev.txt")
    if args.sim:
        requirements.append(ROOT / "requirements-sim.txt")
    for requirement in requirements:
        if not requirement.is_file():
            raise RuntimeError(f"Required file is missing: {requirement}")
    uv = shutil.which("uv") if args.uv else None
    if args.uv and uv is None:
        raise RuntimeError("--uv requested but uv was not found; omit --uv to use standard venv and pip")
    venv = ROOT / ".venv"
    if args.recreate and venv.exists():
        backup = ROOT / (".venv.backup-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        venv.rename(backup)
        print(f"Previous environment preserved at: {backup}", flush=True)
    if venv.exists():
        try:
            python = validate_environment(venv, base_info["version"])
        except (RuntimeError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                f"{error}. Rebuild it with: "
                + shlex.join([str(base_python), str(ROOT / "install.py"), "--recreate"])
            ) from error
    else:
        if uv:
            run([uv, "venv", "--python", base_python, venv])
        else:
            # Bootstrap pip separately to provide a useful ensurepip diagnostic.
            run([base_python, "-E", "-m", "venv", "--without-pip", venv])
        python = validate_environment(venv, base_info["version"])
    if not uv:
        try:
            run([python, "-E", "-m", "pip", "--version"], capture=True)
        except subprocess.CalledProcessError:
            try:
                run([python, "-E", "-m", "ensurepip", "--upgrade"])
            except subprocess.CalledProcessError as error:
                version = ".".join(str(x) for x in probe(base_python)["version"])
                raise RuntimeError(
                    "pip could not be bootstrapped because ensurepip/venv support is missing. "
                    f"On Debian/Ubuntu install python{version}-venv (or python3-venv), then retry. "
                    "Alternatively, if uv is already installed, rerun this installer with --uv."
                ) from error
    dds_env = None
    if args.build_dds or (platform.machine() == "aarch64" and not binding_works(python)):
        prefix = prepare_native_dds(venv, python)
        dds_env = {"CYCLONEDDS_HOME": prefix}
        # Force a local source build: an unrelated cached wheel can otherwise
        # embed a different native prefix or be incompatible with this machine.
        if uv:
            run([uv, "pip", "install", "--python", python, "--no-cache", "--no-deps",
                 "--reinstall-package", "cyclonedds", "--no-binary", "cyclonedds",
                 "cyclonedds==0.10.2"], extra_env=dds_env)
        else:
            run([python, "-E", "-m", "pip", "install", "--no-cache-dir", "--no-deps",
                 "--force-reinstall", "--no-binary=cyclonedds", "cyclonedds==0.10.2"], extra_env=dds_env)
    for requirement in requirements:
        if uv:
            run([uv, "pip", "install", "--python", python, "-r", requirement], extra_env=dds_env)
        else:
            run([python, "-E", "-m", "pip", "install", "-r", requirement], extra_env=dds_env)
    if uv:
        run([uv, "pip", "check", "--python", python])
    else:
        run([python, "-E", "-m", "pip", "check"])
    # Import/CRC validation only: no --loopback and no robot interface.
    run([python, "-E", ROOT / "check_sdk.py"])
    if args.sim:
        # Import only; never start a viewer, simulator, or DDS participant.
        run([python, "-E", "-c",
             "import mujoco; print('MuJoCo simulation dependency:', mujoco.__version__)"])
    (venv / ".g1-deploy-location").write_text(str(venv) + "\n")
    print("\nEnvironment ready. Show controller options:")
    print(shlex.join([str(python), str(ROOT / "g1_cane_controller.py"), "--help"]))
    print(shlex.join([str(python), str(ROOT / "g1_velocity_controller.py"), "--help"]))
    if args.sim:
        print("Local simulation options:")
        for entry in ("simulate_cane_g1.py", "simulate_velocity_g1.py"):
            print(shlex.join([str(python), str(ROOT / entry), "--help"]))
    print("Run the controller with your selected arguments:")
    print(shlex.join([str(python), str(ROOT / "g1_cane_controller.py")]))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"Installation failed: {error}", file=sys.stderr)
        sys.exit(1)
