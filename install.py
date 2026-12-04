#!/usr/bin/env python3
"""Optional dependency installer; never opens a robot connection.

Run with Linux Python 3.10 (validated), 3.11, or 3.12. By default use the
standard-library venv module and pip. --uv optionally uses an installed uv.
An existing Python environment with the requirements installed needs no installer.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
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


def run(arguments, *, capture=False):
    return subprocess.run(
        [str(arg) for arg in arguments], check=True, cwd=ROOT,
        env=clean_environment(), text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )


def probe(python):
    info = json.loads(run([python, "-E", "-c", PROBE], capture=True).stdout)
    if not (3, 10) <= tuple(info["version"]) <= (3, 12):
        raise RuntimeError(f"{python}: expected Python 3.10, 3.11, or 3.12")
    return info


def validate_environment(venv):
    python = venv / "bin" / "python"
    if not python.exists():
        raise RuntimeError("The existing .venv has no working Python executable")
    info = probe(python)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="also install requirements-dev.txt")
    parser.add_argument("--uv", action="store_true", help="use an already installed uv instead of pip")
    parser.add_argument("--recreate", action="store_true",
                        help="back up the existing .venv and build a fresh one")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        parser.error("This deployment package requires Linux x86_64 or aarch64")
    base_python = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    probe(base_python)
    requirements = [ROOT / "requirements.txt"]
    if args.dev:
        requirements.append(ROOT / "requirements-dev.txt")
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
            python = validate_environment(venv)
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
        python = validate_environment(venv)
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
    for requirement in requirements:
        if uv:
            run([uv, "pip", "install", "--python", python, "-r", requirement])
        else:
            run([python, "-E", "-m", "pip", "install", "-r", requirement])
    if uv:
        run([uv, "pip", "check", "--python", python])
    else:
        run([python, "-E", "-m", "pip", "check"])
    # Import/CRC validation only: no --loopback and no robot interface.
    run([python, "-E", ROOT / "check_sdk.py"])
    (venv / ".g1-deploy-location").write_text(str(venv) + "\n")
    print("\nEnvironment ready. Show controller options:")
    print(shlex.join([str(python), str(ROOT / "g1_cane_controller.py"), "--help"]))
    print("Run the controller with your selected arguments:")
    print(shlex.join([str(python), str(ROOT / "g1_cane_controller.py")]))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"Installation failed: {error}", file=sys.stderr)
        sys.exit(1)
