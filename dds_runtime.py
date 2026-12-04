"""Select the DDS library built for this interpreter, before importing SDK2."""
import json
import os
from pathlib import Path
import platform
import sys


def configure_native_dds():
    """No-op for binary wheels; source installs use their local native prefix."""
    prefix = Path(sys.prefix).resolve() / "native" / "cyclonedds"
    marker = prefix / ".g1-dds-build.json"
    if not marker.is_file():
        return None
    info = json.loads(marker.read_text())
    if info.get("prefix") != str(prefix) or info.get("machine") != platform.machine():
        raise RuntimeError("Native DDS environment was moved or belongs to another architecture; rerun install.py --recreate")
    if not (prefix / "lib" / "libddsc.so").is_file():
        raise RuntimeError("Local native CycloneDDS library is missing; rerun install.py --build-dds")
    os.environ["CYCLONEDDS_HOME"] = str(prefix)
    return prefix
