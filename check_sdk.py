#!/usr/bin/env python3
"""Check imports, G1 IDL/CRC, and optionally isolated localhost DDS.

The optional loopback uses domain 191, interface lo, and a unique non-robot
topic. It does not initialize MotionSwitcher or publish rt/lowcmd.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import threading
import time
import uuid
from dds_runtime import configure_native_dds

configure_native_dds()

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor" / "unitree_sdk2_python"))


def check_imports() -> dict:
    import cv2
    import cyclonedds.internal
    import numpy as np
    import onnxruntime as ort
    import unitree_sdk2py
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
        MotionSwitcherClient,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    sdk_expected = Path(__file__).resolve().parent / "vendor" / "unitree_sdk2_python" / "unitree_sdk2py"
    sdk_loaded = Path(unitree_sdk2py.__file__).resolve().parent
    if sdk_loaded != sdk_expected:
        raise RuntimeError(f"Wrong SDK imported: {sdk_loaded}; expected {sdk_expected}")
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("This deployment supports Linux x86_64/aarch64 CRC libraries")
    if not (3, 8) <= sys.version_info[:2] <= (3, 12):
        raise RuntimeError("Expected Python 3.8 through 3.12")
    crc_libraries = [sdk_expected / "utils" / "lib" / name
                     for name in ("crc_amd64.so", "crc_aarch64.so")]
    if not all(path.is_file() for path in crc_libraries):
        raise RuntimeError("Vendored SDK is missing a CRC shared library")
    versions = {
        package: importlib.metadata.version(package)
        for package in (
            "cyclonedds", "numpy", "onnxruntime", "opencv-python", "PyYAML"
        )
    }
    versions["unitree_sdk2py"] = "1.0.1 (bundled source; no pip installation required)"
    if versions["cyclonedds"] != "0.10.2":
        raise RuntimeError("SDK2 requires cyclonedds==0.10.2")
    command = unitree_hg_msg_dds__LowCmd_()
    assert len(command.motor_cmd) == 35
    command.crc = CRC().Crc(command)
    restored = LowCmd_.deserialize(command.serialize())
    if restored.crc != CRC().Crc(restored):
        raise RuntimeError("G1 LowCmd CRC/IDL roundtrip failed")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    assert ort.get_available_providers().count("CPUExecutionProvider") == 1
    return {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "sdk_source": str(sdk_loaded),
        "platform": f"{platform.system()} {platform.machine()}",
        "bundled_crc_libraries": [str(path) for path in crc_libraries],
        "versions": versions,
        "dds_native_library": str(cyclonedds.internal.DDS._dll_handle._name),
        "g1_idl_crc_roundtrip": "PASS",
        "onnx_cpu_provider": "PASS",
        "onnx_intra_op_threads": options.intra_op_num_threads,
        "onnx_inter_op_threads": options.inter_op_num_threads,
    }


def check_loopback() -> dict:
    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    domain = 191
    topic = "g1_deploy_sdk_check_" + uuid.uuid4().hex
    received = threading.Event()
    errors = []

    def handler(message):
        if message.crc != CRC().Crc(message):
            errors.append("CRC mismatch")
        received.set()

    ChannelFactoryInitialize(domain, "lo")
    subscriber = ChannelSubscriber(topic, LowCmd_)
    subscriber.Init(handler, 1)
    publisher = ChannelPublisher(topic, LowCmd_)
    publisher.Init()
    command = unitree_hg_msg_dds__LowCmd_()
    command.crc = CRC().Crc(command)
    try:
        deadline = time.monotonic() + 5.0
        while not received.is_set() and time.monotonic() < deadline:
            if not publisher.Write(command):
                raise RuntimeError("DDS loopback write failed")
            received.wait(0.05)
        if not received.is_set():
            raise RuntimeError("DDS loopback timed out")
        if errors:
            raise RuntimeError(errors[0])
    finally:
        publisher.Close()
        subscriber.Close()
    return {"status": "PASS", "domain": domain, "interface": "lo", "topic": topic}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loopback", action="store_true", help="also verify DDS on lo/domain 191")
    args = parser.parse_args()
    result = check_imports()
    if args.loopback:
        result["dds_loopback"] = check_loopback()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
