"""Offline log analysis regressions: no DDS participant, SDK, or inference."""
import csv
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import analyze_log
from policy_log import decode_record, encode_record
from raw_sdk_log import LOWCMD_SIZE, LOWSTATE_SIZE
from runtime_log import encode_send_record, encode_state_record


def packet_state():
    data = bytearray(LOWSTATE_SIZE)
    struct.pack_into("<2I2B2xI", data, 0, 1, 2, 0, 5, 123)
    struct.pack_into("<13fh2x", data, 16, 1., 0., 0., 0., .1, .2, .3,
                     0., 0., 9.81, 0., 0., 0., 30)
    for i in range(35):
        struct.pack_into("<B3x4f2hf7I", data, 72 + 56*i,
                         1, float(i), float(i)/10, 0., float(i)/2,
                         30, 31, 48., 0, 0, 0, 0, 0, 0, 0)
    return bytes(data)


def packet_cmd():
    data = bytearray(LOWCMD_SIZE)
    struct.pack_into("<2B2x", data, 0, 0, 5)
    for i in range(35):
        struct.pack_into("<B3x5fI", data, 4 + 28*i, 1, .2, 0., 0., 40., 2., 0)
    return bytes(data)


def send(stamp, success=True, simulated=False, attempted=True, seq=1):
    return encode_send_record(packet_cmd() if attempted and not simulated else None,
        write_started=stamp-.0001, write_finished=stamp, command_sequence=seq,
        epoch=2, generation=0, mode=2, success=success, simulated=simulated,
        write_attempted=attempted, state_received=stamp-.001, command_sampled=stamp-.001,
        command_produced=stamp-.0005 if seq else 0., work_seconds=.0002,
        prepare_seconds=.00002, write_seconds=.00008, wake_lateness=.00001, missed_slots=2)


def control(stamp, epoch=2, command=.4, nan=False):
    meta = {"mode": 2, "reason": "policy", "epoch": epoch, "generation": 0,
            "inference_epoch": epoch, "received": stamp-.002, "produced": stamp,
            "infer_started": stamp-.0015, "infer_finished": stamp-.0005,
            "model_started": stamp-.001, "model_finished": stamp-.0005,
            "command_sequence": 3, "discarded": False}
    arrays = {"q": np.zeros(29), "dq": np.ones(29), "target_q": np.full(29, .2),
              "kp": np.full(29, 40.), "kd": np.full(29, 2.),
              "quaternion": np.array([1., 0., 0., 0.]), "gyro": np.zeros(3),
              "axes": np.array([0., .5, 0.]), "command": np.array([command, 0., 0., 0.]),
              "actions": np.ones(29), "obs": np.zeros((1,1164)),
              "cache_before": np.zeros((1,90,55)), "cache_after": np.ones((1,90,55)),
              "h_before": np.zeros((1,1,350)), "h_after": np.ones((1,1,350)),
              "height_before": np.zeros((1,160)), "height_after": np.ones((1,160))}
    if nan:
        arrays["obs"][0,0] = np.nan
        arrays["cache_after"][0,1,2] = np.inf
    return encode_record(meta, arrays)


def record(source, sequence, kind, payload, time=10.):
    return {"source": source, "sequence": sequence, "kind": kind,
            "payload": payload, "timestamp_ns": int(time*1e9)}


def prepare(tmp_path, monkeypatch, records, summary=None, generator=None):
    metadata = {"git_commit": "abc123", "simulated": False,
                "contract": {"effort_limits_training": [10.]*29}}
    (tmp_path/"manifest.json").write_text(json.dumps({"format_version":1,"metadata":metadata}))
    if summary is None:
        counts = {}
        for r in records:
            counts[r["source"]] = counts.get(r["source"],0) + 1
        summary = {"completed":True,"healthy":True,"errors":[],
                   "sources":{name:{"written":count,"dropped":0,"unwritten":0}
                              for name,count in counts.items()}}
    (tmp_path/"summary.json").write_text(json.dumps(summary))
    monkeypatch.setitem(sys.modules, "flight_recorder", SimpleNamespace(
        iter_records=generator or (lambda directory: iter(records))))
    return tmp_path


def test_success_rates_are_actual_sdk_success_not_simulation_or_failed_attempts(tmp_path, monkeypatch):
    records = [record("send", i+1, "send", payload, 10.+i*.002) for i,payload in enumerate((
        send(10.), send(10.002), send(10.004,False,True,False),
        send(10.006,False), send(10.008,False,False,False)))]
    prepare(tmp_path, monkeypatch, records)
    result = analyze_log.analyze(tmp_path)
    assert result["integrity"]["complete"]
    assert result["rates"]["successful_sdk_writes"]["count"] == 2
    assert result["rates"]["successful_sdk_writes"]["hz"] == pytest.approx(500.)
    assert result["simulated_send_records"] == 1
    assert result["failed_sdk_write_records"] == 1
    assert result["command_preparation_failures"] == 1
    assert result["array_metrics"]["sent.kp"]["shape"] == [35]


def test_cross_source_poll_order_cannot_mix_policy_tracking_state_and_raw_state(tmp_path, monkeypatch):
    records = [record("policy",1,"policy_step",control(10.)),
               record("policy",2,"policy_step",control(10.02),10.02),
               record("state",1,"state",encode_state_record(packet_state(),9.99,0),9.99),
               record("state",2,"state",encode_state_record(packet_state(),9.992,0),9.992)]
    prepare(tmp_path, monkeypatch, records)
    result = analyze_log.analyze(tmp_path, tmp_path/"timeline.csv")
    assert result["integrity"]["complete"]
    assert result["policy_active_hz"] == pytest.approx(50.)
    assert result["array_metrics"]["control.nominal_pd_torque"]["max_abs"] == pytest.approx(6.)
    assert result["array_metrics"]["control.tracking_error"]["max_abs"] == pytest.approx(.2)
    assert result["array_metrics"]["state.tau_est"]["per_element_max_abs"][-1] == 17.
    assert result["scalar_metrics"]["policy.model_call_ms"]["max"] == pytest.approx(.5)
    rows=list(csv.DictReader((tmp_path/"timeline.csv").open()))
    assert len(rows)==2 and float(rows[0]["q28"])==0.
    assert float(rows[0]["nominal_pd28"])==pytest.approx(6.)


def test_nonfinite_observation_and_memory_are_reported_without_nan_json(tmp_path, monkeypatch):
    prepare(tmp_path, monkeypatch, [record("policy",1,"policy_step",control(10.,nan=True))])
    result=analyze_log.analyze(tmp_path)
    assert result["array_metrics"]["control.obs"]["nonfinite_elements"]==1
    assert result["array_metrics"]["control.cache_after"]["nonfinite_elements"]==1
    json.dumps(result,allow_nan=False)


def test_missing_and_reordered_records_cannot_be_marked_complete(tmp_path, monkeypatch):
    records=[record("send",2,"send",send(10.)),record("send",2,"send",send(10.002))]
    prepare(tmp_path,monkeypatch,records)
    result=analyze_log.analyze(tmp_path)
    assert not result["integrity"]["complete"]
    assert result["integrity"]["sequence_gaps"]["send"]==1
    assert result["integrity"]["sequence_order_errors"]["send"]==1


def test_truncated_archive_keeps_prior_analysis_and_reports_incomplete(tmp_path, monkeypatch):
    def stream(directory):
        yield record("send",1,"send",send(10.))
        raise EOFError("truncated gzip")
    prepare(tmp_path,monkeypatch,[],generator=stream)
    result=analyze_log.analyze(tmp_path)
    assert result["rates"]["successful_sdk_writes"]["count"]==1
    assert not result["integrity"]["complete"]
    assert any("truncated gzip" in issue for issue in result["integrity"]["issues"])


def test_policy_pauses_do_not_reduce_within_epoch_frequency_and_damping_age_is_excluded(tmp_path, monkeypatch):
    records=[record("policy",1,"policy_step",control(10.)),
             record("policy",2,"policy_step",control(10.02),10.02),
             record("policy",3,"policy_step",control(20.,epoch=4),20.),
             record("policy",4,"policy_step",control(20.02,epoch=4),20.02),
             record("send",1,"send",send(20.,seq=0),20.)]
    prepare(tmp_path,monkeypatch,records)
    result=analyze_log.analyze(tmp_path)
    assert result["policy_active_hz"]==pytest.approx(50.)
    assert result["rates"]["completed_model_calls"]["hz"]<1.
    assert "send.target_age_seconds" not in result["scalar_metrics"]


def test_no_summary_no_normal_shutdown_claim_and_cli_exit_status(tmp_path, monkeypatch):
    prepare(tmp_path,monkeypatch,[])
    (tmp_path/"summary.json").unlink()
    assert analyze_log.main([str(tmp_path),"--timeline"])==1
    result=json.loads((tmp_path/"analysis.json").read_text())
    assert not result["integrity"]["complete"]
    assert (tmp_path/"timeline.csv").exists()


def test_module_has_no_sdk_or_model_imports():
    import ast
    tree=ast.parse(Path(analyze_log.__file__).read_text())
    names=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node,ast.ImportFrom):
            names.append(node.module or "")
    assert not any(name.startswith(("unitree", "g1_cane_controller", "onnxruntime", "torch", "pickle")) for name in names)


def test_velocity_timeline_accepts_three_commands_and_no_recurrent_memory(tmp_path, monkeypatch):
    meta, arrays = decode_record(control(10.))
    arrays["command"] = np.array([.2, 0., 0.], dtype=np.float32)
    arrays["obs"] = np.zeros((1, 98), np.float32)
    arrays = {k: v for k, v in arrays.items() if not k.startswith(("cache_", "h_", "height_"))}
    prepare(tmp_path, monkeypatch, [record("policy", 1, "policy_step", encode_record(meta, arrays))])
    result = analyze_log.analyze(tmp_path, tmp_path / "timeline.csv")
    assert result["integrity"]["complete"]
    with (tmp_path / "timeline.csv").open() as source:
        row = next(csv.DictReader(source))
    assert float(row["vx"]) == pytest.approx(.2)
    assert row["waist"] == ""
