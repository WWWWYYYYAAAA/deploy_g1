"""Nominal MuJoCo plant used by the isolated G1 DDS simulator.

This module imports neither DDS nor the controller. All joint arrays use the
contract's SDK order, resolved by joint names rather than MuJoCo actuator IDs.
The model has torque actuators; position PD is evaluated exactly once per step.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np


SIM_DOMAIN = 195
SIM_INTERFACE = "lo"
L2, UP, DOWN = 1 << 5, 1 << 12, 1 << 14


def vector(value, size=29, name="vector"):
    result = np.array(value, dtype=np.float64, copy=True)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError("%s must contain %d finite values" % (name, size))
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class MotorCommand:
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray
    enabled: np.ndarray
    received: float = 0.
    sequence: int = 0

    @classmethod
    def from_arrays(cls, q, dq, kp, kd, tau, enabled=None, received=0., sequence=0):
        values = [vector(v, name=n) for v, n in zip(
            (q, dq, kp, kd, tau), ("q", "dq", "kp", "kd", "tau"))]
        if np.any(values[2] < 0) or np.any(values[3] < 0):
            raise ValueError("Negative PD gains are not supported")
        active = vector(np.ones(29) if enabled is None else enabled, name="enabled")
        if not np.isin(active, (0, 1)).all() or not math.isfinite(received):
            raise ValueError("Invalid motor enable flags or command time")
        return cls(*values, active, float(received), int(sequence))

    @classmethod
    def damping(cls, received=0., kd=3.):
        z = np.zeros(29)
        return cls.from_arrays(z, z, z, np.full(29, kd), z, received=received)


def compute_pd(command, q, dq, limits):
    """Return requested and saturated torque in SDK joint order."""
    requested = (command.tau + command.kp * (command.q - q)
                 + command.kd * (command.dq - dq)) * command.enabled
    return requested, np.clip(requested, -limits, limits)


class DelayLine:
    """Causal timestamped sample hold, with a bounded pending queue."""
    def __init__(self, delay_seconds, capacity=8192):
        if not math.isfinite(delay_seconds) or delay_seconds < 0:
            raise ValueError("Delay must be nonnegative and finite")
        self.delay = float(delay_seconds)
        self.capacity = int(capacity)
        self.pending = deque()
        self.latest = None
        self.last_time = -math.inf
        self.dropped = 0

    def put(self, timestamp, value):
        if not math.isfinite(timestamp) or timestamp < self.last_time:
            raise ValueError("Delay samples must have monotonic finite timestamps")
        self.last_time = timestamp
        if len(self.pending) >= self.capacity:
            self.pending.popleft()
            self.dropped += 1
        self.pending.append((timestamp + self.delay, value))

    def get(self, now):
        while self.pending and self.pending[0][0] <= now:
            _, self.latest = self.pending.popleft()
        return self.latest


class G1Plant:
    """Free-base nominal training model, finite effort and optional motor lag.

    ``support=True`` enables a physical world-to-pelvis weld for startup.
    It is an artificial support, never evidence of unassisted walking stability.
    No implicit PD or gravity feedforward is added to the requested LowCmd.
    """
    def __init__(self, model_path, contract, timestep=.001, effort_scale=1.,
                 motor_tau_seconds=0., extra_damping=0., extra_friction=0.,
                 initial_foot_clearance=.002):
        import mujoco
        self.mj = mujoco
        for name, value in (("timestep", timestep), ("effort_scale", effort_scale)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("%s must be positive and finite" % name)
        for name, value in (("motor_tau", motor_tau_seconds),
                            ("extra_damping", extra_damping),
                            ("extra_friction", extra_friction)):
            if not math.isfinite(value) or value < 0:
                raise ValueError("%s must be nonnegative and finite" % name)
        self.contract = contract
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_path).resolve()))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(timestep)
        self.dt = float(timestep)
        self.motor_tau_seconds = float(motor_tau_seconds)
        names = contract["joint_names"]
        if len(names) != 29 or self.model.nu != 29:
            raise ValueError("Simulator requires exactly 29 actuated G1 joints")
        self.joint_ids = np.array([self.model.joint(n).id for n in names])
        self.qadr = self.model.jnt_qposadr[self.joint_ids].copy()
        self.vadr = self.model.jnt_dofadr[self.joint_ids].copy()
        ids = []
        for joint_id in self.joint_ids:
            matching = np.flatnonzero(self.model.actuator_trnid[:, 0] == joint_id)
            if matching.size != 1:
                raise ValueError("Each joint must have exactly one torque actuator")
            ids.append(int(matching[0]))
        self.actuator_ids = np.array(ids)
        gains = self.model.actuator_gainprm[self.actuator_ids]
        biases = self.model.actuator_biasprm[self.actuator_ids]
        gears = self.model.actuator_gear[self.actuator_ids]
        if (not np.allclose(gains[:, 0], 1.) or not np.allclose(gains[:, 1:], 0.)
                or not np.allclose(biases, 0.) or not np.allclose(gears[:, 0], 1.)
                or not np.allclose(gears[:, 1:], 0.)):
            raise ValueError("Model must have unit-gear torque actuators, without position PD")
        self.limits = vector(np.asarray(contract["effort_limits_training"]) * effort_scale)
        if np.any(self.limits <= 0):
            raise ValueError("Effort limits must be positive")
        self.model.actuator_forcelimited[self.actuator_ids] = 1
        self.model.actuator_forcerange[self.actuator_ids, 0] = -self.limits
        self.model.actuator_forcerange[self.actuator_ids, 1] = self.limits
        # Preserve additional joint force limits, if present, at the same scale.
        if hasattr(self.model, "jnt_actfrclimited"):
            active = self.joint_ids[self.model.jnt_actfrclimited[self.joint_ids] != 0]
            self.model.jnt_actfrcrange[active] *= effort_scale
        self.model.dof_damping[self.vadr] += extra_damping
        self.model.dof_frictionloss[self.vadr] += extra_friction
        self.pelvis = self.model.body("pelvis").id
        self.support_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "startup_support")
        if self.support_id < 0:
            raise ValueError("Simulation model needs a releasable startup_support weld")
        if (self.model.eq_obj1id[self.support_id] != 0
                or self.model.eq_obj2id[self.support_id] != self.pelvis):
            raise ValueError("Startup weld must have world as body1 and pelvis as body2")
        self.initial_foot_clearance = float(initial_foot_clearance)
        if not math.isfinite(self.initial_foot_clearance) or not 0 <= self.initial_foot_clearance <= .1:
            raise ValueError("Initial foot clearance must lie in [0,.1] metres")
        free = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if free.size != 1 or self.model.jnt_qposadr[free[0]] != 0:
            raise ValueError("Expected one leading free-base joint")
        self.default = vector(contract["default_joint_pos"])
        self.applied = np.zeros(29)
        self.requested = np.zeros(29)
        self.clipped = np.zeros(29)
        self.last_target = self.default.copy()
        self.last_kp = np.zeros(29)
        self.last_kd = np.zeros(29)
        self.steps = 0
        self.reset()

    def reset(self):
        self.mj.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = (0., 0., .8)
        self.data.qpos[3:7] = (1., 0., 0., 0.)
        self.data.qpos[self.qadr] = self.default
        self.data.qvel[:] = 0.
        self.data.ctrl[:] = 0.
        self.applied[:] = 0.
        self.data.eq_active[self.support_id] = False
        self.mj.mj_forward(self.model, self.data)
        floors = np.flatnonzero(self.model.geom_type == self.mj.mjtGeom.mjGEOM_PLANE)
        feet = [i for i in range(self.model.ngeom)
                if "foot" in self.model.geom(i).name and "collision" in self.model.geom(i).name
                and self.model.geom_contype[i] != 0]
        if len(floors) != 1 or not feet:
            raise ValueError("Expected one floor plane and named physical foot collision geoms")
        distances = [self.mj.mj_geomDistance(self.model, self.data, i, int(floors[0]), 1., None)
                     for i in feet]
        self.data.qpos[2] += self.initial_foot_clearance - min(distances)
        self.support_pose = self.data.qpos[:7].copy()
        self.model.eq_data[self.support_id, 3:6] = self.support_pose[:3]
        self.model.eq_data[self.support_id, 6:10] = self.support_pose[3:7]
        self.data.eq_active[self.support_id] = True
        self.mj.mj_forward(self.model, self.data)

    def _sensor(self, names, fallback):
        for name in names:
            sensor_id = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_SENSOR, name)
            if sensor_id >= 0:
                adr = self.model.sensor_adr[sensor_id]
                size = self.model.sensor_dim[sensor_id]
                return self.data.sensordata[adr:adr + size].copy()
        return np.asarray(fallback).copy()

    def step(self, command, support=False):
        self.data.eq_active[self.support_id] = bool(support)
        q, dq = self.data.qpos[self.qadr], self.data.qvel[self.vadr]
        self.requested, self.clipped = compute_pd(command, q, dq, self.limits)
        alpha = (1. if self.motor_tau_seconds == 0 else
                 -math.expm1(-self.dt / self.motor_tau_seconds))
        self.applied += alpha * (self.clipped - self.applied)
        self.applied *= command.enabled
        self.last_target = command.q.copy()
        self.last_kp, self.last_kd = command.kp.copy(), command.kd.copy()
        self.data.ctrl[self.actuator_ids] = self.applied
        self.mj.mj_step(self.model, self.data)
        # mj_step leaves derived arrays at an intermediate integration stage.
        # Refresh once so all published q/dq/IMU refer to the same final state.
        self.mj.mj_forward(self.model, self.data)
        self.steps += 1
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError("Nonfinite MuJoCo state")
        return self.sample(support)

    def sample(self, support=False):
        rotation = self.data.xmat[self.pelvis].reshape(3, 3)
        quaternion = self.data.xquat[self.pelvis].copy()
        velocity = np.zeros(6)
        self.mj.mj_objectVelocity(self.model, self.data, self.mj.mjtObj.mjOBJ_BODY,
                                 self.pelvis, velocity, 1)
        gyro = self._sensor(("imu_ang_vel", "imu_gyro"), velocity[:3])
        accel = self._sensor(("imu_lin_acc", "imu_acc"),
                             rotation.T @ -self.model.opt.gravity)
        tilt = math.acos(float(np.clip(rotation[2, 2], -1., 1.)))
        return {
            "sim_time": float(self.data.time),
            "tick": int(round(self.data.time * 1000.)) & 0xffffffff,
            "q": self.data.qpos[self.qadr].copy(),
            "dq": self.data.qvel[self.vadr].copy(),
            "ddq": self.data.qacc[self.vadr].copy(),
            "tau_est": self.data.qfrc_actuator[self.vadr].copy(),
            "quaternion": quaternion, "gyro": gyro, "accelerometer": accel,
            "root_pos": self.data.xpos[self.pelvis].copy(),
            "tilt_rad": tilt, "support": bool(support),
            "target": self.last_target.copy(), "kp": self.last_kp.copy(),
            "kd": self.last_kd.copy(), "requested_tau": self.requested.copy(),
            "applied_tau": self.applied.copy(),
            "saturated": np.abs(self.requested) > self.limits,
            "contacts": int(self.data.ncon),
        }


def gain_mode(command, contract):
    if command is None or np.all(command.kp == 0.):
        return "DAMPING"
    kp, kd = np.asarray(contract["stiffness"]), np.asarray(contract["damping"])
    if np.allclose(command.kp, 3. * kp, rtol=2e-5) and np.allclose(command.kd, 3. * kd, rtol=2e-5):
        return "DEFAULT"
    if np.allclose(command.kp, kp, rtol=2e-5) and np.allclose(command.kd, kd, rtol=2e-5):
        return "POLICY"
    return "OTHER"


def quaternion_rpy(q):
    w, x, y, z = q
    return (math.atan2(2. * (w*x + y*z), 1. - 2. * (x*x + y*y)),
            math.asin(float(np.clip(2. * (w*y - z*x), -1., 1.))),
            math.atan2(2. * (w*z + x*y), 1. - 2. * (y*y + z*z)))
