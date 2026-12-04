"""FixedPose -> first-pose PD preparation -> checked motion -> active recovery."""

from __future__ import annotations

import enum
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

if __package__:
  from .policy import SDK_JOINT_NAMES, _rotation, _unit_quats
else:
  from policy import SDK_JOINT_NAMES, _rotation, _unit_quats

START, SELECT, A, B = 2, 3, 8, 9


class State(enum.Enum):
  IDLE = "waiting for Start"
  FIXEDPOSE = "FixedPose"
  LOCO_ALIGN = "LocoMode first-pose preparation (PD; no active balance)"
  LOCO_READY = "LocoMode first-pose hold (PD; press B to check and track)"
  LOCO_HANDOFF = "engaging LocoMode"
  LOCOMODE = "LocoMode (zero velocity command)"
  MIMIC = "Tracking"
  COOLDOWN = "SkillCooldown"


def smoothstep(value):
  t = np.clip(value, 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


class Deployment:
  def __init__(
    self, controller, standing, cooldown, *, stand_seconds=3.0,
    move_seconds=3.0, start_pose_tolerance=0.15,
    cooldown_seconds=1.0, handoff_seconds=0.5,
  ):
    for name, value, minimum in (
      ("stand_seconds", stand_seconds, 2.0),
      ("move_seconds", move_seconds, 2.0),
      ("cooldown_seconds", cooldown_seconds, .1),
      ("handoff_seconds", handoff_seconds, .1),
    ):
      if not np.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
      setattr(self, name, value)
    if not np.isfinite(start_pose_tolerance) or start_pose_tolerance <= 0:
      raise ValueError("start_pose_tolerance must be finite and > 0")
    self.start_pose_tolerance = start_pose_tolerance
    self.controller = controller
    self.transport = controller.transport
    self.standing, self.cooldown = standing, cooldown
    if controller.policy.dt != standing.dt or standing.dt != cooldown.dt:
      raise ValueError("motion, standing and cooldown must share the control period")
    self.dt = controller.policy.dt
    self.state = State.IDLE
    self.reason = "press Start to stand"
    self.last_keys = 0
    self.motion_ticks = 0
    self.last_command = None
    self.interrupted = False
    self.start_attempts = 0
    self.trace = deque(maxlen=1500)  # Last 30 seconds at 50 Hz; no disk I/O in tick.

  def _enter(self, state, now, reason):
    self.state, self.since, self.reason = state, now, reason

  def _send(self, q, kp, kd, sample, *, limit=True):
    q, kp, kd = [np.asarray(value, dtype=np.float32).copy() for value in (q, kp, kd)]
    if limit:
      # Bound the PD torque proxy, rather than clipping q_sp to joint limits.
      torque = np.clip(kp * (q - sample.q) - kd * sample.dq,
                       -self.standing.effort, self.standing.effort)
      np.divide(torque + kd * sample.dq, kp, out=q, where=kp > 0)
      q[kp > 0] += sample.q[kp > 0]
    self.transport.send(q, kp, kd)
    self.last_command = (q.copy(), kp.copy(), kd.copy())

  def _balance(self, policy, sample):
    return policy.step(sample.q, sample.dq, sample.quat, sample.gyro)

  def return_to_standing(self, now, sample, reason):
    if self.state not in (State.MIMIC, State.LOCO_ALIGN, State.LOCO_READY):
      return
    self.initial = tuple(value.copy() for value in self.last_command)
    self.cooldown.reset()
    self.standing.reset()
    self.controller.reset()
    self.motion_ticks = 0
    self._enter(State.COOLDOWN, now, reason)

  def _prepare_first_pose(self, now):
    self.initial = tuple(value.copy() for value in self.last_command)
    self.controller.reset()
    self._enter(State.LOCO_ALIGN, now, "A: moving all joints to motion frame 0 using PD, not policy inference")

  def _start_pose_error(self, sample):
    errors = np.abs(sample.q - self.controller.start_q)
    worst = int(np.argmax(errors))
    failures = []
    if errors[worst] > self.start_pose_tolerance:
      failures.append(
        f"{SDK_JOINT_NAMES[worst]} error {errors[worst]:.3f} rad "
        f"> {self.start_pose_tolerance:.3f} rad"
      )
    speed = float(np.max(np.abs(sample.dq)))
    if speed > .5:
      failures.append(f"joint speed {speed:.3f} rad/s > 0.500 rad/s")
    angular_speed = float(np.linalg.norm(sample.gyro))
    if angular_speed > .5:
      failures.append(f"pelvis angular speed {angular_speed:.3f} rad/s > 0.500 rad/s")
    gravity_error = float(np.linalg.norm(
      _rotation(_unit_quats(sample.quat))[2] - self.controller.policy._reference_rot[0, 2]
    ))
    if gravity_error > .35:
      failures.append(f"gravity direction error {gravity_error:.3f} > 0.350")
    return "; ".join(failures)

  def tick(self, now):
    sample = self.transport.snapshot()
    rising = sample.buttons & ~self.last_keys
    self.last_keys = sample.buttons
    before, frame = self.state.name, self.controller.frame
    try:
      self._tick(now, sample, rising)
    finally:
      self._record(now, sample, before, frame)

  def _tick(self, now, sample, rising):
    # Validate emergency/native faults before processing any normal button.
    self.controller.checked_state(sample)
    rejection = None
    tilt = _rotation(_unit_quats(sample.quat))[2, 2]
    if self.state not in (State.IDLE, State.MIMIC) and tilt < 0.5:
      raise RuntimeError("too tilted for standing/recovery; emergency damping")
    if rising & (1 << A):
      if self.state == State.FIXEDPOSE:
        if now - self.since >= self.stand_seconds:
          self._prepare_first_pose(now)
        else:
          self.reason = "FixedPose still moving; release and press A after completion"
      elif self.state == State.LOCOMODE:
        self._prepare_first_pose(now)
      else:
        self.return_to_standing(now, sample, "A requested normal stop")
    if rising & (1 << START) and self.state == State.IDLE:
      if tilt < 0.5:
        raise RuntimeError("Start requires an upright supported robot")
      self.initial_q = sample.q.copy()
      self.standing.reset()
      self._enter(State.FIXEDPOSE, now, "moving to the fixed pose; then press A to prepare motion frame 0")
    elif rising & (1 << B) and self.state in (State.LOCO_ALIGN, State.LOCO_READY, State.LOCOMODE):
      # A and B together must not re-start a motion on a stop request.
      if not sample.buttons & (1 << A):
        self.start_attempts += 1
        if self.state == State.LOCO_ALIGN:
          error = "first-pose interpolation is still in progress"
        elif self.state == State.LOCOMODE:
          error = "active balance has not prepared frame 0; press A to prepare"
        else:
          error = self._start_pose_error(sample)
        if error:
          self.reason = f"B check #{self.start_attempts} rejected: {error}; keeping current mode"
          rejection = self.reason
        else:
          self.controller.reset()
          self.motion_ticks = 0
          self._enter(State.MIMIC, now, "B: first-pose check passed; tracking from frame 0")
    if self.state == State.IDLE:
      zero = np.zeros(29, dtype=np.float32)
      self._send(zero, zero, zero, sample, limit=False)
    elif self.state == State.FIXEDPOSE:
      alpha = smoothstep((now - self.since) / self.stand_seconds)
      q = (1 - alpha) * self.initial_q + alpha * self.standing.default_q
      self._send(q, alpha * self.standing.kp, alpha * self.standing.kd, sample)
      if now - self.since >= self.stand_seconds:
        self.reason = "fixed pose reached; press A for LocoMode first-pose preparation (PD)"
    elif self.state == State.LOCO_ALIGN:
      alpha = smoothstep((now - self.since) / self.move_seconds)
      q = (1 - alpha) * self.initial[0] + alpha * self.controller.start_q
      kp = (1 - alpha) * self.initial[1] + alpha * self.standing.kp
      kd = (1 - alpha) * self.initial[2] + alpha * self.standing.kd
      self._send(q, kp, kd, sample)
      if now - self.since >= self.move_seconds:
        self._enter(State.LOCO_READY, now, rejection or "holding motion frame 0 with PD; press B to check measured pose")
    elif self.state == State.LOCO_READY:
      self._send(self.controller.start_q, self.standing.kp, self.standing.kd, sample)
    elif self.state == State.LOCOMODE:
      q = self._balance(self.standing, sample)
      self._send(q, self.standing.kp, self.standing.kd, sample)
    elif self.state == State.MIMIC:
      if self.motion_ticks >= self.controller.policy.num_frames:
        self.return_to_standing(now, sample, "motion complete")
        self._recover(now, sample)
      else:
        result = self.controller.step(sample)
        self.last_command = (
          result.target_q_sdk.copy(), self.controller.kp.copy(), self.controller.kd.copy(),
        )
        self.motion_ticks += 1
    elif self.state == State.COOLDOWN:
      self._recover(now, sample)
    elif self.state == State.LOCO_HANDOFF:
      alpha = smoothstep((now - self.since) / self.handoff_seconds)
      if self.handoff_from_cooldown:
        recovery = self._balance(self.cooldown, sample)
        recovery[15:] = self.standing.default_q[15:]
        initial_kp, initial_kd = self.cooldown.kp, self.cooldown.kd
      else:
        recovery, initial_kp, initial_kd = self.initial
      standing = self._balance(self.standing, sample)
      q = (1 - alpha) * recovery + alpha * standing
      kp = (1 - alpha) * initial_kp + alpha * self.standing.kp
      kd = (1 - alpha) * initial_kd + alpha * self.standing.kd
      self._send(q, kp, kd, sample)
      if now - self.since >= self.handoff_seconds:
        self._enter(State.LOCOMODE, now, "active balance; press A to prepare motion frame 0 again")

  def _recover(self, now, sample):
    if _rotation(_unit_quats(sample.quat))[2, 2] < 0.5:
      raise RuntimeError("too tilted for standing/recovery; emergency damping")
    elapsed = now - self.since
    alpha = smoothstep(elapsed / self.cooldown_seconds)
    beta = smoothstep(elapsed / min(self.cooldown_seconds, self.handoff_seconds))
    target = self._balance(self.cooldown, sample)
    # Reference SkillCooldown: 15-DoF lower-body/waist recovery policy,
    # while the arms return to the standing posture.
    q = (1 - beta) * self.initial[0] + beta * target
    q[15:] = (1 - alpha) * self.initial[0][15:] + alpha * self.standing.default_q[15:]
    kp = (1 - beta) * self.initial[1] + beta * self.cooldown.kp
    kd = (1 - beta) * self.initial[2] + beta * self.cooldown.kd
    self._send(q, kp, kd, sample)
    if elapsed >= self.cooldown_seconds:
      self.handoff_from_cooldown = True
      self._enter(State.LOCO_HANDOFF, now, "blending SkillCooldown into LocoMode")

  def _record(self, now, sample, before, frame):
    command = self.last_command or tuple(np.full(29, np.nan) for _ in range(3))
    self.trace.append(dict(
      time=now, state_before=before, state_after=self.state.name, motion_frame=frame,
      reason=self.reason,
      buttons=sample.buttons, state_age=sample.age, stop_reason=sample.stop_reason,
      q=np.asarray(sample.q).copy(), dq=np.asarray(sample.dq).copy(),
      quat=np.asarray(sample.quat).copy(), gyro=np.asarray(sample.gyro).copy(),
      target_q=command[0].copy(), kp=command[1].copy(), kd=command[2].copy(),
    ))

  def save_trace(self, path, metadata=None):
    if not self.trace:
      return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {key: np.asarray([row[key] for row in self.trace]) for key in self.trace[0]}
    data["metadata_json"] = np.asarray(json.dumps(metadata or {}, default=str))
    np.savez_compressed(path, **data)
    print(f"Deployment trace saved to {path}", flush=True)

  def run(self):
    deadline = time.monotonic()
    previous = None
    while True:
      try:
        self.tick(time.monotonic())
        status = (self.state, self.reason)
        if status != previous:
          print(f"{self.state.value}: {self.reason}", flush=True)
          previous = status
        deadline += self.dt
        remaining = deadline - time.monotonic()
        if remaining < -self.dt:
          raise RuntimeError("deployment missed its control deadline by more than one period")
        time.sleep(max(0.0, remaining))
      except KeyboardInterrupt:
        if self.interrupted or self.state == State.IDLE:
          raise
        self.interrupted = True
        sample = self.controller.checked_state()
        self.return_to_standing(time.monotonic(), sample, "Ctrl-C requested normal stop")
        print(
          "Normal stop requested; FixedPose/LocoMode continues if already active. "
          "Ctrl-C again or select exits in damping; support the robot before exiting.",
          flush=True,
        )
        deadline = time.monotonic()
