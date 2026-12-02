"""Run a mjlab SuperMimic motion actor through the native Unitree SDK2 bridge."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

if __package__:
  from .cpp_transport import STOP_REASONS, CppTransport
  from .policy import MotionPolicy, _rotation, _unit_quats
else:
  from cpp_transport import STOP_REASONS, CppTransport
  from policy import MotionPolicy, _rotation, _unit_quats

START, SELECT, A, B = 2, 3, 8, 9
STATE_TIMEOUT = 0.1
MAX_TILT_ERROR = 0.8  # mjlab bad_anchor_ori: difference of projected gravity z.


class Stop(RuntimeError):
  """Latched stop, followed by native damping."""


class Controller:
  def __init__(self, policy, transport, *, odom_velocity_frame=None):
    self.policy, self.transport = policy, transport
    if policy.actor_obs == "rep_state" and odom_velocity_frame not in ("world", "body"):
      raise ValueError(
        "rep_state needs measured pelvis odometry and its velocity frame"
      )
    self.odom_velocity_frame = odom_velocity_frame
    self.kp, self.kd = policy.to_sdk(policy.kp), policy.to_sdk(policy.kd)
    self.start_q = policy.to_sdk(policy.motion_q[0])
    self.frame = 0

  def checked_state(self):
    state = self.transport.snapshot()
    if state.stop_reason:
      raise Stop(
        STOP_REASONS.get(state.stop_reason, f"native stop {state.stop_reason}")
      )
    if state.buttons & (1 << B):
      raise Stop("emergency stop (B)")
    if not state.count or state.age > STATE_TIMEOUT:
      raise Stop("no fresh valid LowState for 0.1 s")
    return state

  def send(self, q, kp, kd):
    self.checked_state()
    self.transport.send(q, kp, kd)

  def wait_for_state(self, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not self.transport.snapshot().count:
      if time.monotonic() >= deadline:
        raise Stop("no valid LowState within 10 s; check interface, mode and CRC")
      time.sleep(self.policy.dt)
    self.checked_state()

  def wait(self, button, q, kp, kd):
    while True:
      state = self.checked_state()
      if state.buttons & (1 << SELECT):
        raise Stop("select requested")
      self.transport.send(q, kp, kd)
      if state.buttons & (1 << button):
        return
      time.sleep(self.policy.dt)

  def move_to_start(self, seconds=2.0):
    initial = self.checked_state().q.copy()
    steps = max(1, round(seconds / self.policy.dt))
    for i in range(1, steps + 1):
      state = self.checked_state()
      if state.buttons & (1 << SELECT):
        raise Stop("select requested")
      self.transport.send(
        initial + (self.start_q - initial) * i / steps, self.kp, self.kd
      )
      time.sleep(self.policy.dt)

  def reset(self):
    self.frame = 0
    self.policy.reset()

  def step(self):
    state = self.checked_state()  # One atomic q/dq/IMU sample for the actor.
    if state.buttons & (1 << SELECT):
      raise Stop("select requested")
    rot = _rotation(_unit_quats(state.quat))
    if abs(rot[2, 2] - self.policy._reference_rot[self.frame, 2, 2]) > MAX_TILT_ERROR:
      raise Stop("pelvis tilt exceeded the training orientation termination")
    estimate = {}
    if self.policy.actor_obs == "rep_state":
      if not state.odom_count or state.odom_age > STATE_TIMEOUT:
        raise Stop("no fresh measured pelvis height/velocity for rep_state")
      velocity = state.odom_velocity
      if self.odom_velocity_frame == "world":
        velocity = rot.T @ velocity
      estimate = dict(root_height=state.odom_z, root_lin_vel_b=velocity)
    result = self.policy.step(
      self.frame, state.q, state.dq, state.quat, state.gyro, **estimate
    )
    self.transport.send(result.target_q_sdk, self.kp, self.kd)
    self.frame = min(self.frame + 1, self.policy.num_frames - 1)
    return result

  def run(self):
    self.reset()
    deadline = time.monotonic()
    while True:
      self.step()
      deadline += self.policy.dt
      remaining = deadline - time.monotonic()
      if remaining < -self.policy.dt:
        raise Stop("policy missed its control deadline by more than one period")
      time.sleep(max(0.0, remaining))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument(
    "--motion", type=Path, help="single-clip mjlab NPZ; required for actor-only ONNX"
  )
  parser.add_argument(
    "--net", required=True, help="robot-facing Linux network interface"
  )
  parser.add_argument("--domain", type=int, default=0)
  parser.add_argument("--move-seconds", type=float, default=2.0)
  parser.add_argument(
    "--odom-topic", help="explicit pelvis estimator topic, SportModeState_ type"
  )
  parser.add_argument("--odom-velocity-frame", choices=("world", "body"))
  args = parser.parse_args()
  if not np.isfinite(args.move_seconds) or args.move_seconds <= 0:
    parser.error("--move-seconds must be finite and positive")
  policy = MotionPolicy(args.policy, motion=args.motion)  # Validate before opening DDS.
  if policy.actor_obs == "rep_state" and not (
    args.odom_topic and args.odom_velocity_frame
  ):
    parser.error(
      "rep_state requires --odom-topic and --odom-velocity-frame; LowState alone is insufficient"
    )
  if policy.actor_obs == "proprio" and (args.odom_topic or args.odom_velocity_frame):
    parser.error("this proprio actor uses LowState only; omit odometry arguments")
  # Warm up inference before arming the native 100 ms command watchdog.
  policy.step(
    0,
    policy.to_sdk(policy.motion_q[0]),
    np.zeros(29),
    policy.motion_quat[0],
    np.zeros(3),
    root_height=0.76,
    root_lin_vel_b=np.zeros(3),
  )
  policy.reset()
  print(
    f"Actor: {policy.actor_obs}; H={policy.history_length}; dt={policy.dt}; "
    f"{policy.num_frames} reference frames. Transport: C++ SDK2, PR, 500 Hz.",
    flush=True,
  )
  with CppTransport(args.net, args.domain, odom_topic=args.odom_topic) as transport:
    ctrl = Controller(policy, transport, odom_velocity_frame=args.odom_velocity_frame)
    try:
      ctrl.wait_for_state()
      print(
        "Zero torque. Press start to move to the first pose. B/select: damping.",
        flush=True,
      )
      zero = np.zeros(29, dtype=np.float32)
      ctrl.wait(START, zero, zero, zero)
      ctrl.move_to_start(args.move_seconds)
      print("Holding first pose with training gains. Press A to track.", flush=True)
      ctrl.wait(A, ctrl.start_q, ctrl.kp, ctrl.kd)
      print("Tracking; final frame is held until select/B.", flush=True)
      ctrl.run()
    except (Stop, RuntimeError, ValueError) as exc:
      print(f"Stop: {exc}", flush=True)
    except KeyboardInterrupt:
      print("Stop: Ctrl-C", flush=True)
    finally:
      transport.damp()
      time.sleep(1.0)


if __name__ == "__main__":
  main()
