"""Run a mjlab SuperMimic motion actor through the native Unitree SDK2 bridge."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

if __package__:
  from .balance import BalancePolicy
  from .cpp_transport import STOP_REASONS, CppTransport
  from .deployment import Deployment
  from .policy import MotionPolicy, _rotation, _unit_quats
else:
  from balance import BalancePolicy
  from cpp_transport import STOP_REASONS, CppTransport
  from deployment import Deployment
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

  def checked_state(self, state=None):
    state = self.transport.snapshot() if state is None else state
    if state.stop_reason:
      raise Stop(
        STOP_REASONS.get(state.stop_reason, f"native stop {state.stop_reason}")
      )
    if state.buttons & (1 << SELECT):
      raise Stop("emergency stop (select)")
    if not state.count or state.age > STATE_TIMEOUT:
      raise Stop("no fresh valid LowState for 0.1 s")
    for value, shape in (
      (state.q, (29,)), (state.dq, (29,)), (state.quat, (4,)), (state.gyro, (3,)),
    ):
      if np.shape(value) != shape or not np.isfinite(value).all():
        raise ValueError("invalid joint or IMU reading")
    _unit_quats(state.quat)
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

  def step(self, state=None):
    state = self.checked_state(state)  # One atomic q/dq/IMU sample for the actor.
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
  parser.add_argument("--stand-seconds", type=float, default=3.0)
  parser.add_argument("--move-seconds", type=float, default=3.0,
                      help="PD interpolation to motion frame 0 after A; at least 2 s")
  parser.add_argument("--start-pose-tolerance", type=float, default=0.15,
                      help="maximum per-joint measured error for B to start tracking (rad)")
  parser.add_argument("--cooldown-seconds", type=float, default=1.0)
  parser.add_argument("--handoff-seconds", type=float, default=0.5)
  assets = Path(__file__).resolve().parent / "assets"
  parser.add_argument("--standing-policy", type=Path, default=assets / "standing.onnx")
  parser.add_argument("--cooldown-policy", type=Path, default=assets / "cooldown.onnx")
  parser.add_argument(
    "--trace", type=Path, default=Path("logs") / f"deployment_{time.time_ns()}.npz",
    help="save the last 30 seconds of deployment state/targets on exit",
  )
  parser.add_argument(
    "--odom-topic", help="explicit pelvis estimator topic, SportModeState_ type"
  )
  parser.add_argument("--odom-velocity-frame", choices=("world", "body"))
  args = parser.parse_args()
  for name in ("stand_seconds", "move_seconds", "cooldown_seconds", "handoff_seconds"):
    value = getattr(args, name)
    minimum = 2.0 if name in ("stand_seconds", "move_seconds") else 0.1
    if not np.isfinite(value) or value < minimum:
      parser.error(f"--{name.replace('_', '-')} must be finite and >= {minimum}")
  if not np.isfinite(args.start_pose_tolerance) or args.start_pose_tolerance <= 0:
    parser.error("--start-pose-tolerance must be finite and > 0")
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
  standing = BalancePolicy(args.standing_policy, "standing")
  cooldown = BalancePolicy(args.cooldown_policy, "cooldown")
  print(
    f"Actor: {policy.actor_obs}; H={policy.history_length}; dt={policy.dt}; "
    f"{policy.num_frames} reference frames. Transport: C++ SDK2, PR, 500 Hz.",
    flush=True,
  )
  with CppTransport(args.net, args.domain, odom_topic=args.odom_topic) as transport:
    ctrl = Controller(policy, transport, odom_velocity_frame=args.odom_velocity_frame)
    deployment = Deployment(
      ctrl, standing, cooldown, stand_seconds=args.stand_seconds,
      move_seconds=args.move_seconds, start_pose_tolerance=args.start_pose_tolerance,
      cooldown_seconds=args.cooldown_seconds,
      handoff_seconds=args.handoff_seconds,
    )
    try:
      ctrl.wait_for_state()
      print(
        "Start: FixedPose; A: LocoMode first-pose PD preparation (no active balance); "
        "B: check measured first pose, then track once; "
        "A during preparation/tracking: SkillCooldown -> active LocoMode; "
        "select: highest-priority emergency damping.",
        flush=True,
      )
      deployment.run()
    except (Stop, RuntimeError, ValueError) as exc:
      print(f"Stop: {exc}", flush=True)
    except KeyboardInterrupt:
      print("Stop: Ctrl-C", flush=True)
    finally:
      try:
        transport.damp()
        time.sleep(1.0)
      finally:
        try:
          deployment.save_trace(args.trace, vars(args))
        except OSError as exc:
          print(f"Could not save deployment trace: {exc}", flush=True)


if __name__ == "__main__":
  main()
