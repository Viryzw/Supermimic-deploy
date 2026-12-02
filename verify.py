"""Check policy inputs, ONNX actions and G1 motor targets offline. No DDS or robot."""

from __future__ import annotations

import argparse
import contextlib
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

if __package__:
  from .cpp_transport import State
  from .deploy_g1 import Controller
  from .policy import MotionPolicy
else:
  from cpp_transport import State
  from deploy_g1 import Controller
  from policy import MotionPolicy


DEPLOY_DIR = Path(__file__).resolve().parent


def default_asset(local_name, workspace_path):
  """Prefer copied assets, then look for the original training workspace."""
  local = DEPLOY_DIR / "assets" / local_name
  candidates = [local, *(parent / workspace_path for parent in DEPLOY_DIR.parents)]
  return next((path for path in candidates if path.is_file()), local)


DEFAULT_XML = default_asset(
  "g1.xml", "mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
)
EXAMPLE_POLICY = default_asset("policy.onnx", "Deploy/policy.onnx")


def progress_frames(total):
  """Report completed checks, refreshing the terminal at most five times a second."""
  started = last_update = time.perf_counter()
  completed = 0
  terminal = sys.stderr.isatty()

  def display():
    elapsed = time.perf_counter() - started
    rate = completed / elapsed if elapsed > 0 else 0
    eta = f"{(total - completed) / rate:.0f}s" if rate else "--"
    fraction = completed / total if total else 0
    filled = int(24 * fraction)
    bar = "#" * filled + "-" * (24 - filled)
    print(
      f"Verify [{bar}] {completed}/{total} ({fraction:6.1%}) "
      f"{rate:.1f} frame/s | elapsed {elapsed:.0f}s | ETA {eta}",
      file=sys.stderr, end="\r" if terminal else "\n", flush=True,
    )

  display()
  try:
    for i in range(total):
      yield i
      completed = i + 1
      now = time.perf_counter()
      if completed < total and now - last_update >= (0.2 if terminal else 5.0):
        display()
        last_update = now
  finally:
    display()
    if terminal:
      print(file=sys.stderr, flush=True)


class OfflineTransport:
  """Exercise the real Controller without importing/starting DDS or sending packets."""

  def feed(self, tick, q, dq, quat, gyro, height, velocity):
    self.state = State(
      tick, 5, 0, 0, tick, 0, 0.0, tick, 0.0, height, q, dq, quat, gyro, velocity
    )

  def snapshot(self):
    return self.state

  def send(self, q, kp, kd):
    self.sent = np.array([q, kp, kd], dtype=np.float32)

  def close(self):
    pass


class LoopbackTransport:
  """Actual C++ DDS peer and controller, fixed to lo and a nonzero domain."""

  def __init__(self, stack, domain, needs_odom):
    if __package__:
      from .cpp_transport import CppTransport
    else:
      from cpp_transport import CppTransport
    topic = "rt/deploy_g1_verify_pelvis" if needs_odom else None
    self.peer = stack.enter_context(
      CppTransport("lo", domain, odom_topic=topic, test_peer=True)
    )
    self.native = stack.enter_context(
      CppTransport("lo", domain, odom_topic=topic, synchronous=True)
    )
    self.needs_odom = needs_odom
    self.count = 0

  def feed(self, tick, q, dq, quat, gyro, height, velocity):
    deadline = time.monotonic() + 5
    while True:
      self.peer.publish_state(tick, q, dq, quat, gyro)
      if self.needs_odom:
        self.peer.publish_odom(tick, height, velocity)
      state = self.native.snapshot()
      if state.tick == tick and (not self.needs_odom or state.odom_count >= tick):
        return
      if time.monotonic() >= deadline:
        raise TimeoutError("loopback DDS state discovery/delivery timed out")
      time.sleep(0.001)

  def snapshot(self):
    return self.native.snapshot()

  def send(self, q, kp, kd):
    self.native.send(q, kp, kd)
    deadline = time.monotonic() + 3
    while True:
      count, valid, mode, pr, values, enabled = self.peer.observed_command()
      if count > self.count:
        if not valid or (mode, pr) != (5, 0):
          raise AssertionError("invalid LowCmd CRC or PR/machine mode")
        np.testing.assert_array_equal(enabled[:29], 1)
        np.testing.assert_array_equal(enabled[29:], 0)
        np.testing.assert_array_equal(values[:, 29:], 0)
        self.count, self.sent = count, values[:, :29]
        return
      if time.monotonic() >= deadline:
        raise TimeoutError("loopback LowCmd delivery timed out")
      time.sleep(0.0002)


def sdk_joints():
  """Unitree G1 HG LowState/LowCmd slots, independent of policy or XML order."""
  legs = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
  arms = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
  )

  def pair(parts):
    return [f"{side}_{part}_joint" for side in ("left", "right") for part in parts]

  return (
    pair(legs)
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + pair(arms)
  )


def check_xml(policy, path):
  world = ET.parse(path).getroot()
  root = world.find('./worldbody/body[@name="pelvis"]')
  if (
    root is None
    or root.find("freejoint") is None
    or policy.anchor_body_name != "pelvis"
  ):
    raise ValueError(f"{path}: expected a free pelvis root and pelvis policy anchor")
  joints = [j.get("name") for j in root.iter("joint")]
  names = tuple(policy.joint_names)
  if len(joints) != 29 or set(joints) != set(sdk_joints()) or set(names) != set(joints):
    raise ValueError(f"{path}: policy, XML and G1 SDK must describe the same 29 joints")
  bodies = {b.get("name") for b in root.iter("body")}
  missing = set(policy.body_names) - bodies
  if len(set(policy.body_names)) != 14 or missing:
    raise ValueError(f"{path}: expected 14 tracked bodies, missing {sorted(missing)}")
  gyro = world.find('./sensor/gyro[@name="imu_ang_vel"]')
  site = None if gyro is None else root.find(f'./site[@name="{gyro.get("site")}"]')
  if site is None or set(site.attrib) & {"euler", "axisangle", "xyaxes", "zaxis"}:
    raise ValueError(f"{path}: expected a pelvis-aligned IMU gyro site on the pelvis")
  rotation = np.fromstring(site.get("quat", "1 0 0 0"), sep=" ")
  np.testing.assert_allclose(rotation, [1, 0, 0, 0], err_msg="pelvis IMU orientation")
  return np.array([sdk_joints().index(name) for name in names])


def check_training_config(policy):
  """Optional direct comparison in the training environment with both packages installed."""
  import re

  from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES
  from supermimic.tasks.env_cfgs import gencoord_env_cfg

  cfg = gencoord_env_cfg(play=True)
  robot = cfg.scene.entities["robot"]
  command = cfg.commands["motion"]
  if (
    list(policy.body_names) != list(command.body_names)
    or policy.anchor_body_name != command.anchor_body_name
  ):
    raise ValueError(
      "tracked body names/order or anchor differs from training configuration"
    )
  if (NUM_GOAL_FRAMES, GOAL_FRAME_STRIDE) != (10, 5):
    raise ValueError("the goal window in the training source has changed")
  np.testing.assert_allclose(policy.dt, cfg.decimation * cfg.sim.mujoco.timestep)
  gains, damping, scales, default_q = [], [], [], []
  for name in policy.joint_names:
    (actuator,) = (
      a
      for a in robot.articulation.actuators
      if any(re.fullmatch(p, name) for p in a.target_names_expr)
    )
    gains.append(actuator.stiffness)
    damping.append(actuator.damping)
    scales.append(
      next(
        v for p, v in cfg.actions["joint_pos"].scale.items() if re.fullmatch(p, name)
      )
    )
    default_q.append(
      next(
        (v for p, v in robot.init_state.joint_pos.items() if re.fullmatch(p, name)), 0.0
      )
    )
  # The mjlab exporter serializes arrays as CSV rounded to three decimal places.
  for name, expected, actual in [
    ("kp", gains, policy.kp),
    ("kd", damping, policy.kd),
    ("action scale", scales, policy.action_scale),
    ("default pose", default_q, policy.default_q),
  ]:
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.00051, err_msg=name)


def axis_quat(axis, angle):
  q = np.zeros(4)
  q[0], q[axis + 1] = np.cos(angle / 2), np.sin(angle / 2)
  return q


def product(a, b):
  return np.r_[
    a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])
  ]


def rotation(q):
  """Rotate the three basis vectors using Hamilton's vector formula."""
  q = np.asarray(q, dtype=float) / np.linalg.norm(q)
  basis = np.eye(3)
  return (basis + 2 * np.cross(q[1:], np.cross(q[1:], basis) + q[0] * basis)).T


def write_fixture(path, joint_names):
  """Generate one 50 Hz mjlab motion in a temporary directory."""
  t = np.arange(57)[:, None] / 50
  phase = t * 1.6 + np.arange(29) / 23
  root_quat = [
    product(axis_quat(2, 0.3 + s * 0.4), axis_quat(0, 0.12 * np.cos(s)))
    for s in t[:, 0]
  ]
  root_pos = np.column_stack([0.1 * t, 0 * t, 0.76 + 0.03 * t])
  np.savez(
    path,
    fps=[50.0],
    joint_names=joint_names,
    joint_pos=0.10 * np.sin(phase),
    joint_vel=0.16 * np.cos(phase),
    root_quat_w=root_quat,
    root_pos_w=root_pos,
    root_lin_vel_w=np.tile([0.1, 0, 0.03], (len(t), 1)),
    root_ang_vel_w=np.tile([0, 0, 0.4], (len(t), 1)),
  )


def reference_reader(session, motion_path, policy):
  if motion_path is not None:
    with np.load(motion_path, allow_pickle=False) as clip:
      names = clip["joint_names"].astype(str).tolist()
      indices = [names.index(n) for n in policy.joint_names]
      q, dq = clip["joint_pos"][:, indices], clip["joint_vel"][:, indices]
      quat = clip["root_quat_w"]
    return lambda i: (q[i], dq[i], quat[i])

  width = session.get_inputs()[0].shape[1]
  dummy = np.zeros((1, width), np.float32)
  anchor = list(policy.body_names).index("pelvis")

  @lru_cache(maxsize=64)
  def read(i):
    q, dq, quat = session.run(
      ["joint_pos", "joint_vel", "body_quat_w"],
      {"obs": dummy, "time_step": np.array([[i]], np.float32)},
    )
    return q[0], dq[0], quat[0, anchor]

  return read


def replay(
  policy_path, motion_path, xml, steps, compare_training, *, transport=None, trace=None
):
  policy = MotionPolicy(policy_path, motion=motion_path)
  slots = check_xml(policy, xml)
  if compare_training:
    check_training_config(policy)
  # Read parameters and references independently of the deploy loader. This also
  # catches a matching inverse error on both sides of a deploy-side permutation.
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 1
  session = ort.InferenceSession(
    str(policy_path), opts, providers=["CPUExecutionProvider"]
  )
  meta = session.get_modelmeta().custom_metadata_map
  nominal = np.array(meta["default_joint_pos"].split(","), dtype=np.float32)
  scale = np.array(meta["action_scale"].split(","), dtype=np.float32)
  for key, arr in [("joint_stiffness", policy.kp), ("joint_damping", policy.kd)]:
    np.testing.assert_allclose(
      arr, np.array(meta[key].split(","), dtype=np.float32), err_msg=key
    )
  np.testing.assert_array_equal(slots, policy.motor_ids)
  reference = reference_reader(session, motion_path, policy)
  has_time = "time_step" in {spec.name for spec in session.get_inputs()}
  count = policy.num_frames if steps is None else min(steps, policy.num_frames)
  yaw_offset = axis_quat(2, 0.93)
  previous = np.zeros(29)
  history = deque(maxlen=policy.history_length)
  peaks = dict(obs=0.0, action=0.0, sdk_target=0.0)
  transport = transport or OfflineTransport()
  controller = Controller(
    policy,
    transport,
    odom_velocity_frame="world" if policy.actor_obs == "rep_state" else None,
  )
  controller.reset()
  durations = []
  if trace is not None:
    required = {"q_sdk", "dq_sdk", "quat_wxyz", "gyro_xyz", "obs", "actions"}
    if policy.actor_obs == "rep_state":
      required.update(("root_height", "root_lin_vel_b"))
    missing = required.difference(trace)
    if missing:
      raise ValueError(
        f"mjlab trace missing {sorted(missing)}; Newton traces are incompatible"
      )
    count = min(count, len(trace["q_sdk"]))
    if count < 1:
      raise ValueError("trace contains no frames")
    for key in required:
      if len(trace[key]) < count or not np.isfinite(trace[key]).all():
        raise ValueError(f"invalid trace field {key}")
  for i in progress_frames(count):
    q_ref, dq_ref, current = reference(i)
    # A nonzero constant world yaw and time-varying local pose error exercise
    # yaw calibration, projected gravity and the anchor's 6D rotation.
    aligned = product(current, axis_quat(1, 0.07 * np.sin(i * 0.09)))
    imu = product(yaw_offset, aligned)
    gravity = rotation(imu).T @ [0, 0, -1]
    gyro = np.array([0.11, -0.23, 0.32]) + 0.05 * np.sin(i * 0.07)
    q = q_ref + 0.012 * np.sin(i * 0.03 + np.arange(29) * 0.1)
    dq = dq_ref + 0.05 * np.cos(i * 0.04 + np.arange(29) * 0.1)
    q_sdk, dq_sdk = np.empty(29, np.float32), np.empty(29, np.float32)
    q_sdk[slots], dq_sdk[slots] = q, dq
    if trace is not None:
      q_sdk, dq_sdk, imu, gyro = (
        trace[k][i] for k in ("q_sdk", "dq_sdk", "quat_wxyz", "gyro_xyz")
      )
      q, dq = q_sdk[slots], dq_sdk[slots]
      gravity = rotation(imu).T @ [0, 0, -1]
      if i == 0:
        yaw = np.arctan2(rotation(current)[1, 0], rotation(current)[0, 0]) - np.arctan2(
          rotation(imu)[1, 0], rotation(imu)[0, 0]
        )
        trace_heading = rotation(axis_quat(2, yaw))
      aligned_rotation = trace_heading @ rotation(imu)
    else:
      aligned_rotation = rotation(aligned)
    estimate = {}
    if policy.actor_obs == "rep_state":
      height = 0.74 + i % 63 * 0.001
      velocity = np.array([0.23, -0.18, 0.09]) + 0.05 * np.sin(i * 0.04)
      if trace is not None:
        height, velocity = trace["root_height"][i], trace["root_lin_vel_b"][i]
      estimate = dict(root_height=height, root_lin_vel_b=velocity)
      sensor = np.r_[height, gravity, velocity, gyro, q, dq]
    else:
      terms = (gravity, gyro, q - nominal, dq, previous)
      if i == 0:
        history.extend([terms] * policy.history_length)
      else:
        history.append(terms)
      sensor = np.concatenate(
        [np.concatenate(term_history) for term_history in zip(*history, strict=True)]
      )
    future = [
      reference(min(i + offset, policy.num_frames - 1)) for offset in range(0, 50, 5)
    ]
    joints = np.concatenate([np.r_[p, v] for p, v, _ in future])
    rel_rot = np.concatenate(
      [(aligned_rotation.T @ rotation(r))[:, :2].ravel() for _, _, r in future]
    )
    obs = np.r_[sensor, joints, rel_rot].astype(np.float32)[None, :]
    feed = {"obs": obs}
    if has_time:
      feed["time_step"] = np.array([[i]], np.float32)
    action = session.run(["actions"], feed)[0][0]
    target = np.empty(29, np.float32)
    target[slots] = nominal + scale * action
    height = estimate.get("root_height", 0.76)
    velocity_w = rotation(imu) @ estimate.get("root_lin_vel_b", np.zeros(3))
    transport.feed(i + 1, q_sdk, dq_sdk, imu, gyro, height, velocity_w)
    started = time.perf_counter()
    result = controller.step()
    durations.append(1000 * (time.perf_counter() - started))
    for label, actual, expected in [
      ("obs", result.obs, obs),
      ("action", result.action, action),
      ("sdk_target", result.target_q_sdk, target),
    ]:
      if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{label} has non-finite values at frame {i}")
      np.testing.assert_allclose(
        actual, expected, atol=5e-5, rtol=2e-5, err_msg=f"{label}, frame {i}"
      )
      peaks[label] = max(peaks[label], float(np.max(np.abs(actual - expected))))
    previous = result.action.copy()
    np.testing.assert_allclose(
      transport.sent,
      [result.target_q_sdk, policy.to_sdk(policy.kp), policy.to_sdk(policy.kd)],
      atol=1e-6,
      rtol=0,
    )
    if trace is not None:
      np.testing.assert_allclose(
        result.obs[0], np.asarray(trace["obs"][i]).reshape(-1), atol=5e-5, rtol=2e-5
      )
      np.testing.assert_allclose(
        result.action, trace["actions"][i], atol=1e-3, rtol=1e-4
      )
  print(
    f"PASS  {count}/{policy.num_frames} frames, {policy.actor_obs}, H={policy.history_length}, "
    f"29 motors, {len(policy.body_names)} tracked bodies"
  )
  print(
    "Maximum absolute errors  " + ", ".join(f"{k}={v:.3g}" for k, v in peaks.items())
  )
  print(
    f"Controller.step median={np.median(durations):.2f} ms, p99={np.percentile(durations, 99):.2f} ms; budget={1000 * policy.dt:.0f} ms"
  )
  print(
    "Independent observation/controller replay only; no physics rollout or hardware stability claim."
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--policy", type=Path, help="SuperMimic motion actor or single-clip motion export"
  )
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument("--motion", type=Path, help="single-clip mjlab NPZ")
  mode.add_argument(
    "--synthetic-motion",
    action="store_true",
    help="generate a diagnostic clip for this run",
  )
  parser.add_argument(
    "--xml", type=Path, default=DEFAULT_XML,
    help="mjlab G1 XML used for training (default: local assets/g1.xml or training workspace)",
  )
  parser.add_argument(
    "--steps", type=int, help="test at most this many frames (default: full clip)"
  )
  parser.add_argument(
    "--compare-training",
    action="store_true",
    help="also compare PD gains, pose and timing with the installed training configuration",
  )
  parser.add_argument(
    "--trace",
    type=Path,
    help="optional noise-free mjlab rollout with observations and actions; see README",
  )
  parser.add_argument(
    "--cpp",
    action="store_true",
    help="Linux: also verify actual SDK2 DDS/LowCmd on lo only",
  )
  parser.add_argument(
    "--domain",
    type=int,
    default=81,
    help="nonzero isolated DDS domain used only with --cpp",
  )
  args = parser.parse_args()
  if args.steps is not None and args.steps < 1:
    parser.error("--steps must be positive")
  if args.domain <= 0:
    parser.error("--domain must be positive for loopback tests")
  policy_path = args.policy or EXAMPLE_POLICY
  if not policy_path.is_file():
    parser.error(f"ONNX not found: {policy_path}; set --policy /path/to/policy.onnx")
  if not args.xml.is_file():
    parser.error(
      f"training G1 XML not found: {args.xml}; copy the training mjlab g1.xml to "
      f"{DEPLOY_DIR / 'assets/g1.xml'} or set --xml /path/to/g1.xml"
    )
  with tempfile.TemporaryDirectory() as tmp:
    motion_path = args.motion
    if args.synthetic_motion or (args.policy is None and motion_path is None):
      motion_path = Path(tmp) / "synthetic_motion.npz"
      write_fixture(motion_path, sdk_joints())
      print(f"Policy {policy_path}\nReference: synthetic 57-frame diagnostic clip")
    else:
      print(f"Policy {policy_path}\nReference: {motion_path or 'embedded motion'}")
    trace = None
    if args.trace:
      with np.load(args.trace, allow_pickle=False) as archive:
        trace = {k: archive[k] for k in archive.files}
    with contextlib.ExitStack() as stack:
      transport = None
      if args.cpp:
        actor = MotionPolicy(policy_path, motion=motion_path)
        transport = LoopbackTransport(
          stack, args.domain, actor.actor_obs == "rep_state"
        )
      replay(
        policy_path,
        motion_path,
        args.xml,
        args.steps,
        args.compare_training,
        transport=transport,
        trace=trace,
      )


if __name__ == "__main__":
  main()
