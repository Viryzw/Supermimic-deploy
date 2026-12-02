"""SuperMimic G1 motion inference from LowState and, for rep_state, odometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Unitree G1 29-DOF serial (PR) LowCmd/LowState slots, independent of model order.
SDK_JOINT_NAMES = (
  tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
      "hip_pitch",
      "hip_roll",
      "hip_yaw",
      "knee",
      "ankle_pitch",
      "ankle_roll",
    )
  )
  + ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
  + tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
      "shoulder_pitch",
      "shoulder_roll",
      "shoulder_yaw",
      "elbow",
      "wrist_roll",
      "wrist_pitch",
      "wrist_yaw",
    )
  )
)

TRACKED_BODIES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)
PROPRIO_TERMS = (
  "projected_gravity",
  "base_ang_vel",
  "joint_pos",
  "joint_vel",
  "actions",
)
PROPRIO_WIDTHS = (3, 3, 29, 29, 29)
GOAL_FRAMES, GOAL_STRIDE = 10, 5
GOAL_WIDTH = GOAL_FRAMES * (29 + 29 + 6)
DT = 0.02


def _csv(metadata, key):
  if key not in metadata:
    raise ValueError(f"Missing motion policy metadata {key!r}")
  return tuple(s.strip() for s in metadata[key].split(","))


def _finite(value, shape, name):
  value = np.asarray(value, dtype=np.float32)
  if value.shape != shape or not np.isfinite(value).all():
    raise ValueError(f"{name} must be finite with shape {shape}, got {value.shape}")
  return value


def _int(value, name):
  number = float(value)
  if not np.isfinite(number) or not number.is_integer():
    raise ValueError(f"{name} requires an integer, got {value}")
  return int(number)


def _unit_quats(value):
  norm = np.linalg.norm(value, axis=-1, keepdims=True)
  if not np.isfinite(norm).all() or np.any(np.abs(norm - 1.0) > 0.05):
    raise ValueError("Invalid pelvis quaternion, expected a unit quaternion (w,x,y,z)")
  return value / norm


def _rotation(q):
  """Active body-to-world rotation matrix from normalized wxyz quaternion(s)."""
  w, x, y, z = np.moveaxis(q, -1, 0)
  return np.stack(
    (
      1 - 2 * (y * y + z * z),
      2 * (x * y - z * w),
      2 * (x * z + y * w),
      2 * (x * y + z * w),
      1 - 2 * (x * x + z * z),
      2 * (y * z - x * w),
      2 * (x * z - y * w),
      2 * (y * z + x * w),
      1 - 2 * (x * x + y * y),
    ),
    axis=-1,
  ).reshape(q.shape[:-1] + (3, 3))


def _clip_npz(path, joint_names):
  # csv_to_npz and MotionLoader use one clip per NPZ, in natural joint order.
  with np.load(path, allow_pickle=False) as data:
    fields = {"joint_names", "fps", "joint_pos", "joint_vel", "root_quat_w"}
    missing = fields.difference(data.files)
    if missing:
      raise ValueError(f"Expected a single mjlab motion NPZ. Missing {sorted(missing)}")
    if tuple(data["joint_names"].tolist()) != joint_names:
      raise ValueError("Motion joint_names differ from the policy joint order")
    fps = data["fps"]
    if fps.size != 1 or not np.isclose(float(fps.item()), 1 / DT):
      raise ValueError("This policy requires a 50 Hz mjlab motion")
    return data["joint_pos"], data["joint_vel"], data["root_quat_w"]


@dataclass
class StepResult:
  obs: np.ndarray
  action: np.ndarray
  target_q_sdk: np.ndarray


class MotionPolicy:
  """Consume one 50 Hz measurement per step. All angular quantities use radians."""

  def __init__(self, path: str | Path, motion: str | Path | None = None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(path), opts, providers=["CPUExecutionProvider"]
    )
    meta = self.session.get_modelmeta().custom_metadata_map
    self.actor_only = meta.get("interface") == "supermimic.motion_actor"
    inputs = {s.name: s for s in self.session.get_inputs()}
    input_names = {"obs"} if self.actor_only else {"obs", "time_step"}
    if set(inputs) != input_names:
      raise ValueError(
        "Expected a SuperMimic motion actor with 'obs' or 'obs,time_step' inputs"
      )
    self.joint_names = _csv(meta, "joint_names")
    if len(self.joint_names) != 29 or set(self.joint_names) != set(SDK_JOINT_NAMES):
      raise ValueError("Expected all 29 distinct G1 PR joint names")
    self.motor_ids = np.asarray([SDK_JOINT_NAMES.index(n) for n in self.joint_names])
    self._from_policy = np.argsort(self.motor_ids)
    self.default_q = _finite(
      _csv(meta, "default_joint_pos"), (29,), "default_joint_pos"
    )
    self.action_scale = _finite(_csv(meta, "action_scale"), (29,), "action_scale")
    self.kp = _finite(_csv(meta, "joint_stiffness"), (29,), "joint_stiffness")
    self.kd = _finite(_csv(meta, "joint_damping"), (29,), "joint_damping")
    if any(np.any(v <= 0) for v in (self.kp, self.kd, self.action_scale)):
      raise ValueError("PD gains and action scales must be positive")
    self.dt = float(meta.get("control_dt", DT))
    if (
      not np.isclose(self.dt, DT)
      or _int(meta.get("goal_frames", GOAL_FRAMES), "goal_frames") != GOAL_FRAMES
      or _int(meta.get("num_goal_frames", GOAL_FRAMES), "num_goal_frames")
      != GOAL_FRAMES
      or _int(meta.get("goal_frame_stride", GOAL_STRIDE), "goal_frame_stride")
      != GOAL_STRIDE
    ):
      raise ValueError("Expected the 50 Hz, 10-frame, stride-5 SuperMimic motion task")
    self.body_names = (
      _csv(meta, "body_names")
      if "body_names" in meta or not self.actor_only
      else TRACKED_BODIES
    )
    self.anchor_body_name = meta.get(
      "anchor_body_name", "pelvis" if self.actor_only else ""
    )
    if (
      len(self.body_names) != len(TRACKED_BODIES)
      or set(self.body_names) != set(TRACKED_BODIES)
      or self.anchor_body_name != "pelvis"
    ):
      raise ValueError("Expected the SuperMimic G1 14 tracked bodies and pelvis anchor")
    if self.actor_only:
      self._actor_layout(meta)
    else:
      self._embedded_layout(meta)
    if self.history_length < 1:
      raise ValueError("history_length must be positive")
    if self.actor_obs == "rep_state" and self.history_length != 1:
      raise ValueError("Training supports rep_state only with history_length=1")
    self.obs_width = self.history_length * sum(self._term_widths) + GOAL_WIDTH
    if (
      self.actor_only and _int(meta.get("input_dim", -1), "input_dim") != self.obs_width
    ):
      raise ValueError("input_dim conflicts with the actor observation layout")
    self._validate_io(inputs)
    # Prune the unrequested actor branch while reading reference frames, and the
    # reference-lookup branch while driving the actor. No file I/O per control tick.
    self._run_opts = ort.RunOptions()
    self._run_opts.only_execute_path_to_fetches = True
    if motion is not None:
      q, dq, quat = _clip_npz(motion, self.joint_names)
    elif self.actor_only:
      raise ValueError(
        "This actor has no embedded reference. Supply --motion with a mjlab NPZ"
      )
    else:
      q, dq, quat = self._embedded_clip(meta)
    self.num_frames = len(q)
    if self.num_frames == 0:
      raise ValueError("Motion contains no frames")
    self.motion_q = _finite(q, (self.num_frames, 29), "motion joint_pos")
    self.motion_dq = _finite(dq, (self.num_frames, 29), "motion joint_vel")
    self.motion_quat = _unit_quats(
      _finite(quat, (self.num_frames, 4), "motion root_quat_w")
    )
    self._reference_rot = _rotation(self.motion_quat)
    self._window = np.arange(GOAL_FRAMES) * GOAL_STRIDE
    self.reset()

  def _actor_layout(self, m):
    self.actor_obs = m.get("actor_obs")
    if self.actor_obs == "rep_state" and m.get("representation") == "gencoord":
      self._term_widths = (68,)
    elif self.actor_obs == "proprio":
      self._term_widths = PROPRIO_WIDTHS
    else:
      raise ValueError("Unsupported actor. Expected gencoord rep_state or proprio")
    self.history_length = _int(m.get("history_length", 0), "history_length")
    widths = tuple(
      _int(x, "history_term_widths") for x in _csv(m, "history_term_widths")
    )
    if (
      widths != self._term_widths
      or _int(m.get("motion_goal_dim", -1), "motion_goal_dim") != GOAL_WIDTH
      or _int(m.get("action_dim", -1), "action_dim") != 29
      or m.get("input_layout") != "term-major history, motion goal"
      or m.get("motion_goal_layout")
      != "windowed joint_pos/joint_vel, relative anchor rot6d"
    ):
      raise ValueError("Unsupported SuperMimic actor-only observation or goal layout")

  def _embedded_layout(self, m):
    expected = (*PROPRIO_TERMS, "command", "motion_anchor_ori_b")
    if _csv(m, "observation_names") != expected or _csv(m, "command_names") != (
      "motion",
    ):
      raise ValueError(
        "This model is not the SuperMimic pelvis-anchored proprio motion policy"
      )
    hist = tuple(
      _int(x, "history length") for x in _csv(m, "observation_history_lengths")
    )
    if len(hist) != 7 or hist != (hist[0],) * 5 + (1, 1):
      raise ValueError(f"Unsupported per-term history lengths {hist}")
    self.actor_obs, self.history_length, self._term_widths = (
      "proprio",
      hist[0],
      PROPRIO_WIDTHS,
    )
    if "observation_terms_scale" in m:
      if not np.array_equal(
        np.asarray(_csv(m, "observation_terms_scale"), float), np.ones(5)
      ):
        raise ValueError("This policy requires additional observation scaling")
    if "observation_terms_clip" in m:
      clips = [
        tuple(float(x) for x in v.split(";")) for v in _csv(m, "observation_terms_clip")
      ]
      if clips != [(-np.inf, np.inf)] * 5:
        raise ValueError("This policy requires additional observation clipping")

  def _validate_io(self, inputs):
    expected_inputs = {"obs": [1, self.obs_width]}
    out_shapes = {"actions": [1, 29]}
    if not self.actor_only:
      expected_inputs["time_step"] = [1, 1]
      bodies = len(self.body_names)
      out_shapes.update(
        joint_pos=[1, 29],
        joint_vel=[1, 29],
        body_pos_w=[1, bodies, 3],
        body_quat_w=[1, bodies, 4],
        body_lin_vel_w=[1, bodies, 3],
        body_ang_vel_w=[1, bodies, 3],
      )
    outputs = {s.name: s for s in self.session.get_outputs()}
    for nodes, expected in ((inputs, expected_inputs), (outputs, out_shapes)):
      if set(nodes) != set(expected):
        raise ValueError(f"Expected ONNX names {list(expected)}, got {list(nodes)}")
      for name, shape in expected.items():
        if nodes[name].type != "tensor(float)" or nodes[name].shape != shape:
          raise ValueError(
            f"Expected float32 {name}{shape}, got {nodes[name].type} {nodes[name].shape}"
          )

  def _embedded_clip(self, m):
    if _int(m.get("motion_num_clips", 0), "motion_num_clips") != 1:
      raise ValueError(
        "Missing single-clip boundaries. Use export.py or supply --motion"
      )
    count = _int(m.get("motion_num_frames", 0), "motion_num_frames")
    if count < 1 or count > 2**24:
      raise ValueError("Invalid motion_num_frames for float32 time_step")
    q = np.empty((count, 29), dtype=np.float32)
    dq = np.empty_like(q)
    quat = np.empty((count, 4), dtype=np.float32)
    obs = np.zeros((1, self.obs_width), dtype=np.float32)
    t = np.zeros((1, 1), dtype=np.float32)
    anchor = self.body_names.index(self.anchor_body_name)
    for i in range(count):
      t[0, 0] = i
      pos, vel, rots = self.session.run(
        ["joint_pos", "joint_vel", "body_quat_w"],
        {"obs": obs, "time_step": t},
        self._run_opts,
      )
      q[i], dq[i], quat[i] = pos[0], vel[0], rots[0, anchor]
    return q, dq, quat

  def to_sdk(self, values):
    return _finite(values, (29,), "policy joint vector")[self._from_policy]

  def reset(self):
    self._history = None
    self._heading = None
    self._last_action = np.zeros(29, dtype=np.float32)

  def step(
    self,
    frame,
    q_sdk,
    dq_sdk,
    quat_wxyz,
    gyro_xyz,
    *,
    root_height=None,
    root_lin_vel_b=None,
  ):
    """Infer one raw action and map the PD target to SDK slots.

    root_height is pelvis height above the training ground plane (m).
    root_lin_vel_b is linear velocity of the pelvis origin in pelvis axes (m/s).
    Both are required for the gencoord rep_state actor.
    """
    if not isinstance(frame, (int, np.integer)) or not 0 <= frame < self.num_frames:
      raise ValueError(f"Motion frame must be an integer in [0, {self.num_frames})")
    q = _finite(q_sdk, (29,), "LowState q")[self.motor_ids]
    dq = _finite(dq_sdk, (29,), "LowState dq")[self.motor_ids]
    gyro = _finite(gyro_xyz, (3,), "pelvis gyro")
    rot = _rotation(_unit_quats(_finite(quat_wxyz, (4,), "pelvis quaternion")))
    gravity = -rot[2, :]
    if self.actor_obs == "proprio":
      terms = (gravity, gyro, q - self.default_q, dq, self._last_action)
    else:
      if root_height is None or root_lin_vel_b is None:
        raise ValueError(
          "gencoord rep_state requires measured pelvis height and pelvis-frame velocity"
        )
      z = _finite(root_height, (), "root_height")
      vel = _finite(root_lin_vel_b, (3,), "root_lin_vel_b")
      terms = (np.concatenate(([z], gravity, vel, gyro, q, dq)),)
    sensor = np.concatenate(terms)
    if self._history is None:
      history = np.repeat(sensor[None], self.history_length, axis=0)
    else:
      history = np.concatenate((self._history[1:], sensor[None]))
    # Each term's oldest-to-newest measurements form a contiguous ONNX slice.
    term_history = np.split(history, np.cumsum(self._term_widths)[:-1], axis=1)
    idx = np.minimum(frame + self._window, self.num_frames - 1)
    cmd = np.concatenate((self.motion_q[idx], self.motion_dq[idx]), axis=1)
    heading = self._heading
    if heading is None:
      ref = self._reference_rot[frame]
      yaw = np.arctan2(ref[1, 0], ref[0, 0]) - np.arctan2(rot[1, 0], rot[0, 0])
      c, s = np.cos(yaw), np.sin(yaw)
      heading = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    # SuperMimic quat_to_rot6d flattens the first two columns in row-major order.
    relative = (heading @ rot).T @ self._reference_rot[idx]
    obs = np.concatenate(
      [*(h.ravel() for h in term_history), cmd.ravel(), relative[:, :, :2].ravel()]
    ).astype(np.float32, copy=False)[None]
    _finite(obs, (1, self.obs_width), "actor observation")
    feeds = {"obs": obs}
    if not self.actor_only:
      feeds["time_step"] = np.array([[frame]], dtype=np.float32)
    raw = self.session.run(["actions"], feeds, self._run_opts)[0]
    action = _finite(raw, (1, 29), "policy action")[0]
    target_sdk = self.to_sdk(self.default_q + self.action_scale * action)
    self._last_action = action.copy()
    self._history, self._heading = history, heading
    return StepResult(obs, action, target_sdk)
