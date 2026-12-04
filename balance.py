"""Zero-command standing and skill recovery from the reference balance policies."""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort

if __package__:
  from .policy import _finite, _rotation, _unit_quats
else:
  from policy import _finite, _rotation, _unit_quats


class BalancePolicy:
  """Inputs/outputs are converted explicitly between policy and SDK joint order."""

  def __init__(self, path, kind):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    meta = self.session.get_modelmeta().custom_metadata_map
    if "supermimic.balance" not in meta:
      raise ValueError("balance policy needs metadata from export_balance.py")
    config = json.loads(meta["supermimic.balance"])
    if kind not in ("standing", "cooldown") or config["kind"] != kind:
      raise ValueError(f"expected {kind} balance policy")
    self.kind = kind
    self.n = 29 if kind == "standing" else 15
    self.width = 96 if kind == "standing" else 56
    self.dt = float(config["dt"])
    if (config["num_actions"], config["num_obs"], self.dt) != (self.n, self.width, .02):
      raise ValueError("unsupported balance policy dimensions or period")
    ids = config["motor_ids"]
    if len(ids) != self.n or sorted(ids) != list(range(self.n)):
      raise ValueError("balance motor_ids must permute the controlled SDK slots")
    self.motor_ids = np.asarray(ids, dtype=int)
    self.default_q = _finite(config["default_q_sdk"], (29,), "balance default pose")
    self.kp = _finite(config["kp_sdk"], (29,), "balance kp")
    self.kd = _finite(config["kd_sdk"], (29,), "balance kd")
    self.effort = _finite(config["effort_sdk"], (29,), "balance effort")
    if (self.kp <= 0).any() or (self.kd < 0).any() or (self.effort <= 0).any():
      raise ValueError("balance gains/effort must be positive (kd may be zero)")
    self.scales = _finite(
      [config[key] for key in ("ang_vel_scale", "q_scale", "dq_scale", "action_scale")],
      (4,), "balance scales",
    )
    self.period = float(config["period"] or 1.0)
    if not np.isfinite(self.period) or self.period <= 0:
      raise ValueError("balance phase period must be finite and positive")
    self.state_shape = tuple(config["state_shape"])
    expected_state = (1, 1, 256 if kind == "standing" else 64)
    if self.state_shape != expected_state:
      raise ValueError(f"expected LSTM state {expected_state}")
    for nodes, expected in (
      (self.session.get_inputs(), dict(obs=[1, self.width], hidden=list(self.state_shape), cell=list(self.state_shape))),
      (self.session.get_outputs(), dict(actions=[1, self.n], next_hidden=list(self.state_shape), next_cell=list(self.state_shape))),
    ):
      if {node.name for node in nodes} != set(expected):
        raise ValueError(f"expected balance nodes {list(expected)}")
      for node in nodes:
        if node.shape != expected[node.name] or node.type != "tensor(float)":
          raise ValueError(f"expected float32 {node.name}{expected[node.name]}")
    # Warm up before DDS connects; inference must not arm a command watchdog.
    self.reset()
    self.session.run(None, dict(
      obs=np.zeros((1, self.width), np.float32), hidden=self.hidden, cell=self.cell,
    ))
    self.reset()

  def reset(self):
    self.previous_action = np.zeros(self.n, dtype=np.float32)
    self.frame = 0
    self.hidden = np.zeros(self.state_shape, dtype=np.float32)
    self.cell = np.zeros(self.state_shape, dtype=np.float32)

  def step(self, q, dq, quat, gyro):
    q = _finite(q, (29,), "balance q")
    dq = _finite(dq, (29,), "balance dq")
    quat = _finite(quat, (4,), "balance quaternion")
    gyro = _finite(gyro, (3,), "balance gyro")
    gravity = -_rotation(_unit_quats(quat))[2]
    ang_scale, q_scale, dq_scale, action_scale = self.scales
    ids = self.motor_ids
    terms = [
      gyro * ang_scale, gravity, np.zeros(3),  # Always zero velocity command.
      (q[ids] - self.default_q[ids]) * q_scale,
      dq[ids] * dq_scale, self.previous_action,
    ]
    if self.kind == "cooldown":
      phase = (self.frame * self.dt % self.period) / self.period
      terms.append([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)])
    obs = np.concatenate(terms).astype(np.float32)[None]
    if self.kind == "standing":
      obs = np.clip(obs, -100, 100)
    raw, hidden, cell = self.session.run(
      ["actions", "next_hidden", "next_cell"],
      dict(obs=obs, hidden=self.hidden, cell=self.cell),
    )
    action = _finite(raw, (1, self.n), "balance action")[0]
    hidden = _finite(hidden, self.state_shape, "balance hidden state")
    cell = _finite(cell, self.state_shape, "balance cell state")
    if self.kind == "standing":
      action = np.clip(action, -100, 100)
    target = self.default_q.copy()
    target[ids] += action_scale * action
    _finite(target, (29,), "balance target")
    self.previous_action = action.copy()
    self.hidden, self.cell = hidden, cell
    self.frame += 1
    return target
