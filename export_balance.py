"""Convert the reference standing/cooldown TorchScript policies to CPU ONNX.

Run in an environment with torch, onnx, onnxruntime and PyYAML. Live deployment
only needs NumPy and ONNX Runtime. No DDS connection is made by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml


class RecurrentActor(torch.nn.Module):
  """Expose TorchScript's mutable LSTM buffers as explicit ONNX state I/O."""

  def __init__(self, source, width, kind):
    super().__init__()
    memory = source.rnn if kind == "standing" else source.memory
    layers, batch, hidden = source.hidden_state.shape
    if layers != 1 or batch != 1:
      raise ValueError("expected a single-layer, single-batch reference LSTM")
    self.memory = torch.nn.LSTM(width, hidden, num_layers=layers)
    self.memory.load_state_dict(memory.state_dict())
    self.actor = source.actor
    self.register_buffer("mean", source.normalizer._mean.clone() if kind == "standing" else torch.zeros(1, width))
    self.register_buffer("std", source.normalizer._std.clone() if kind == "standing" else torch.ones(1, width))
    self.eps = float(source.normalizer.eps) if kind == "standing" else 0.0

  def forward(self, obs, hidden, cell):
    normalized = (obs - self.mean) / (self.std + self.eps)
    output, (next_hidden, next_cell) = self.memory(normalized.unsqueeze(0), (hidden, cell))
    return self.actor(output.squeeze(0)), next_hidden, next_cell


def export(reference, output, kind):
  directory = reference / ("loco_mode" if kind == "standing" else "skill_cooldown")
  config_path = directory / "config" / (
    "LocoMode.yaml" if kind == "standing" else "SkillCooldown.yaml"
  )
  config = yaml.safe_load(config_path.read_text())
  source = directory / "model" / config["policy_path"]
  model = torch.jit.load(str(source), map_location="cpu").eval()
  n = config["num_actions"]
  if kind == "standing":
    motor_ids = np.asarray(config["joint2motor_idx"])
    default = np.empty(29)
    kp, kd = np.empty(29), np.empty(29)
    default[motor_ids] = config["default_angles"]
    kp[motor_ids], kd[motor_ids] = config["kps"], config["kds"]
  else:
    motor_ids = np.asarray(config["lower_body_motor_idx"])
    default = np.asarray(config["default_angles"])
    kp, kd = np.asarray(config["kps"]), np.asarray(config["kds"])
  metadata = dict(
    kind=kind, num_obs=config["num_obs"], num_actions=n,
    motor_ids=motor_ids.tolist(), default_q_sdk=default.tolist(),
    kp_sdk=kp.tolist(), kd_sdk=kd.tolist(), effort_sdk=config["tau_limit"],
    ang_vel_scale=config["ang_vel_scale"], q_scale=config["dof_pos_scale"],
    dq_scale=config["dof_vel_scale"], action_scale=config["action_scale"],
    period=config.get("period"), dt=0.02,
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    source_config=str(config_path.relative_to(reference)),
    state_shape=list(model.hidden_state.shape),
  )
  output.parent.mkdir(parents=True, exist_ok=True)
  example = torch.zeros(1, config["num_obs"])
  actor = torch.jit.script(RecurrentActor(model, config["num_obs"], kind).eval())
  hidden, cell = torch.zeros_like(model.hidden_state), torch.zeros_like(model.cell_state)
  torch.onnx.export(
    actor, (example, hidden, cell), str(output),
    input_names=["obs", "hidden", "cell"],
    output_names=["actions", "next_hidden", "next_cell"],
    opset_version=17,
  )
  graph = onnx.load(str(output))
  onnx.helper.set_model_props(graph, {"supermimic.balance": json.dumps(metadata)})
  onnx.checker.check_model(graph)
  onnx.save(graph, str(output))
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  session = ort.InferenceSession(str(output), sess_options=opts, providers=["CPUExecutionProvider"])
  rng = np.random.default_rng(41)
  hidden_np, cell_np = hidden.numpy(), cell.numpy()
  with torch.no_grad():
    model.hidden_state.zero_()
    model.cell_state.zero_()
  maximum_error = 0.0
  for _ in range(20):
    obs = rng.normal(size=(1, config["num_obs"])).astype(np.float32)
    with torch.no_grad():
      expected = model(torch.from_numpy(obs)).numpy()
    actual, hidden_np, cell_np = session.run(
      None, {"obs": obs, "hidden": hidden_np, "cell": cell_np}
    )
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(hidden_np, model.hidden_state.numpy(), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(cell_np, model.cell_state.numpy(), atol=2e-5, rtol=2e-5)
    maximum_error = max(maximum_error, float(np.max(np.abs(actual - expected))))
  print(f"{output}: {kind}, {config['num_obs']} -> {n}, max error={maximum_error:.3g}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reference", type=Path, default=Path("Supermimic_deploy_self/reference"))
  parser.add_argument("--output", type=Path, default=Path("assets"))
  args = parser.parse_args()
  for kind in ("standing", "cooldown"):
    export(args.reference, args.output / f"{kind}.onnx", kind)


if __name__ == "__main__":
  main()
