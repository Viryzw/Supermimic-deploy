"""Export the motion head of current SuperMimic actor.pt without a GPU/simulator.

Run in the training environment: python -m supermimic.deploy_g1.export
    --actor logs/.../actor.pt --output policy_motion.onnx
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


class MotionActor(nn.Module):
  """Same normalized motion encoder/decoder as runners.exporter._SingleEncoderOnnx."""

  def __init__(self, actor, term_widths):
    super().__init__()
    self.obs_normalizer = copy.deepcopy(actor.obs_normalizer)
    self.goal_normalizer = copy.deepcopy(actor.goal_normalizers["motion"])
    self.encoder = copy.deepcopy(actor.encoders["motion"])
    self.decoder = copy.deepcopy(actor.decoder)
    self.history_length = actor.history_length
    self.term_widths = term_widths
    self.hist_size = actor.history_length * actor.obs_dim

  def forward(self, obs):
    history = torch.cat(
      [
        term.reshape(-1, self.history_length, width)
        for term, width in zip(
          torch.split(
            obs[:, : self.hist_size],
            [self.history_length * w for w in self.term_widths],
            dim=1,
          ),
          self.term_widths,
          strict=True,
        )
      ],
      dim=-1,
    )
    latent = torch.tanh(self.encoder(self.goal_normalizer(obs[:, self.hist_size :])))
    return self.decoder(
      torch.cat([latent, self.obs_normalizer(history).flatten(1)], dim=1)
    )


def export_motion_actor(actor, metadata, output):
  """Export FP32 and check the graph against the actual PyTorch actor forward."""
  from tensordict import TensorDict

  actor = copy.deepcopy(actor).cpu().float().eval()
  widths = [int(x) for x in metadata["history_term_widths"].split(",")]
  width = int(metadata["input_dim"])
  module = MotionActor(actor, widths).eval()
  output = Path(output)
  output.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(
    module,
    (torch.zeros(1, width),),
    str(output),
    opset_version=18,
    input_names=["obs"],
    output_names=["actions"],
    dynamo=False,
  )
  graph = onnx.load(str(output))
  onnx.helper.set_model_props(graph, {k: str(v) for k, v in metadata.items()})
  onnx.checker.check_model(graph)
  onnx.save(graph, str(output))
  session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
  generator = torch.Generator().manual_seed(123)
  for _ in range(8):
    history = torch.randn(1, actor.history_length, actor.obs_dim, generator=generator)
    goal = torch.randn(1, 640, generator=generator)
    term_major = torch.cat(
      [term.flatten(1) for term in torch.split(history, widths, dim=-1)], dim=1
    )
    obs = torch.cat([term_major, goal], dim=1)
    with torch.no_grad():
      expected = actor(
        TensorDict({"history": history, "goal_motion": goal}, batch_size=[1])
      ).numpy()
    actual = session.run(["actions"], {"obs": obs.numpy()})[0]
    np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=5e-5)
  print(f"Exported {output}; PyTorch actor/ONNX parity passed (8 histories/goals).")


def load_actor(path):
  # Use training's module definitions and normalization, not a second MLP implementation.
  from supermimic.models import MultiEncoderAE
  from supermimic.tasks.task_spec import TaskSpec

  state = torch.load(path, map_location="cpu", weights_only=True)
  obs_dim = state["obs_normalizer._mean"].numel()
  goal_dim = state["goal_normalizers.motion._mean"].numel()
  if goal_dim != 640 or obs_dim not in (68, 93):
    raise ValueError(
      f"Expected G1 motion actor with goal=640 and obs=68/93, got {goal_dim}/{obs_dim}"
    )
  layers = sorted(
    int(k.split(".")[2])
    for k in state
    if k.startswith("encoders.motion.") and k.endswith(".weight") and state[k].ndim == 2
  )
  hidden = tuple(state[f"encoders.motion.{i}.weight"].shape[0] for i in layers[:-1])
  latent_dim = state[f"encoders.motion.{layers[-1]}.weight"].shape[0]
  sensor_width = state["decoder.0.weight"].shape[1] - latent_dim
  if sensor_width < obs_dim or sensor_width % obs_dim:
    raise ValueError("Decoder width does not match latent plus observation history")
  history_length = sensor_width // obs_dim
  if obs_dim == 68 and history_length != 1:
    raise ValueError("rep_state requires H=1 in the current runner")

  def unused_training_goal(*args):
    raise RuntimeError("This exported actor slice is for inference only")

  spec = TaskSpec(
    name="motion", goal_dim=goal_dim, extract_training_goal=unused_training_goal
  )
  actor = MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=29,
    task_specs=[spec],
    slot_mix={"motion": 1.0},
    latent_dim=latent_dim,
    hidden_dims=hidden,
    latent_bc_weight=0.0,
    history_length=history_length,
  )
  prefixes = (
    "obs_normalizer.",
    "goal_normalizers.motion.",
    "encoders.motion.",
    "decoder.",
  )
  actor.load_state_dict(
    {k: v for k, v in state.items() if k.startswith(prefixes)}, strict=True
  )
  return actor.eval()


def training_metadata(actor):
  """Resolve natural joint order, PD gains, defaults and scale from today's mjlab config."""
  import re

  from mjlab.entity import Entity

  from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES
  from supermimic.tasks.env_cfgs import gencoord_env_cfg

  cfg = gencoord_env_cfg(play=True)
  robot_cfg = cfg.scene.entities["robot"]
  robot = Entity(robot_cfg)
  model = robot.compile()  # CPU MuJoCo, no Warp environment, simulation or world model.
  names = list(robot.joint_names)
  ctrl = {act.target.split("/")[-1]: act.id for act in robot.spec.actuators}
  kp = model.actuator_gainprm[[ctrl[n] for n in names], 0]
  kd = -model.actuator_biasprm[[ctrl[n] for n in names], 2]
  joint_ids = [model.joint(n).id for n in names]
  nominal = model.key_qpos[0, model.jnt_qposadr[joint_ids]]
  scale = [
    next(v for p, v in cfg.actions["joint_pos"].scale.items() if re.fullmatch(p, n))
    for n in names
  ]
  actor_obs = "rep_state" if actor.obs_dim == 68 else "proprio"
  widths = [68] if actor_obs == "rep_state" else [3, 3, 29, 29, 29]
  dt = cfg.decimation * cfg.sim.mujoco.timestep
  if (
    len(names) != 29
    or (NUM_GOAL_FRAMES, GOAL_FRAME_STRIDE) != (10, 5)
    or not np.isclose(dt, 0.02)
  ):
    raise ValueError(
      "Training configuration changed; update the deployment contract first"
    )
  command = cfg.commands["motion"]

  def csv(values):
    return ",".join(str(v) for v in values)

  return {
    "interface": "supermimic.motion_actor",
    "actor_obs": actor_obs,
    "representation": "gencoord",
    "joint_names": csv(names),
    "joint_stiffness": csv(kp),
    "joint_damping": csv(kd),
    "default_joint_pos": csv(nominal),
    "action_scale": csv(scale),
    "body_names": csv(command.body_names),
    "anchor_body_name": command.anchor_body_name,
    "control_dt": dt,
    "history_length": actor.history_length,
    "history_term_widths": csv(widths),
    "input_dim": actor.history_length * actor.obs_dim + 640,
    "motion_goal_dim": 640,
    "action_dim": 29,
    "input_layout": "term-major history, motion goal",
    "motion_goal_layout": "windowed joint_pos/joint_vel, relative anchor rot6d",
    "goal_frames": NUM_GOAL_FRAMES,
    "goal_frame_stride": GOAL_FRAME_STRIDE,
    "reference_motion_embedded": "False",
    "action_output": "raw; joint_target = actions * action_scale + default_joint_pos",
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--actor", type=Path, required=True, help="current runner's actor.pt state_dict"
  )
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument(
    "--training-config",
    type=Path,
    help="saved run config JSON, used to confirm representation/actor mode/history",
  )
  args = parser.parse_args()
  actor = load_actor(args.actor)
  metadata = training_metadata(actor)
  if args.training_config:
    config = json.loads(args.training_config.read_text())
    runner = config.get("runner_cfg", config)
    if (
      runner["actor_obs"] != metadata["actor_obs"]
      or runner["history_length"] != actor.history_length
      or (
        metadata["actor_obs"] == "rep_state" and runner["representation"] != "gencoord"
      )
    ):
      parser.error("saved runner configuration conflicts with the G1 actor contract")
    metadata["representation"] = runner["representation"]
  export_motion_actor(actor, metadata, args.output)
  print("Pair with a 50 Hz single-clip mjlab NPZ; run verify.py before deployment.")


if __name__ == "__main__":
  main()
