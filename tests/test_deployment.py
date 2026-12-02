"""CPU deployment contract tests. Run: python -m unittest discover -s tests -v."""

from __future__ import annotations

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy_g1 import Controller, Stop  # noqa: E402
from policy import SDK_JOINT_NAMES, TRACKED_BODIES, MotionPolicy  # noqa: E402
from verify import (  # noqa: E402
  DEFAULT_XML,
  OfflineTransport,
  axis_quat,
  check_xml,
  replay,
  rotation,
  write_fixture,
)


def fixture_graph(path, *, mode="proprio", history=4, embedded=False):
  """Nonconstant diagnostic network, shuffled joints/bodies and full metadata."""
  names = tuple(reversed(SDK_JOINT_NAMES))
  widths = [68] if mode == "rep_state" else [3, 3, 29, 29, 29]
  width = history * sum(widths) + 640
  rng = np.random.default_rng(31)
  weights = rng.normal(0, 0.003, (width, 29)).astype(np.float32)
  initializers = [numpy_helper.from_array(weights, "weights")]
  inputs = [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, width])]
  outputs = [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])]
  nodes = [
    helper.make_node("MatMul", ["obs", "weights"], ["raw"]),
    helper.make_node("Tanh", ["raw"], ["actions"]),
  ]

  def csv(values):
    return ",".join(str(v) for v in values)

  metadata = dict(
    interface="supermimic.motion_actor",
    actor_obs=mode,
    representation="gencoord",
    joint_names=csv(names),
    body_names=csv(tuple(reversed(TRACKED_BODIES))),
    anchor_body_name="pelvis",
    default_joint_pos=csv(np.linspace(-0.2, 0.2, 29)),
    joint_stiffness=csv(np.linspace(10, 90, 29)),
    joint_damping=csv(np.linspace(1, 4, 29)),
    action_scale=csv(np.linspace(0.1, 0.5, 29)),
    control_dt="0.02",
    history_length=str(history),
    history_term_widths=csv(widths),
    input_dim=str(width),
    action_dim="29",
    motion_goal_dim="640",
    input_layout="term-major history, motion goal",
    motion_goal_layout="windowed joint_pos/joint_vel, relative anchor rot6d",
    goal_frames="10",
    goal_frame_stride="5",
  )
  if embedded:
    metadata.pop("interface")
    metadata.update(
      observation_names="projected_gravity,base_ang_vel,joint_pos,joint_vel,actions,command,motion_anchor_ori_b",
      command_names="motion",
      observation_history_lengths=csv([history] * 5 + [1, 1]),
      motion_num_clips="1",
      motion_num_frames="57",
    )
    inputs.append(helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1]))
    nodes.extend(
      [
        helper.make_node("Cast", ["time_step"], ["time_i64"], to=TensorProto.INT64),
        helper.make_node("Reshape", ["time_i64", "one"], ["index"]),
      ]
    )
    initializers.append(numpy_helper.from_array(np.array([1], np.int64), "one"))
    with np.load(path.parent / "motion.npz") as motion:
      arrays = dict(
        joint_pos=motion["joint_pos"].astype(np.float32),
        joint_vel=motion["joint_vel"].astype(np.float32),
        body_quat_w=np.repeat(motion["root_quat_w"][:, None], 14, axis=1).astype(
          np.float32
        ),
      )
    arrays.update(
      body_pos_w=np.zeros((57, 14, 3), np.float32),
      body_lin_vel_w=np.zeros((57, 14, 3), np.float32),
      body_ang_vel_w=np.zeros((57, 14, 3), np.float32),
    )
    for name, value in arrays.items():
      initializers.append(numpy_helper.from_array(value, name + "_table"))
      nodes.append(
        helper.make_node("Gather", [name + "_table", "index"], [name], axis=0)
      )
      outputs.append(
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, *value.shape[1:]])
      )
  model = helper.make_model(
    helper.make_graph(nodes, "fixture", inputs, outputs, initializers),
    opset_imports=[helper.make_opsetid("", 18)],
    ir_version=9,
  )
  helper.set_model_props(model, metadata)
  onnx.checker.check_model(model)
  onnx.save(model, path)
  return metadata


class DeploymentTests(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.root = Path(self.tmp.name)
    self.motion = self.root / "motion.npz"
    write_fixture(self.motion, tuple(reversed(SDK_JOINT_NAMES)))
    self.path = self.root / "policy.onnx"

  def load(self, mode="proprio", history=4):
    fixture_graph(self.path, mode=mode, history=history)
    return MotionPolicy(self.path, self.motion)

  def test_term_major_history_goal_clamping_and_shuffled_sdk_mapping(self):
    self.load()
    replay(self.path, self.motion, DEFAULT_XML, None, False)

  def test_rep_state_world_velocity_and_measured_height(self):
    policy = self.load("rep_state", 1)
    transport = OfflineTransport()
    controller = Controller(policy, transport, odom_velocity_frame="world")
    quat = axis_quat(2, 0.7)
    velocity = np.array([0.2, -0.3, 0.1])
    transport.feed(
      1, np.zeros(29), np.zeros(29), quat, np.zeros(3), 0.82, rotation(quat) @ velocity
    )
    result = controller.step()
    np.testing.assert_allclose(
      result.obs[0, [0, 4, 5, 6]], [0.82, *velocity], atol=1e-7
    )
    transport.state.odom_age = 0.11
    with self.assertRaisesRegex(Stop, "pelvis height"):
      controller.step()
    with self.assertRaisesRegex(ValueError, "odometry"):
      Controller(policy, transport)

  def test_embedded_lookup_and_nonzero_pelvis_body_index(self):
    fixture_graph(self.path, embedded=True)
    replay(self.path, None, DEFAULT_XML, None, False)

  def test_reset_reseeds_history_and_previous_action(self):
    policy = self.load()
    args = (0, np.zeros(29), np.zeros(29), [1, 0, 0, 0], np.zeros(3))
    first = policy.step(*args)
    policy.step(1, np.ones(29), np.ones(29), [1, 0, 0, 0], np.zeros(3))
    policy.reset()
    again = policy.step(*args)
    np.testing.assert_array_equal(first.obs, again.obs)
    np.testing.assert_array_equal(first.action, again.action)

  def test_stops_do_not_send_a_new_target(self):
    policy = self.load()
    for field, value in [
      ("age", 0.11),
      ("buttons", 1 << 9),
      ("buttons", 1 << 3),
      ("stop_reason", 7),
      ("count", 0),
    ]:
      with self.subTest(field=field, value=value):
        transport = OfflineTransport()
        transport.feed(
          1, np.zeros(29), np.zeros(29), [1, 0, 0, 0], np.zeros(3), 0, np.zeros(3)
        )
        setattr(transport.state, field, value)
        with self.assertRaises(Stop):
          Controller(policy, transport).step()
        self.assertFalse(hasattr(transport, "sent"))

  def test_nan_sensors_and_tilt_do_not_send(self):
    policy = self.load()
    transport = OfflineTransport()
    controller = Controller(policy, transport)
    transport.feed(
      1, np.full(29, np.nan), np.zeros(29), [1, 0, 0, 0], np.zeros(3), 0, np.zeros(3)
    )
    with self.assertRaises(ValueError):
      controller.step()
    transport.state.q = np.zeros(29)
    transport.state.quat = axis_quat(0, 2.0)
    with self.assertRaisesRegex(Stop, "tilt"):
      controller.step()
    self.assertFalse(hasattr(transport, "sent"))

  def test_start_pose_interpolation_uses_mapped_training_gains(self):
    policy = self.load()
    transport = OfflineTransport()
    transport.feed(
      1, np.zeros(29), np.zeros(29), [1, 0, 0, 0], np.zeros(3), 0, np.zeros(3)
    )
    controller = Controller(policy, transport)
    with patch("deploy_g1.time.sleep"):
      controller.move_to_start(0.04)
    np.testing.assert_array_equal(transport.sent[0], policy.to_sdk(policy.motion_q[0]))
    np.testing.assert_array_equal(transport.sent[1], policy.to_sdk(policy.kp))
    np.testing.assert_array_equal(transport.sent[2], policy.to_sdk(policy.kd))

  def test_removing_rubber_hand_geometries_keeps_deployment_contract(self):
    policy = self.load()
    tree = ET.parse(DEFAULT_XML)
    for parent in tree.iter():
      for child in list(parent):
        if child.get("mesh", "").endswith("rubber_hand") or child.get("name") in (
          "left_hand_collision",
          "right_hand_collision",
        ):
          parent.remove(child)
    without_hands = self.root / "without_hands.xml"
    tree.write(without_hands)
    np.testing.assert_array_equal(
      check_xml(policy, DEFAULT_XML), check_xml(policy, without_hands)
    )

  def test_old_newton_interface_and_bad_joint_metadata_are_rejected(self):
    self.load()
    graph = onnx.load(self.path)
    for prop in graph.metadata_props:
      if prop.key == "joint_names":
        prop.value = ",".join([SDK_JOINT_NAMES[0]] * 29)
    onnx.save(graph, self.path)
    with self.assertRaisesRegex(ValueError, "distinct"):
      MotionPolicy(self.path, self.motion)
    graph.graph.input[0].name = "obs_hist"
    graph.graph.node[0].input[0] = "obs_hist"
    onnx.save(graph, self.path)
    with self.assertRaisesRegex(ValueError, "inputs"):
      MotionPolicy(self.path, self.motion)


if __name__ == "__main__":
  unittest.main()
