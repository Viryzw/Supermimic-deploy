"""Flat-ground estimator checks; NumPy only, with optional MuJoCo FK comparison."""

import importlib.util
import math
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pelvis_estimator import ContactEstimator, LEG_PARTS, LegKinematics, SIDES, rotation


class EstimatorTests(unittest.TestCase):
  def setUp(self):
    self.xml = ROOT / "assets/g1.xml"
    self.estimator = ContactEstimator(self.xml)
    self.q = np.zeros(29)
    for offset in (0, 6):
      self.q[offset] = -0.2
      self.q[offset + 3] = 0.4
      self.q[offset + 4] = -0.2

  def test_static_height_includes_sole_radius(self):
    q = np.zeros(29)
    result = self.estimator.update(q, q, [1, 0, 0, 0], [0, 0, 0], 0)
    self.assertEqual(result.support, "left+right")
    self.assertAlmostEqual(result.height, 0.7918637524221748)
    np.testing.assert_array_equal(result.velocity_world, [0, 0, 0])
    # The two legs agree even though their fixed frames are not identity.
    for side in SIDES:
      contact = self.estimator.kinematics.contact(side, q[:6], np.eye(3))
      self.assertAlmostEqual(contact.bottom, -result.height)

  def test_material_point_jacobian_matches_finite_differences(self):
    kinematics = self.estimator.kinematics
    for side in SIDES:
      angles = self.q[:6].copy()
      angles[1], angles[2], angles[5] = 0.1, -0.15, 0.08
      r = rotation([math.cos(.1), math.sin(.1), 0, 0])
      contact = kinematics.contact(side, angles, r)
      p, foot_r, _, _ = kinematics.pose(side, angles)
      material = foot_r.T @ (contact.point - p)
      numerical = np.zeros((3, 6))
      for j in range(6):
        delta = np.zeros(6)
        delta[j] = 1e-6
        p1, r1, _, _ = kinematics.pose(side, angles + delta)
        p0, r0, _, _ = kinematics.pose(side, angles - delta)
        numerical[:, j] = (p1 + r1 @ material - p0 - r0 @ material) / 2e-6
      np.testing.assert_allclose(contact.jacobian, numerical, atol=2e-9, rtol=1e-6)

  def test_known_pelvis_velocity_with_rotating_pelvis_and_world_yaw(self):
    expected = np.array([.15, -.06, .025])
    quat = [math.cos(.4), 0, 0, math.sin(.4)]
    r = rotation(quat)
    gyro = np.array([.03, -.02, .06])
    dq = np.zeros(29)
    for index, side in enumerate(SIDES):
      leg = slice(index*6, (index+1)*6)
      contact = self.estimator.kinematics.contact(side, self.q[leg], r)
      target = -r.T @ expected - np.cross(gyro, contact.point)
      dq[leg] = np.linalg.lstsq(contact.jacobian, target, rcond=None)[0]
    result = self.estimator.update(self.q, dq, quat, gyro, 1.)
    np.testing.assert_allclose(result.velocity_world, expected, atol=1e-12)
    self.assertLess(result.disagreement, 1e-12)

  def test_raised_swing_foot_does_not_constrain_velocity(self):
    # Bend right knee to lift that sole, with large swing joint velocity.
    q, dq = self.q.copy(), np.zeros(29)
    q[9] = 1.2
    dq[9] = 3.
    result = self.estimator.update(q, dq, [1, 0, 0, 0], [0, 0, 0], 0)
    self.assertEqual(result.support, "left")
    np.testing.assert_allclose(result.velocity_world, 0)

  def test_conflicting_support_is_rejected_at_start(self):
    dq = np.zeros(29)
    dq[0], dq[6] = 2., -2.
    with self.assertRaisesRegex(ValueError, "conflicting support"):
      self.estimator.update(self.q, dq, [1, 0, 0, 0], [0, 0, 0], 0)

  def test_inputs_time_and_tilt_are_validated(self):
    dq = np.zeros(29)
    with self.assertRaisesRegex(ValueError, "non-finite"):
      self.estimator.update(self.q, dq, [1, 0, 0, 0], [np.nan, 0, 0], 0)
    with self.assertRaisesRegex(ValueError, "tilt"):
      self.estimator.update(self.q, dq, [math.cos(.7), math.sin(.7), 0, 0], [0, 0, 0], 0)
    self.estimator.update(self.q, dq, [1, 0, 0, 0], [0, 0, 0], 1)
    with self.assertRaisesRegex(ValueError, "non-increasing"):
      self.estimator.update(self.q, dq, [1, 0, 0, 0], [0, 0, 0], 1)

  @unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional MuJoCo FK oracle")
  def test_leg_pose_and_sole_bottom_match_mujoco(self):
    import mujoco

    xml = ET.parse(self.xml).getroot()
    for parent in xml.iter():
      for element in list(parent):
        if ((element.tag == "geom" and element.get("mesh"))
            or element.tag == "mesh"):
          parent.remove(element)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    kinematics = LegKinematics(self.xml)
    rng = np.random.default_rng(12)
    for _ in range(20):
      data.qpos[:] = model.qpos0
      quat = [math.cos(.1), 0, math.sin(.1), 0]
      data.qpos[:3], data.qpos[3:7] = [0, 0, 0], quat
      r = rotation(quat)
      angles = self.q[:6] + rng.uniform(-.05, .05, 6)
      for side in SIDES:
        for name, angle in zip(LEG_PARTS, angles):
          joint = model.joint(f"{side}_{name}_joint")
          data.qpos[joint.qposadr[0]] = angle
      mujoco.mj_kinematics(model, data)
      for side in SIDES:
        p, foot_r, _, _ = kinematics.pose(side, angles)
        body = model.body(f"{side}_ankle_roll_link")
        np.testing.assert_allclose(r @ p, data.xpos[body.id], atol=1e-9)
        np.testing.assert_allclose(r @ foot_r, data.xmat[body.id].reshape(3, 3), atol=1e-9)
        bottom = math.inf
        for g in range(model.ngeom):
          if model.geom_bodyid[g] == body.id:
            axis_z = data.geom_xmat[g].reshape(3, 3)[2, 2]
            bottom = min(bottom, data.geom_xpos[g, 2]
                         - abs(axis_z)*model.geom_size[g, 1] - model.geom_size[g, 0])
        self.assertAlmostEqual(kinematics.contact(side, angles, r).bottom, bottom)


if __name__ == "__main__":
  unittest.main()
