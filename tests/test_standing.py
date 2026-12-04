"""Balance model contracts and standing/skill/recovery state transitions."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from balance import BalancePolicy
from deploy_g1 import A, B, SELECT, START, Controller, Stop
from deployment import Deployment, State


class BalanceTests(unittest.TestCase):
  def load(self, kind):
    return BalancePolicy(ROOT / "assets" / f"{kind}.onnx", kind)

  def test_standing_mapping_zero_command_scales_and_recurrent_state(self):
    policy = self.load("standing")
    q, dq = np.linspace(-.2, .2, 29), np.arange(29) / 10
    quat, gyro = [np.cos(.2), np.sin(.2), 0, 0], [.1, -.2, .3]
    ids = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23,
           5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
    with patch.object(policy.session, "run", wraps=policy.session.run) as run:
      first = policy.step(q, dq, quat, gyro)
      feed = run.call_args.args[1]
      obs = feed["obs"][0]
      np.testing.assert_array_equal(obs[:3], np.asarray(gyro, np.float32))
      np.testing.assert_allclose(obs[3:6], [0, -np.sin(.4), -np.cos(.4)], atol=1e-7)
      np.testing.assert_array_equal(obs[6:9], 0)
      np.testing.assert_allclose(obs[9:38], q[ids] - policy.default_q[ids], atol=1e-7)
      np.testing.assert_allclose(obs[38:67], dq[ids], atol=1e-7)
      np.testing.assert_array_equal(obs[67:], 0)
      hidden, cell, action = policy.hidden.copy(), policy.cell.copy(), policy.previous_action.copy()
      np.testing.assert_allclose(first[ids], policy.default_q[ids] + .25 * action)
      policy.step(q, dq, quat, gyro)
      feed = run.call_args.args[1]
      np.testing.assert_array_equal(feed["hidden"], hidden)
      np.testing.assert_array_equal(feed["cell"], cell)
      np.testing.assert_array_equal(feed["obs"][0, 67:], action)
      policy.reset()
      again = policy.step(q, dq, quat, gyro)
      np.testing.assert_array_equal(first, again)

  def test_cooldown_scales_phase_and_arm_targets(self):
    policy = self.load("cooldown")
    q, dq, gyro = np.linspace(-.1, .3, 29), np.arange(29) / 10, [.1, -.2, .3]
    with patch.object(policy.session, "run", wraps=policy.session.run) as run:
      target = policy.step(q, dq, [1, 0, 0, 0], gyro)
      obs = run.call_args.args[1]["obs"][0]
      np.testing.assert_allclose(obs[:3], np.asarray(gyro) * .25)
      np.testing.assert_array_equal(obs[3:9], [0, 0, -1, 0, 0, 0])
      np.testing.assert_allclose(obs[9:24], q[:15] - policy.default_q[:15], atol=1e-7)
      np.testing.assert_allclose(obs[24:39], dq[:15] * .05, atol=1e-7)
      np.testing.assert_array_equal(obs[39:54], 0)
      np.testing.assert_array_equal(obs[54:], [0, 1])
      np.testing.assert_array_equal(target[15:], policy.default_q[15:])
      policy.step(q, dq, [1, 0, 0, 0], gyro)
      phase = 2 * np.pi * .02 / .8
      np.testing.assert_allclose(run.call_args.args[1]["obs"][0, 54:], [np.sin(phase), np.cos(phase)])

  def test_nonfinite_outputs_or_memory_are_rejected(self):
    policy = self.load("standing")
    args = (policy.default_q, np.zeros(29), [1, 0, 0, 0], np.zeros(3))
    real = policy.session.run
    for index in (0, 1, 2):
      def corrupt(*values, **kwargs):
        result = real(*values, **kwargs)
        result[index].flat[0] = np.nan
        return result
      with self.subTest(index=index), patch.object(policy.session, "run", side_effect=corrupt):
        with self.assertRaises(ValueError):
          policy.step(*args)


class Motion:
  actor_obs = "proprio"
  dt = .02
  num_frames = 3
  kp = np.full(29, 20.)
  kd = np.full(29, 1.)
  motion_q = np.full((3, 29), .4)
  _reference_rot = np.repeat(np.eye(3)[None], 3, axis=0)

  def __init__(self):
    self.frames = []
    self.resets = 0

  def to_sdk(self, value):
    return np.asarray(value).copy()

  def reset(self):
    self.resets += 1

  def step(self, frame, *args, **kwargs):
    self.frames.append(frame)
    return SimpleNamespace(target_q_sdk=np.full(29, .4 + frame * .01))


class Balance:
  dt = .02

  def __init__(self, kp=100.):
    self.kp, self.kd = np.full(29, kp), np.full(29, 2.)
    self.default_q, self.effort = np.full(29, .1), np.full(29, 10000.)
    self.calls = self.resets = 0

  def step(self, *args):
    self.calls += 1
    q = self.default_q.copy()
    q[:15] += .02
    return q

  def reset(self):
    self.resets += 1


class Transport:
  def __init__(self):
    self.sample = SimpleNamespace(
      count=1, age=0, stop_reason=0, buttons=0, q=np.zeros(29), dq=np.zeros(29),
      quat=np.array([1., 0, 0, 0]), gyro=np.zeros(3),
    )
    self.sent = []

  def snapshot(self):
    return self.sample

  def send(self, *values):
    self.sent.append(tuple(np.asarray(value).copy() for value in values))


class StandingTransitionTests(unittest.TestCase):
  def setUp(self):
    self.motion, self.transport = Motion(), Transport()
    self.standing, self.cooldown = Balance(), Balance(80.)
    self.ctrl = Controller(self.motion, self.transport)
    self.deployment = Deployment(self.ctrl, self.standing, self.cooldown)

  def tick(self, now, *keys):
    self.transport.sample.buttons = sum(1 << key for key in keys)
    self.deployment.tick(now)

  def fixed(self):
    self.tick(0, START)
    self.tick(3)
    self.assertEqual(self.deployment.state, State.FIXEDPOSE)
    self.assertEqual(self.standing.calls, 0)

  def prepare(self):
    self.fixed()
    self.tick(3.1, A)
    self.assertEqual(self.deployment.state, State.LOCO_ALIGN)
    self.tick(6.11)
    self.assertEqual(self.deployment.state, State.LOCO_READY)

  def mimic(self):
    self.prepare()
    self.transport.sample.q = self.ctrl.start_q.copy()
    self.tick(7, B)
    self.assertEqual(self.deployment.state, State.MIMIC)
    self.assertEqual(self.motion.frames, [0])

  def recover(self):
    self.tick(7.02, A)
    self.tick(8.03)
    self.tick(8.54)
    self.assertEqual(self.deployment.state, State.LOCOMODE)

  def test_idle_does_not_move_until_Start(self):
    self.tick(0, B)
    self.tick(.02, A)
    self.assertEqual(self.deployment.state, State.IDLE)
    self.assertEqual(self.standing.calls, 0)
    np.testing.assert_array_equal(self.transport.sent[-1], 0)

  def test_Start_ramps_pose_and_gains_then_holds_FixedPose_until_A(self):
    self.tick(0, START)
    np.testing.assert_array_equal(self.transport.sent[-1][1], 0)
    self.tick(1.5, START)
    np.testing.assert_allclose(self.transport.sent[-1][0], .05)
    np.testing.assert_allclose(self.transport.sent[-1][1], 50)
    for now in (3, 3.5, 10):
      self.tick(now, START)
      self.assertEqual(self.deployment.state, State.FIXEDPOSE)
      np.testing.assert_allclose(self.transport.sent[-1][0], self.standing.default_q)
    self.assertEqual(self.standing.calls, 0)
    self.assertFalse(self.motion.frames)

  def test_A_waits_for_FixedPose_then_interpolates_all_joints_without_inference(self):
    self.tick(0, START)
    self.tick(1, A)
    self.tick(3, A)
    self.assertEqual(self.deployment.state, State.FIXEDPOSE)
    self.tick(3.02)
    initial = self.transport.sent[-1][0].copy()
    self.tick(3.04, A)
    np.testing.assert_array_equal(self.transport.sent[-1][0], initial)
    self.tick(4.54)
    np.testing.assert_allclose(self.transport.sent[-1][0], (initial + self.ctrl.start_q) / 2)
    self.tick(6.05)
    self.tick(10)
    self.assertEqual(self.deployment.state, State.LOCO_READY)
    np.testing.assert_allclose(self.transport.sent[-1][0], self.ctrl.start_q)
    np.testing.assert_array_equal(self.transport.sent[-1][1], self.standing.kp)
    self.assertEqual(self.standing.calls, 0)
    self.assertEqual(self.cooldown.calls, 0)
    self.assertFalse(self.motion.frames)

  def test_B_during_interpolation_or_held_B_cannot_start_tracking(self):
    self.fixed()
    self.tick(3.02, B)
    self.assertEqual(self.deployment.state, State.FIXEDPOSE)
    self.tick(3.04, A)
    self.tick(3.5, B)
    self.assertIn('interpolation', self.deployment.reason)
    self.transport.sample.q = self.ctrl.start_q.copy()
    self.tick(6.05, B)
    self.tick(7, B)
    self.assertEqual(self.deployment.state, State.LOCO_READY)
    self.assertFalse(self.motion.frames)
    self.tick(7.02)
    self.tick(7.04, B)
    self.assertEqual(self.motion.frames, [0])

  def test_failed_joint_check_keeps_first_pose_target_and_gains_without_inference(self):
    self.prepare()
    initial = tuple(value.copy() for value in self.transport.sent[-1])
    self.tick(7, B)
    self.assertEqual(self.deployment.state, State.LOCO_READY)
    self.assertIn('left_hip_pitch_joint', self.deployment.reason)
    self.assertIn('0.400 rad > 0.150 rad', self.deployment.reason)
    for before, after in zip(initial, self.transport.sent[-1]):
      np.testing.assert_array_equal(before, after)
    self.assertFalse(self.motion.frames)
    self.assertEqual(self.standing.calls, 0)

  def test_B_rejection_is_logged_when_interpolation_finishes_on_same_tick(self):
    self.fixed()
    self.tick(3.1, A)
    self.tick(6.11, B)
    self.assertEqual(self.deployment.state, State.LOCO_READY)
    self.assertIn('rejected', self.deployment.reason)
    self.assertFalse(self.motion.frames)

  def test_each_failed_B_press_prints_a_log_even_when_error_is_identical(self):
    self.prepare()
    keys = iter(((B,), (), (B,)))
    def step(now):
      try:
        self.transport.sample.buttons = sum(1 << key for key in next(keys))
      except StopIteration:
        raise RuntimeError('end test')
      Deployment.tick(self.deployment, now)
    with (
      patch.object(self.deployment, 'tick', side_effect=step),
      patch('deployment.time.monotonic', return_value=20.),
      patch('deployment.time.sleep'),
      patch('builtins.print') as output,
    ):
      with self.assertRaisesRegex(RuntimeError, 'end test'):
        self.deployment.run()
    logs = [str(call.args[0]) for call in output.call_args_list]
    self.assertEqual(sum('rejected' in log for log in logs), 2)
    self.assertTrue(any('check #1' in log for log in logs))
    self.assertTrue(any('check #2' in log for log in logs))

  def test_B_checks_all_29_joint_errors_not_average_or_upper_body_only(self):
    for slot in (0, 11, 12, 28):
      with self.subTest(slot=slot):
        self.setUp()
        self.prepare()
        self.transport.sample.q = self.ctrl.start_q.copy()
        self.transport.sample.q[slot] += .2
        self.tick(7, B)
        self.assertEqual(self.deployment.state, State.LOCO_READY)
        self.assertFalse(self.motion.frames)

  def test_pose_match_with_high_joint_speed_gyro_or_gravity_error_is_rejected(self):
    for name, value in (
      ('dq', np.ones(29)), ('gyro', np.array([0., 0., 1.])),
      ('quat', np.array([np.cos(.25), np.sin(.25), 0., 0.])),
    ):
      with self.subTest(name=name):
        self.setUp()
        self.prepare()
        self.transport.sample.q = self.ctrl.start_q.copy()
        setattr(self.transport.sample, name, value)
        self.tick(7, B)
        self.assertEqual(self.deployment.state, State.LOCO_READY)
        self.assertIn('rejected', self.deployment.reason)
        self.assertFalse(self.motion.frames)

  def test_configurable_pose_threshold_accepts_equality_and_rejects_larger_error(self):
    self.deployment = Deployment(self.ctrl, self.standing, self.cooldown, start_pose_tolerance=.125)
    self.ctrl.start_q.fill(0)
    self.prepare()
    self.transport.sample.q.fill(.12501)
    self.tick(7, B)
    self.assertEqual(self.deployment.state, State.LOCO_READY)
    self.tick(7.02)
    self.transport.sample.q.fill(.125)
    self.tick(7.04, B)
    self.assertEqual(self.deployment.state, State.MIMIC)

  def test_invalid_pose_thresholds_are_rejected(self):
    for value in (0, -.1, np.nan, np.inf):
      with self.subTest(value=value), self.assertRaises(ValueError):
        Deployment(self.ctrl, self.standing, self.cooldown, start_pose_tolerance=value)

  def test_passing_B_uses_actual_state_and_starts_frame_zero_with_motion_gains(self):
    self.prepare()
    self.transport.sample.q = self.ctrl.start_q.copy() + .02
    self.transport.sample.dq[:] = .1
    with patch.object(self.motion, 'step', wraps=self.motion.step) as step:
      self.tick(7, B)
      self.assertEqual(step.call_args.args[0], 0)
      np.testing.assert_array_equal(step.call_args.args[1], self.transport.sample.q)
      np.testing.assert_array_equal(step.call_args.args[2], self.transport.sample.dq)
    self.assertEqual(self.deployment.state, State.MIMIC)
    self.assertEqual(self.deployment.motion_ticks, 1)
    q, kp, kd = self.transport.sent[-1]
    np.testing.assert_allclose(q, .4)
    np.testing.assert_array_equal(kp, self.ctrl.kp)
    np.testing.assert_array_equal(kd, self.ctrl.kd)

  def test_complete_skill_returns_to_active_balance_and_requires_A_to_prepare_again(self):
    self.mimic()
    for now in (7.02, 7.04, 7.06):
      self.tick(now, B)
    self.assertEqual(self.motion.frames, [0, 1, 2])
    self.assertEqual(self.deployment.state, State.COOLDOWN)
    self.tick(8.07, B)
    self.tick(8.58, B)
    self.tick(8.60, B)
    self.assertEqual(self.deployment.state, State.LOCOMODE)
    self.tick(8.62)
    self.tick(8.64, B)
    self.assertEqual(self.deployment.state, State.LOCOMODE)
    self.assertIn('press A', self.deployment.reason)
    self.tick(9, A)
    self.assertEqual(self.deployment.state, State.LOCO_ALIGN)
    self.tick(12.01)
    self.tick(12.03, B)
    self.assertEqual(self.motion.frames, [0, 1, 2, 0])

  def test_A_during_preparation_hold_or_motion_returns_to_active_balance(self):
    for state in (State.LOCO_ALIGN, State.LOCO_READY, State.MIMIC):
      with self.subTest(state=state):
        self.setUp()
        self.prepare()
        if state == State.LOCO_ALIGN:
          self.deployment.state = State.LOCO_ALIGN
        elif state == State.MIMIC:
          self.transport.sample.q = self.ctrl.start_q.copy()
          self.tick(7, B)
        old = tuple(value.copy() for value in self.transport.sent[-1])
        frames = self.motion.frames.copy()
        self.tick(7.02, A, B)
        self.assertEqual(self.deployment.state, State.COOLDOWN)
        for before, after in zip(old, self.transport.sent[-1]):
          np.testing.assert_allclose(before, after)
        self.assertEqual(self.motion.frames, frames)
        self.tick(8.03)
        self.tick(8.54)
        self.assertEqual(self.deployment.state, State.LOCOMODE)

  def test_A_and_B_together_prepares_but_cannot_start_tracking(self):
    self.fixed()
    self.tick(3.1, A, B)
    self.assertEqual(self.deployment.state, State.LOCO_ALIGN)
    self.transport.sample.q = self.ctrl.start_q.copy()
    self.tick(6.11, B)
    self.assertEqual(self.deployment.state, State.LOCO_READY)
    self.assertFalse(self.motion.frames)

  def test_cooldown_keeps_lower_policy_and_smoothly_returns_arms(self):
    self.mimic()
    self.tick(7.02, A)
    initial = self.transport.sent[-1][0].copy()
    self.tick(7.52)
    np.testing.assert_allclose(self.transport.sent[-1][0][:15], .12)
    np.testing.assert_allclose(self.transport.sent[-1][0][15:], (initial[15:] + .1) / 2)
    np.testing.assert_allclose(self.transport.sent[-1][1], 80)
    self.tick(8.03)
    self.tick(8.28)
    np.testing.assert_allclose(self.transport.sent[-1][1], 90)
    self.assertGreater(self.cooldown.calls, 2)

  def test_trace_records_rejection_and_fault_without_pickle(self):
    self.prepare()
    self.tick(7, B)
    self.transport.sample.buttons = 1 << SELECT
    with self.assertRaises(Stop):
      self.deployment.tick(7.02)
    with tempfile.TemporaryDirectory() as root:
      path = Path(root) / 'trace.npz'
      self.deployment.save_trace(path, {'motion': 'diagnostic'})
      with np.load(path, allow_pickle=False) as data:
        self.assertEqual(data['buttons'][-1], 1 << SELECT)
        self.assertEqual(data['state_before'][-1], 'LOCO_READY')
        self.assertIn('rejected', data['reason'][-2])
        np.testing.assert_array_equal(data['q'][-1], self.transport.sample.q)
        self.assertEqual(data['target_q'].shape[1], 29)

  def test_select_overrides_every_state_and_all_other_buttons(self):
    for state in State:
      with self.subTest(state=state):
        self.setUp()
        self.deployment.state = state
        count = len(self.transport.sent)
        with self.assertRaisesRegex(Stop, 'select'):
          self.tick(7, SELECT, A, B, START)
        self.assertEqual(len(self.transport.sent), count)
        self.assertEqual(self.standing.calls, 0)
        self.assertEqual(self.cooldown.calls, 0)
        self.assertFalse(self.motion.frames)

  def test_watchdog_native_stop_and_invalid_sensors_do_not_start_recovery(self):
    for name, value in (('age', .11), ('stop_reason', 3), ('q', np.full(29, np.nan))):
      with self.subTest(name=name):
        self.setUp()
        self.mimic()
        count = len(self.transport.sent)
        setattr(self.transport.sample, name, value)
        with self.assertRaises((Stop, ValueError)):
          self.tick(7.02, A)
        self.assertEqual(len(self.transport.sent), count)
        self.assertEqual(self.cooldown.calls, 0)

  def test_recovery_rejects_non_upright_robot(self):
    self.mimic()
    self.transport.sample.quat = np.array([0., 1, 0, 0])
    with self.assertRaisesRegex(RuntimeError, 'too tilted'):
      self.tick(7.02, A)
    self.assertEqual(self.cooldown.calls, 0)

  def test_completion_rejects_tilt_before_running_cooldown(self):
    self.mimic()
    self.tick(7.02)
    self.tick(7.04)
    count = len(self.transport.sent)
    self.transport.sample.quat = np.array([0., 1, 0, 0])
    with self.assertRaisesRegex(RuntimeError, 'too tilted'):
      self.tick(7.06)
    self.assertEqual(len(self.transport.sent), count)
    self.assertEqual(self.cooldown.calls, 0)

  def test_pose_hold_targets_bound_PD_effort_without_clipping_physical_pose(self):
    self.prepare()
    self.standing.effort.fill(1)
    self.transport.sample.dq = np.full(29, .1)
    self.tick(7)
    q, kp, kd = self.transport.sent[-1]
    torque = kp * (q - self.transport.sample.q) - kd * self.transport.sample.dq
    np.testing.assert_allclose(torque, 1, atol=1e-6)

  def test_first_Ctrl_C_requests_recovery_and_second_exits(self):
    self.mimic()
    with (
      patch.object(self.deployment, 'tick', side_effect=[KeyboardInterrupt, None, KeyboardInterrupt]) as tick,
      patch('deployment.time.monotonic', return_value=10.),
      patch('deployment.time.sleep'),
      patch('builtins.print'),
    ):
      with self.assertRaises(KeyboardInterrupt):
        self.deployment.run()
    self.assertEqual(tick.call_count, 3)
    self.assertEqual(self.deployment.state, State.COOLDOWN)

  def test_missed_deadline_raises_instead_of_trying_standing_recovery(self):
    with (
      patch('deployment.time.monotonic', side_effect=[0., 0., .1]),
      patch('builtins.print'),
    ):
      with self.assertRaisesRegex(RuntimeError, 'missed its control deadline'):
        self.deployment.run()
    self.assertEqual(self.cooldown.calls, 0)


if __name__ == "__main__":
  unittest.main()
