"""Native transport integration tests, strictly lo/nonzero DDS domains.

Run: python -m unittest discover -s tests -v
"""

import contextlib
import signal
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY_DIR))
from cpp_transport import CppTransport  # noqa: E402


def until(fn, timeout=3):
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    value = fn()
    if value:
      return value
    time.sleep(0.001)
  raise AssertionError("timed out waiting for native DDS condition")


@contextlib.contextmanager
def fixture(domain, synchronous=False, odom=False):
  topic = "rt/deploy_g1_test_pelvis" if odom else None
  with (
    CppTransport("lo", domain, odom_topic=topic, test_peer=True) as peer,
    CppTransport("lo", domain, odom_topic=topic, synchronous=synchronous) as native,
  ):
    stopped = threading.Event()
    remote = [0, False, np.zeros(29), np.array([1., 0, 0, 0])]
    errors = []

    def feed():
      try:
        tick = 0
        odom_tick = 0
        while not stopped.is_set():
          tick += 1
          peer.publish_state(
            tick,
            remote[2],
            np.zeros(29),
            remote[3],
            np.zeros(3),
            buttons=remote[0],
          )
          if odom:
            if not remote[1]:
              odom_tick = tick
            peer.publish_odom(odom_tick, 0.76, [0.1, 0.2, 0.3])
          stopped.wait(0.002)
      except Exception as e:
        errors.append(e)

    thread = threading.Thread(target=feed, daemon=True)
    thread.start()
    try:
      until(lambda: native.snapshot().count)
      if odom:
        until(lambda: native.snapshot().odom_count)
      yield peer, native, remote, stopped
    finally:
      stopped.set()
      thread.join(timeout=2)
    if errors:
      raise errors[0]


@unittest.skipUnless(
  sys.platform == "linux" and (DEPLOY_DIR / "build/g1_bridge").is_file(),
  "requires Linux and the compiled C++ SDK2 bridge",
)
class NativeTransportTests(unittest.TestCase):
  def test_estimator_script_initializes_and_stops_publishing_on_source_loss(self):
    topic = "rt/deploy_g1_estimator_script_test"
    with fixture(92) as (peer, _, _, stopped):
      with CppTransport("lo", 92, odom_topic=topic) as receiver:
        process = subprocess.Popen(
          [sys.executable, str(DEPLOY_DIR / "pelvis_estimator.py"),
           "--net", "lo", "--domain", "92", "--odom-topic", topic,
           "--initialize-seconds", "0.15"],
          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
          until(lambda: receiver.snapshot().odom_count >= 3, timeout=5)
          state = receiver.snapshot()
          self.assertAlmostEqual(state.odom_z, .7918637524221748, places=6)
          np.testing.assert_allclose(state.odom_velocity, 0, atol=1e-8)
          self.assertLess(state.odom_age, .1)
          self.assertIsNone(process.poll())
          self.assertEqual(peer.observed_command()[0], 0)
          stopped.set()
          until(lambda: receiver.snapshot().odom_age > .15)
          count = receiver.snapshot().odom_count
          time.sleep(.05)
          self.assertEqual(receiver.snapshot().odom_count, count)
        finally:
          process.send_signal(signal.SIGINT)
          stdout, stderr = process.communicate(timeout=5)
        self.assertEqual(process.returncode, 0, stdout + stderr)
        self.assertIn("No motor commands", stdout)
        self.assertEqual(peer.observed_command()[0], 0)

  def test_estimator_publishes_odometry_without_motor_commands(self):
    topic = "rt/deploy_g1_estimator_test"
    with fixture(91) as (peer, native, _, stopped):
      with (
        CppTransport("lo", 91, odom_topic=topic, odom_publisher=True) as estimator,
        CppTransport("lo", 91, odom_topic=topic) as receiver,
      ):
        until(lambda: estimator.snapshot().count)
        source = estimator.snapshot()
        stamp = time.time_ns()
        estimator.publish_estimate(source.count, stamp, .81, [.1, -.2, .03])
        until(lambda: receiver.snapshot().odom_count)
        state = receiver.snapshot()
        self.assertAlmostEqual(state.odom_z, .81, places=6)
        np.testing.assert_allclose(state.odom_velocity, [.1, -.2, .03], atol=1e-7)
        with self.assertRaisesRegex(RuntimeError, "new observed LowState"):
          estimator.publish_estimate(source.count, stamp + 1, .81, [0, 0, 0])
        until(lambda: estimator.snapshot().count > source.count)
        source = estimator.snapshot()
        with self.assertRaisesRegex(RuntimeError, "timestamp"):
          estimator.publish_estimate(source.count, stamp, .81, [0, 0, 0])
        with self.assertRaisesRegex(RuntimeError, "cannot send motor"):
          estimator.send(np.zeros(29), np.ones(29), np.ones(29))
        with self.assertRaisesRegex(RuntimeError, "publisher mode"):
          native.publish_estimate(source.count, stamp + 1, .81, [0, 0, 0])
        estimator.damp()  # publisher mode must not emit LowCmd even on shutdown
        stopped.set()
        until(lambda: estimator.snapshot().age > .12)
        with self.assertRaisesRegex(RuntimeError, "fresh valid LowState"):
          estimator.publish_estimate(source.count, stamp + 2, .81, [0, 0, 0])
        self.assertEqual(peer.observed_command()[0], 0)
      self.assertEqual(peer.observed_command()[0], 0)

  def test_repeated_odometry_timestamp_does_not_refresh_watchdog(self):
    with fixture(88, odom=True) as (peer, native, remote, _):
      native.send(np.zeros(29), np.ones(29), np.ones(29))
      remote[1] = True
      deadline = time.monotonic() + 2
      while native.snapshot().stop_reason == 0 and time.monotonic() < deadline:
        try:
          native.send(np.zeros(29), np.ones(29), np.ones(29))
        except RuntimeError:
          break
        time.sleep(0.01)
      self.assertEqual(native.snapshot().stop_reason, 8)
      until(lambda: peer.observed_command()[4][2, 0] == 8)
      np.testing.assert_array_equal(peer.observed_command()[4][1], 0)

  def test_test_modes_cannot_use_robot_domain_or_interface(self):
    for net, domain in [("lo", 0), ("eth0", 1), ("lo", -1)]:
      with self.assertRaises(ValueError):
        CppTransport(net, domain, test_peer=True)
      with self.assertRaises(ValueError):
        CppTransport(net, domain, synchronous=True)

  def test_no_motor_commands_before_first_python_command(self):
    with fixture(81) as (peer, native, _, _):
      time.sleep(0.15)
      self.assertEqual(peer.observed_command()[0], 0)
      self.assertEqual(native.snapshot().stop_reason, 0)

  def test_500hz_writer_and_wire_values(self):
    with fixture(82) as (peer, native, _, _):
      q = np.linspace(-0.2, 0.2, 29, dtype=np.float32)
      kp, kd = np.full(29, 10, dtype=np.float32), np.ones(29, np.float32)
      started = time.monotonic()
      while time.monotonic() - started < 0.3:
        native.send(q, kp, kd)
        time.sleep(0.02)
      count, valid, mode, pr, values, enabled = peer.observed_command()
      self.assertGreater(count, 75)  # many DDS writes per 50 Hz Python update
      self.assertTrue(valid)
      self.assertEqual((mode, pr), (5, 0))
      np.testing.assert_array_equal(values[:, :29], [q, kp, kd])
      np.testing.assert_array_equal(enabled[:29], 1)
      np.testing.assert_array_equal(enabled[29:], 0)
      self.assertEqual(native.snapshot().stop_reason, 0)

  def test_brief_select_is_latched_in_native_callback(self):
    with fixture(83) as (peer, native, remote, _):
      native.send(np.zeros(29), np.ones(29), np.ones(29))
      remote[0] = 1 << 3
      until(lambda: native.snapshot().stop_reason == 1)
      remote[0] = 0
      until(lambda: native.snapshot().buttons == 0)
      until(lambda: peer.observed_command()[4][2, 0] == 8)
      self.assertEqual(native.snapshot().stop_reason, 1)
      np.testing.assert_array_equal(peer.observed_command()[4][1], 0)
      with self.assertRaises(RuntimeError):
        native.send(np.zeros(29), np.ones(29), np.ones(29))

  def test_B_is_a_skill_button_and_does_not_latch_native_stop(self):
    with fixture(93, synchronous=True) as (_, native, remote, _):
      remote[0] = 1 << 9
      until(lambda: native.snapshot().buttons == 1 << 9)
      native.send(np.zeros(29), np.ones(29), np.ones(29))
      self.assertEqual(native.snapshot().stop_reason, 0)

  def test_real_balance_and_motion_models_return_to_standing_over_DDS(self):
    from balance import BalancePolicy
    from deploy_g1 import A, B, START, Controller
    from deployment import Deployment, State
    from policy import MotionPolicy

    policy = MotionPolicy(DEPLOY_DIR / "assets/policy.onnx", DEPLOY_DIR / "assets/walk1_subject1.npz")
    standing = BalancePolicy(DEPLOY_DIR / "assets/standing.onnx", "standing")
    cooldown = BalancePolicy(DEPLOY_DIR / "assets/cooldown.onnx", "cooldown")
    # Validate a full motion-controller cycle using a short reference window.
    policy.num_frames = 2
    with fixture(94, synchronous=True) as (peer, native, remote, _):
      deploy = Deployment(Controller(policy, native), standing, cooldown)

      def tick(now, button=None):
        remote[0] = 0 if button is None else 1 << button
        until(lambda: native.snapshot().buttons == remote[0])
        deploy.tick(now)

      tick(0, START)
      tick(3)
      self.assertEqual(deploy.state, State.FIXEDPOSE)
      remote[2] = standing.default_q.copy()
      until(lambda: np.array_equal(native.snapshot().q, remote[2]))
      tick(3.1, A)
      tick(6.11)
      self.assertEqual(deploy.state, State.LOCO_READY)
      remote[2] = deploy.controller.start_q.copy() + .3
      until(lambda: np.array_equal(native.snapshot().q, remote[2]))
      tick(6.13, B)
      self.assertEqual(deploy.state, State.LOCO_READY)
      self.assertIn("rejected", deploy.reason)
      self.assertEqual(deploy.motion_ticks, 0)
      tick(6.15)
      remote[2] = deploy.controller.start_q.copy()
      remote[3] = policy.motion_quat[0].copy()
      until(lambda: np.array_equal(native.snapshot().q, remote[2]) and
            np.array_equal(native.snapshot().quat, remote[3]))
      tick(6.17, B)
      self.assertEqual(deploy.state, State.MIMIC)
      self.assertEqual(deploy.motion_ticks, 1)  # Frame zero on the B tick.
      tick(6.19)
      tick(6.21)
      self.assertEqual(deploy.state, State.COOLDOWN)
      tick(7.22)
      tick(7.73)
      self.assertEqual(deploy.state, State.LOCOMODE)
      tick(8, A)
      tick(11.01)
      self.assertEqual(deploy.state, State.LOCO_READY)
      tick(11.03, B)
      tick(11.05, A)
      self.assertEqual(deploy.state, State.COOLDOWN)
      tick(12.06)
      tick(12.57)
      self.assertEqual(deploy.state, State.LOCOMODE)
      until(lambda: np.array_equal(peer.observed_command()[4][1, :29], standing.kp))
      self.assertEqual(native.snapshot().stop_reason, 0)
      np.testing.assert_array_equal(peer.observed_command()[4][2, :29], standing.kd)

  def test_python_command_watchdog_without_python_damping(self):
    with fixture(84) as (peer, native, _, _):
      native.send(np.zeros(29), np.ones(29), np.ones(29))
      until(lambda: native.snapshot().stop_reason == 3)
      until(lambda: peer.observed_command()[4][2, 0] == 8)
      np.testing.assert_array_equal(peer.observed_command()[4][1], 0)

  def test_state_timeout_while_commands_are_updated(self):
    with fixture(85) as (peer, native, _, stopped):
      native.send(np.zeros(29), np.ones(29), np.ones(29))
      stopped.set()
      deadline = time.monotonic() + 2
      while native.snapshot().stop_reason == 0 and time.monotonic() < deadline:
        try:
          native.send(np.zeros(29), np.ones(29), np.ones(29))
        except RuntimeError:
          break
        time.sleep(0.01)
      self.assertEqual(native.snapshot().stop_reason, 2)
      until(lambda: peer.observed_command()[4][2, 0] == 8)

  def test_parent_ipc_EOF_causes_native_damping(self):
    with fixture(86) as (peer, native, _, _):
      native.send(np.zeros(29), np.ones(29), np.ones(29))
      until(lambda: peer.observed_command()[0] > 0)
      native.socket.shutdown(2)  # same EOF as a Python crash or SIGKILL
      until(lambda: peer.observed_command()[4][2, 0] == 8)
      np.testing.assert_array_equal(peer.observed_command()[4][1], 0)
      self.assertEqual(native.process.wait(timeout=3), 0)

  def test_crc_rejection(self):
    with (
      CppTransport("lo", 87, test_peer=True) as peer,
      CppTransport("lo", 87, synchronous=True) as native,
    ):

      def bad_received():
        peer.publish_state(
          123, np.zeros(29), np.zeros(29), [1, 0, 0, 0], np.zeros(3), corrupt=True
        )
        return native.snapshot().bad_crc > 0

      until(bad_received)
      self.assertEqual(native.snapshot().count, 0)

      def good_received():
        peer.publish_state(124, np.zeros(29), np.zeros(29), [1, 0, 0, 0], np.zeros(3))
        return native.snapshot().count > 0

      until(good_received)
      self.assertEqual(native.snapshot().tick, 124)


if __name__ == "__main__":
  unittest.main()
