"""Local IPC client for the Linux Unitree SDK2 bridge. Angles use SDK motor order."""

from __future__ import annotations

import os
import socket
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STOP_REASONS = {
  1: "emergency stop (select)",
  2: "no fresh valid LowState for 0.1 s",
  3: "no Python command for 0.1 s",
  4: "damping requested",
  5: "DDS write failed",
  6: "invalid joint or IMU reading",
  7: "G1 mode_machine changed during control",
  8: "pelvis odometry invalid or stale for 0.1 s",
  9: "LowState is not in serial pitch/roll (PR) mode",
}
STATE_HEADER = struct.Struct("<IIIIQQdQdf")


@dataclass
class State:
  tick: int
  mode_machine: int
  buttons: int
  stop_reason: int
  count: int
  bad_crc: int
  age: float
  odom_count: int
  odom_age: float
  odom_z: float
  q: np.ndarray
  dq: np.ndarray
  quat: np.ndarray
  gyro: np.ndarray
  odom_velocity: np.ndarray


class CppTransport:
  def __init__(
    self,
    net: str,
    domain: int = 0,
    *,
    odom_topic=None,
    odom_publisher=False,
    synchronous=False,
    test_peer=False,
  ):
    if not net or domain < 0:
      raise ValueError("specify a network interface and a nonnegative DDS domain")
    if (synchronous or test_peer) and (net != "lo" or domain <= 0):
      raise ValueError("test modes require lo and a nonzero DDS domain")
    if odom_topic is not None and not odom_topic.strip():
      raise ValueError("specify the DDS topic for the pelvis state estimator")
    if odom_publisher and (not odom_topic or synchronous or test_peer):
      raise ValueError("odometry publisher requires a topic and cannot use test modes")
    if sys.platform != "linux":
      raise RuntimeError("live SDK2 transport requires Linux x86_64 or aarch64")
    executable = Path(__file__).resolve().parent / "build" / "g1_bridge"
    if not executable.is_file():
      raise RuntimeError("C++ bridge missing. Run: bash setup_cpp.sh")
    self.socket, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    self.socket.settimeout(10)
    self.lock = threading.Lock()
    self.closed = False
    command = [
      str(executable),
      "--fd",
      str(child.fileno()),
      "--net",
      net,
      "--domain",
      str(domain),
    ]
    if odom_topic is not None:
      command.extend(("--odom-topic", odom_topic))
    if odom_publisher:
      command.append("--odom-publisher")
    if synchronous:
      command.append("--synchronous")
    if test_peer:
      command.append("--test-peer")
    # SDK logging must not share the binary IPC stream. Native process has no GIL.
    env = os.environ.copy()
    env.pop(
      "CYCLONEDDS_URI", None
    )  # --net/domain explicitly select DDS, including test isolation
    try:
      self.process = subprocess.Popen(
        command, pass_fds=(child.fileno(),), start_new_session=True, env=env
      )
    except BaseException:
      self.socket.close()
      raise
    finally:
      child.close()
    try:
      version = struct.unpack("<I", self._receive())[0]
      if version != 3:
        raise RuntimeError(
          f"Unsupported native protocol version {version}; rebuild with bash setup_cpp.sh"
        )
    except BaseException:
      self.close()
      raise
    self.socket.settimeout(2)

  def _receive(self):
    packet = self.socket.recv(4096)
    if len(packet) < 4:
      raise RuntimeError("C++ SDK process exited; check its console error")
    if struct.unpack_from("<I", packet)[0]:
      raise RuntimeError(packet[4:].decode("utf-8", "replace"))
    return packet[4:]

  def _rpc(self, op, payload=b""):
    with self.lock:
      self.socket.sendall(struct.pack("<I", op) + payload)
      return self._receive()

  def snapshot(self):
    data = self._rpc(1)
    if len(data) != STATE_HEADER.size + 68 * 4:
      raise RuntimeError("invalid LowState packet from C++ bridge")
    header = STATE_HEADER.unpack_from(data)
    values = np.frombuffer(data, dtype="<f4", offset=STATE_HEADER.size).copy()
    return State(
      *header, values[:29], values[29:58], values[58:62], values[62:65], values[65:68]
    )

  def send(self, q, kp, kd):
    arrays = [np.asarray(a, dtype="<f4") for a in (q, kp, kd)]
    if any(a.shape != (29,) or not np.isfinite(a).all() for a in arrays):
      raise ValueError("q, kp and kd must each be 29 finite values")
    if (arrays[1] < 0).any() or (arrays[2] < 0).any():
      raise ValueError("PD gains must be nonnegative")
    self._rpc(2, b"".join(a.tobytes() for a in arrays))

  def damp(self):
    self._rpc(4)

  def publish_state(self, tick, q, dq, quat, gyro, *, buttons=0, mode=5, corrupt=False):
    arrays = [np.asarray(a, dtype="<f4") for a in (q, dq, quat, gyro)]
    if [a.shape for a in arrays] != [(29,), (29,), (4,), (3,)]:
      raise ValueError("invalid test state dimensions")
    self._rpc(
      7 if corrupt else 5,
      struct.pack("<III", tick, mode, buttons) + b"".join(a.tobytes() for a in arrays),
    )

  def observed_command(self):
    data = self._rpc(6)
    count, valid, mode, mode_pr = struct.unpack_from("<QIII", data)
    values = (
      np.frombuffer(data, dtype="<f4", count=105, offset=20).copy().reshape(3, 35)
    )
    enabled = np.frombuffer(data, dtype="<u4", count=35, offset=440).copy()
    return count, bool(valid), mode, mode_pr, values, enabled

  def publish_odom(self, tick, z, velocity):
    velocity = np.asarray(velocity, dtype="<f4")
    if velocity.shape != (3,):
      raise ValueError("invalid test odometry velocity dimensions")
    self._rpc(8, struct.pack("<If", tick, z) + velocity.tobytes())

  def publish_estimate(self, sample_count, stamp_ns, z, velocity):
    """Publisher mode only: publish once per observed LowState sample, without LowCmd."""
    values = np.asarray([z, *velocity], dtype="<f4")
    if values.shape != (4,) or not np.isfinite(values).all():
      raise ValueError("height and velocity must be four finite values")
    if not 0 < sample_count < 2**64 or not 0 < stamp_ns < 2**63:
      raise ValueError("sample count and nanosecond timestamp must be positive integers")
    self._rpc(9, struct.pack("<Qq", sample_count, stamp_ns) + values.tobytes())

  def close(self):
    if self.closed:
      return
    self.closed = True
    self.socket.close()  # EOF triggers native damping if any command was armed
    if hasattr(self, "process"):
      try:
        self.process.wait(timeout=3)
      except subprocess.TimeoutExpired:
        self.process.terminate()
        try:
          self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
          self.process.kill()
          self.process.wait()

  def __enter__(self):
    return self

  def __exit__(self, *_):
    self.close()
