# Copyright 2026 The robotics-antigravity-isaac authors.
# Licensed under the Apache License, Version 2.0 (see licenses/Apache-2.0.txt
# and licenses/robotics-antigravity-isaac-NOTICE.txt in the repo root).
#
# Source: https://github.com/Shiki42/robotics-antigravity-isaac at commit
# 14a4944, file skills/isaac-piperx-harness/scripts/piperx_kinematics.py (an
# Isaac Sim / Piper X port of google-deepmind/robotics-antigravity-plugin at
# 0f640d8622c5d6335f068927d68a25958d0dda9a).
#
# Modifications for a2r (2026-11-29):
#   * The joint chain of assets/piper_x_pads.urdf is embedded below
#     (`EMBEDDED_CHAIN`) and is the default, so this module needs no URDF file;
#     `urdf_path` still overrides it.
#   * `DEFAULT_URDF` is None instead of a path next to the upstream script.
#   * TCP frame convention changed to a2r's (one convention for the env, the
#     spec frames, this module, the planner and the harness): the TCP frame
#     keeps the ORIENTATION OF link6 (a2r `ContactEnv.tcp_pose`), i.e. the
#     upstream `gripper_base` orientation rotated by Rz(-90 deg). Fingers
#     close along +-X_tcp (upstream: +-Y_ee), slim axis is Y_tcp, approach
#     stays +Z_tcp. Implemented by the new constructor argument `tcp_rot`
#     (rotation of the TCP frame in `gripper_base`; default: link6's
#     orientation taken from the chain; pass np.eye(3) for upstream's frame)
#     and by `top_down_rotation`, which now returns the SAME physical gripper
#     pose as upstream for the same yaw, expressed in the a2r TCP frame.
#   * `tcp_offset` (translation, still in `gripper_base`) was already a
#     constructor parameter upstream. The a2r harness passes the env's measured
#     base pose and a `tcp_offset` derived from `env.tcp_offset` (harness.py).
#   * `solve_ik` docstring only: it now states upstream's acceptance test
#     (`success` up to TWICE the tolerances passed). The test itself is the
#     upstream line, unchanged.
#
# Modifications for a2r (2026-11-30, speed only; issue #578):
#   * When numba is importable (`kernels.ENABLED`, see kernels.py), `fk`,
#     `jacobian`, `link_transforms` and the inner damped-least-squares loop of
#     `solve_ik` (one restart: FK, Jacobian, rotation error, 6x6 / 3x3 solve,
#     step clamp, joint clip) run as compiled kernels from `kernels.py`. Same
#     formulas, branches and constants; results agree with the numpy code to
#     ~1e-15 (rounding order; the linear solve is Gaussian elimination with
#     partial pivoting instead of LAPACK). Restart seeding, the RNG, the
#     acceptance test, `accept_fn` and the scoring are the Python code below,
#     unchanged. Without numba every method runs the original numpy code.
#   * New: `link_frames_array` (compiled path only; used by the planner) and
#     the precomputed chain arrays `_k_*` set in `__init__`.
#   * Compiled path only: a joint vector with fewer than six values raises
#     ValueError (`kernels.joint_vector`; the numpy code zips the joints and
#     silently uses fewer), and with `damping=0` an exactly singular J J^T
#     raises `LinAlgError("Singular matrix")` as `np.linalg.solve` does in
#     the numpy loop. When numba imports but cannot cache or compile the
#     kernels, `kernels.ENABLED` is False and the numpy code runs.
# Reused in a2r/benchmark/bimanual_rl/harness for dual-arm Piper X (isolated from contact_rl).
"""Pure-numpy forward / inverse kinematics for the Piper X arm (from its URDF).

No Isaac, no MuJoCo: this module can be imported anywhere (planner, offline
scripts, unit checks). The harness uses it for IK; the motion planner uses it
for its collision-sphere chain. All poses are in the WORLD frame, given the
robot base pose you spawned the robot at (`base_pos`, `base_quat_wxyz`).

Frames (upstream verified `gripper_base` against Isaac Sim body poses):
  * `gripper_base`: +Z = approach axis (points from wrist toward fingertips),
    +Y = closing axis (fingers slide along +-Y), +X = slim axis.
  * TCP (a2r convention): origin = `gripper_base` translated by `TCP_OFFSET`
    = pad centre between the two finger pads (pads span z = 0.126..0.138 m in
    `gripper_base`); orientation = link6's, so +Z_tcp = approach axis,
    +-X_tcp = closing axis (gripper_link1 is on the +X_tcp side, gripper_link2
    on the -X_tcp side), Y_tcp = slim axis. Every rotation this module takes
    or returns for the TCP (`fk`, `solve_ik`, `top_down_rotation`) uses this
    frame.
  * Gripper opening width w in [0, 0.100] m: gripper_joint1 = +w/2,
    gripper_joint2 = -w/2 (both fingers mimic).
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import kernels as _kern  # a2r: compiled FK / Jacobian / IK iteration (numba), numpy fallback below

DEFAULT_URDF = None  # a2r: the chain is embedded, see EMBEDDED_CHAIN below

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
GRIPPER_JOINTS = ("gripper_joint1", "gripper_joint2")
TCP_OFFSET = np.array([0.0, 0.0, 0.132])  # in gripper_base frame (pad centre)
FINGERTIP_OFFSET = np.array([0.0, 0.0, 0.140])  # approx. outer fingertip end
GRIPPER_MAX_WIDTH_M = 0.100
# "Ready" pose: TCP at (0.24, 0, 0.13) m in the base frame, gripper pointing
# straight down (top_down_rotation(0)). NOTE: on this arm joint4 is a wrist
# PITCH limited to +-89 deg, so a vertical (top-down) TCP is only reachable for
# TCP heights below ~0.14 m above the base plane (see harness SKILL.md).
Q_READY = np.array([0.0, 1.3225, -1.0447, 1.38, 0.0, 0.0])


# ---------------------------------------------------------------------------
# small SE(3) helpers
# ---------------------------------------------------------------------------
def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
  """URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
  cr, sr = math.cos(roll), math.sin(roll)
  cp, sp = math.cos(pitch), math.sin(pitch)
  cy, sy = math.cos(yaw), math.sin(yaw)
  return np.array([
      [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
      [-sp, cp * sr, cp * cr],
  ])


def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
  w, x, y, z = np.asarray(q, dtype=np.float64) / max(1e-12, float(np.linalg.norm(q)))
  return np.array([
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ])


def matrix_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
  r = np.asarray(r, dtype=np.float64).reshape(3, 3)
  tr = np.trace(r)
  if tr > 0:
    s = math.sqrt(tr + 1.0) * 2
    q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
  elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
    s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
    q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
  elif r[1, 1] > r[2, 2]:
    s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
    q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
  else:
    s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
    q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
  q = np.asarray(q)
  if q[0] < 0:
    q = -q
  return q / np.linalg.norm(q)


def make_transform(pos=None, rot=None) -> np.ndarray:
  t = np.eye(4)
  if rot is not None:
    t[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
  if pos is not None:
    t[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
  return t


def invert_transform(t: np.ndarray) -> np.ndarray:
  out = np.eye(4)
  r = t[:3, :3]
  out[:3, :3] = r.T
  out[:3, 3] = -r.T @ t[:3, 3]
  return out


def _axis_angle(axis: np.ndarray, ang: float) -> np.ndarray:
  a = np.asarray(axis, dtype=np.float64)
  a = a / max(1e-12, float(np.linalg.norm(a)))
  k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
  return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)


def rotation_error(r_cur: np.ndarray, r_tgt: np.ndarray) -> np.ndarray:
  """World-frame rotation vector taking r_cur to r_tgt."""
  r_err = r_tgt @ r_cur.T
  cos_t = np.clip((np.trace(r_err) - 1.0) * 0.5, -1.0, 1.0)
  ang = math.acos(cos_t)
  if ang < 1e-9:
    return np.zeros(3)
  if abs(math.pi - ang) < 1e-6:
    # 180 deg: pick axis from the symmetric part
    w = np.sqrt(np.clip((np.diag(r_err) + 1.0) * 0.5, 0.0, None))
    i = int(np.argmax(w))
    axis = r_err[:, i] + np.eye(3)[:, i]
    axis /= np.linalg.norm(axis)
    return axis * ang
  v = np.array([r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]])
  return v * (ang / (2.0 * math.sin(ang)))


def top_down_rotation(yaw: float = 0.0) -> np.ndarray:
  """TCP rotation (a2r TCP frame) with approach (+Z_tcp) pointing to world -Z.

  yaw = 0: the fingers close along the world / env Y axis (+X_tcp, the closing
  axis, points to world -Y; +Y_tcp, the slim axis, points to world -X).
  `yaw` turns the gripper about world +Z: at yaw = pi/2 the fingers close
  along world X (+X_tcp = world +X). In general
  X_tcp = (sin yaw, -cos yaw, 0), Y_tcp = (-cos yaw, -sin yaw, 0).

  a2r: same physical gripper pose as upstream's `top_down_rotation(yaw)`
  (jaws along world Y at yaw 0), expressed in the a2r TCP frame instead of
  the `gripper_base` frame.
  """
  z = np.array([0.0, 0.0, -1.0])
  x = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
  y = np.cross(z, x)
  return np.stack([x, y, z], axis=1)


# ---------------------------------------------------------------------------
# URDF chain
# ---------------------------------------------------------------------------
class _Joint:
  __slots__ = ("name", "type", "parent", "child", "origin", "axis", "lower", "upper", "effort", "velocity")


def parse_urdf(path: str) -> dict[str, _Joint]:
  root = ET.parse(path).getroot()
  joints: dict[str, _Joint] = {}
  for j in root.findall("joint"):
    jt = _Joint()
    jt.name = j.get("name")
    jt.type = j.get("type")
    jt.parent = j.find("parent").get("link")
    jt.child = j.find("child").get("link")
    o = j.find("origin")
    xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
    rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    jt.origin = make_transform(xyz, rpy_to_matrix(*rpy))
    a = j.find("axis")
    jt.axis = np.array([float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()])
    lim = j.find("limit")
    jt.lower = float(lim.get("lower", "0")) if lim is not None else 0.0
    jt.upper = float(lim.get("upper", "0")) if lim is not None else 0.0
    jt.effort = float(lim.get("effort", "0")) if lim is not None else 0.0
    jt.velocity = float(lim.get("velocity", "0")) if lim is not None else 0.0
    joints[jt.name] = jt
  return joints


# a2r: joints of upstream assets/piper_x_pads.urdf, copied value for value.
# (name, type, parent, child, xyz, rpy, axis, lower, upper)
EMBEDDED_CHAIN = (
    ("joint1", "revolute", "base_link", "link1", (0.0, 0.0, 0.123), (0.0, 0.0, 3.1415926), (0, 0, 1), -2.6179938, 2.6179938),
    ("joint2", "revolute", "link1", "link2", (0.0, 0.0, 0.0), (-1.5707963, -3.005806, -3.1415926), (0, 0, 1), 0.0, 3.1415926),
    ("joint3", "revolute", "link2", "link3", (0.28503, 0.0, 0.0), (0.0, 0.0, 2.8380798), (0, 0, 1), -2.9670597, 0.0),
    ("joint4", "revolute", "link3", "link4", (0.27364, 0.0, 0.0), (0.0, 0.0, 0.0806342), (0, 0, 1), -1.553343, 1.553343),
    ("joint5", "revolute", "link4", "link5", (0.07466, 0.0, 0.0), (-1.5707963, 1.5707963, 0.0), (0, 0, 1), -1.553343, 1.553343),
    ("joint6", "revolute", "link5", "link6", (0.0, -0.035, 0.0), (1.5707963, 0.0, 0.0), (0, 0, 1), -2.0943951, 2.0943951),
    ("flange_joint", "fixed", "link6", "flange_link", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1, 0, 0), 0.0, 0.0),
    ("gripper_base_joint", "fixed", "flange_link", "gripper_base", (0.0, 0.0, 0.0045), (0.0, 0.0, 1.5707963), (1, 0, 0), 0.0, 0.0),
    ("gripper_joint1", "prismatic", "gripper_base", "gripper_link1", (0.0, 0.0, 0.138), (1.5707963, 0.0, 0.0), (0, 0, 1), 0.0, 0.05),
    ("gripper_joint2", "prismatic", "gripper_base", "gripper_link2", (0.0, 0.0, 0.138), (1.5707963, 0.0, -3.1415926), (0, 0, -1), -0.05, 0.0),
    ("piper_x_camera_joint", "fixed", "gripper_base", "camera", (-0.073096, -0.0115, 0.03805), (0.0, -1.22, 0.0), (1, 0, 0), 0.0, 0.0),
)


def embedded_joints() -> dict[str, _Joint]:
  """The same dict `parse_urdf` returns, built from `EMBEDDED_CHAIN`."""
  joints: dict[str, _Joint] = {}
  for name, kind, parent, child, xyz, rpy, axis, lower, upper in EMBEDDED_CHAIN:
    jt = _Joint()
    jt.name, jt.type, jt.parent, jt.child = name, kind, parent, child
    jt.origin = make_transform(xyz, rpy_to_matrix(*rpy))
    jt.axis = np.array(axis, dtype=np.float64)
    jt.lower, jt.upper = float(lower), float(upper)
    jt.effort, jt.velocity = 0.0, 0.0
    joints[name] = jt
  return joints


class PiperXKinematics:
  """FK/IK for Piper X in the world frame."""

  def __init__(
      self,
      urdf_path: str | None = None,
      base_pos: Sequence[float] = (0.0, 0.0, 0.0),
      base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
      tcp_offset: Sequence[float] = TCP_OFFSET,
      tcp_rot: np.ndarray | None = None,
  ):
    # a2r: fall back to the embedded chain when no URDF path is given.
    self.urdf_path = os.path.abspath(urdf_path) if urdf_path else None
    self.joints = parse_urdf(self.urdf_path) if self.urdf_path else embedded_joints()
    self.arm = [self.joints[n] for n in ARM_JOINTS]
    self.q_min = np.array([j.lower for j in self.arm])
    self.q_max = np.array([j.upper for j in self.arm])
    self.dof = 6
    self.joint_names = list(ARM_JOINTS)
    self.tcp_offset = np.asarray(tcp_offset, dtype=np.float64).reshape(3)
    self.set_base_pose(base_pos, base_quat_wxyz)
    # fixed chain link6 -> gripper_base
    self._t_l6_gb = self.joints["flange_joint"].origin @ self.joints["gripper_base_joint"].origin
    self._t_gb_cam = self.joints["piper_x_camera_joint"].origin
    # a2r: orientation of the TCP frame in gripper_base. Default = link6's
    # orientation (a2r env TCP convention); np.eye(3) gives upstream's frame.
    self.tcp_rot = (self._t_l6_gb[:3, :3].T.copy() if tcp_rot is None
                    else np.asarray(tcp_rot, dtype=np.float64).reshape(3, 3).copy())
    # a2r: the fixed chain as arrays for kernels.py (joint origins, unit axes, fixed frames, finger joints).
    self._k_origins = np.ascontiguousarray([j.origin for j in self.arm], dtype=np.float64)
    self._k_axes = np.ascontiguousarray(
        [np.asarray(j.axis, dtype=np.float64) / max(1e-12, float(np.linalg.norm(j.axis))) for j in self.arm])
    self._k_fl = np.ascontiguousarray(self.joints["flange_joint"].origin, dtype=np.float64)
    self._k_gb = np.ascontiguousarray(self.joints["gripper_base_joint"].origin, dtype=np.float64)
    self._k_cam = np.ascontiguousarray(self._t_gb_cam, dtype=np.float64)
    self._k_g_origins = np.ascontiguousarray([self.joints[n].origin for n in GRIPPER_JOINTS], dtype=np.float64)
    self._k_g_axes = np.ascontiguousarray([self.joints[n].axis for n in GRIPPER_JOINTS], dtype=np.float64)
    self._k_l6_gb = np.ascontiguousarray(self._t_l6_gb, dtype=np.float64)

  def _k_tool(self):
    """a2r: (tcp_offset, tcp_rot) as float64 arrays; read on every call because callers reassign them."""
    return (np.ascontiguousarray(self.tcp_offset, dtype=np.float64).reshape(3),
            np.ascontiguousarray(self.tcp_rot, dtype=np.float64).reshape(3, 3))

  def set_base_pose(self, base_pos, base_quat_wxyz) -> None:
    self.base_pos = np.asarray(base_pos, dtype=np.float64).reshape(3)
    self.base_quat_wxyz = np.asarray(base_quat_wxyz, dtype=np.float64).reshape(4)
    self.T_world_base = make_transform(self.base_pos, quat_wxyz_to_matrix(self.base_quat_wxyz))

  # -- forward kinematics ---------------------------------------------------
  def link_transforms(self, q: Sequence[float], gripper_width: float | None = None) -> dict[str, np.ndarray]:
    """World 4x4 transforms of base_link, link1..6, flange_link, gripper_base,
    camera, tcp and (if `gripper_width` is given) gripper_link1/2."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)[:6]
    if _kern.ENABLED:  # a2r: compiled path, same frames
      f = self.link_frames_array(q, gripper_width)
      names = _kern.FRAME_NAMES if gripper_width is not None else _kern.FRAME_NAMES[:11]
      return {n: f[i] for i, n in enumerate(names)}
    out = {"base_link": self.T_world_base.copy()}
    t = self.T_world_base
    for j, qi in zip(self.arm, q):
      t = t @ j.origin @ make_transform(None, _axis_angle(j.axis, qi))
      out[j.child] = t
    t_fl = t @ self.joints["flange_joint"].origin
    out["flange_link"] = t_fl
    t_gb = t_fl @ self.joints["gripper_base_joint"].origin
    out["gripper_base"] = t_gb
    out["camera"] = t_gb @ self._t_gb_cam
    out["tcp"] = t_gb @ make_transform(self.tcp_offset, self.tcp_rot)  # a2r: TCP frame orientation
    if gripper_width is not None:
      h = 0.5 * float(np.clip(gripper_width, 0.0, GRIPPER_MAX_WIDTH_M))
      for name, val in (("gripper_joint1", h), ("gripper_joint2", -h)):
        j = self.joints[name]
        out[j.child] = t_gb @ j.origin @ make_transform(j.axis * val)
    return out

  def link_frames_array(self, q, gripper_width: float | None = None) -> np.ndarray:
    """a2r: (13, 4, 4) world transforms in `kernels.FRAME_NAMES` order (compiled path only; the finger frames
    are zeros when `gripper_width` is None)."""
    off, rot = self._k_tool()
    return _kern.link_frames(
        _kern.joint_vector(q), self.T_world_base, self._k_origins, self._k_axes,
        self._k_fl, self._k_gb, self._k_cam, self._k_l6_gb, off, rot, self._k_g_origins, self._k_g_axes,
        0.0 if gripper_width is None else float(gripper_width), gripper_width is not None)

  def fk(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """TCP (pad centre) world position and 3x3 rotation (a2r TCP frame: link6 orientation)."""
    if _kern.ENABLED:  # a2r: compiled path
      off, rot = self._k_tool()
      return _kern.tcp_pose(_kern.joint_vector(q), self.T_world_base,
                            self._k_origins, self._k_axes, self._k_l6_gb, off, rot)
    t = self.link_transforms(q)["tcp"]
    return t[:3, 3].copy(), t[:3, :3].copy()

  def fk_frame(self, q: Sequence[float], frame: str = "tcp") -> np.ndarray:
    return self.link_transforms(q, gripper_width=0.0)[frame]

  def jacobian(self, q: Sequence[float]) -> np.ndarray:
    """6x6 geometric Jacobian of the TCP ([v; w]) in the world frame."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)[:6]
    if _kern.ENABLED:  # a2r: compiled path
      return _kern.jacobian(_kern.joint_vector(q), self.T_world_base, self._k_origins, self._k_axes,
                            self._k_l6_gb, self._k_tool()[0])
    t = self.T_world_base
    axes, origins = [], []
    for j, qi in zip(self.arm, q):
      tj = t @ j.origin
      axes.append(tj[:3, :3] @ j.axis)
      origins.append(tj[:3, 3])
      t = tj @ make_transform(None, _axis_angle(j.axis, qi))
    p = (t @ self._t_l6_gb @ make_transform(self.tcp_offset))[:3, 3]
    jac = np.zeros((6, 6))
    for i in range(6):
      jac[:3, i] = np.cross(axes[i], p - origins[i])
      jac[3:, i] = axes[i]
    return jac

  # -- inverse kinematics ---------------------------------------------------
  def solve_ik(
      self,
      target_pos: Sequence[float],
      target_rot: np.ndarray | None = None,
      q_seed: Sequence[float] | None = None,
      pos_tol_m: float = 1e-3,
      rot_tol_rad: float = 1.5e-2,
      num_restarts: int = 12,
      max_iters: int = 200,
      damping: float = 1e-2,
      rot_weight: float = 0.3,
      rng_seed: int = 0,
      accept_fn=None,
  ) -> dict[str, Any]:
    """Multi-start damped-least-squares IK for the TCP.

    `target_rot=None` solves position only. `accept_fn(q) -> bool` lets callers
    reject solutions (e.g. collision checks); the closest-to-seed accepted
    solution is returned. Returns {"success", "q", "pos_err_m", "rot_err_rad"}.

    a2r: `success` is upstream's test and is looser than the tolerances read:
    the iteration stops at `pos_tol_m` / `rot_tol_rad`, but a restart counts as
    solved when its errors are below TWICE those values (defaults: 2 mm and
    0.03 rad). `pos_err_m` / `rot_err_rad` are the errors of the returned `q`
    (rot 0.0 for position-only); compare them yourself when the task needs a
    tighter pose than that.
    """
    tgt_p = np.asarray(target_pos, dtype=np.float64).reshape(3)
    tgt_r = None if target_rot is None else np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
    seed = Q_READY.copy() if q_seed is None else np.clip(np.asarray(q_seed, dtype=np.float64).reshape(-1)[:6], self.q_min, self.q_max)
    rng = np.random.default_rng(rng_seed)
    best = None
    best_score = float("inf")
    if _kern.ENABLED:  # a2r: the iteration below, compiled (kernels.ik_iterate)
      k_off, k_rot = self._k_tool()
      k_qmin = np.ascontiguousarray(self.q_min, dtype=np.float64).reshape(6)
      k_qmax = np.ascontiguousarray(self.q_max, dtype=np.float64).reshape(6)
      k_tgt_r = np.eye(3) if tgt_r is None else np.ascontiguousarray(tgt_r)
    for attempt in range(max(1, num_restarts)):
      if attempt == 0:
        q = seed.copy()
      elif attempt == 1:
        q = Q_READY.copy()
      else:
        q = rng.uniform(self.q_min, self.q_max)
      if _kern.ENABLED:
        q = _kern.ik_iterate(
            np.ascontiguousarray(q, dtype=np.float64), np.ascontiguousarray(tgt_p), k_tgt_r, tgt_r is not None,
            float(pos_tol_m), float(rot_tol_rad), int(max_iters), float(damping), float(rot_weight), k_qmin, k_qmax,
            self.T_world_base, self._k_origins, self._k_axes, self._k_l6_gb, k_off, k_rot)
      for _ in range(0 if _kern.ENABLED else max_iters):
        p, r = self.fk(q)
        e_p = tgt_p - p
        if tgt_r is not None:
          e_r = rotation_error(r, tgt_r)
          err = np.concatenate([e_p, rot_weight * e_r])
          jac = self.jacobian(q)
          jac[3:] *= rot_weight
        else:
          e_r = np.zeros(3)
          err = e_p
          jac = self.jacobian(q)[:3]
        if np.linalg.norm(e_p) < pos_tol_m and np.linalg.norm(e_r) < rot_tol_rad:
          break
        jjt = jac @ jac.T + (damping ** 2) * np.eye(jac.shape[0])
        dq = jac.T @ np.linalg.solve(jjt, err)
        n = np.linalg.norm(dq)
        if n > 0.3:
          dq *= 0.3 / n
        q = np.clip(q + dq, self.q_min, self.q_max)
      p, r = self.fk(q)
      pe = float(np.linalg.norm(tgt_p - p))
      re = float(np.linalg.norm(rotation_error(r, tgt_r))) if tgt_r is not None else 0.0
      ok = pe < pos_tol_m * 2 and re < rot_tol_rad * 2
      if ok and accept_fn is not None and not accept_fn(q):
        ok = False
      score = (0.0 if ok else 1e3 + pe * 100 + re) + 0.01 * float(np.linalg.norm(q - seed))
      if score < best_score:
        best_score = score
        best = {"success": bool(ok), "q": q.copy(), "pos_err_m": pe, "rot_err_rad": re}
      if ok and attempt >= 1:
        break
    return best

  # -- gripper helpers --------------------------------------------------------
  @staticmethod
  def gripper_joint_targets(width_m: float) -> np.ndarray:
    h = 0.5 * float(np.clip(width_m, 0.0, GRIPPER_MAX_WIDTH_M))
    return np.array([h, -h])

  @staticmethod
  def gripper_width_from_joints(q_g: Sequence[float]) -> float:
    q_g = np.asarray(q_g, dtype=np.float64).reshape(-1)
    return float(q_g[0] - q_g[1])
