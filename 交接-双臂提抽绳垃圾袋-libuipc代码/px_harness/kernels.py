# Copyright 2026 The robotics-antigravity-isaac authors; a2r changes 2026.
# Licensed under the Apache License, Version 2.0 (see licenses/Apache-2.0.txt
# and licenses/robotics-antigravity-isaac-NOTICE.txt in the repo root).
#
# a2r (2026-11-30): new file. Scalar-loop re-implementations, for numba, of the
# arithmetic in kinematics.py and motion_planner.py (both derived from
# Shiki42/robotics-antigravity-isaac 14a4944 / google-deepmind/
# robotics-antigravity-plugin 0f640d8622c5d6335f068927d68a25958d0dda9a, see
# their file headers and THIRD_PARTY.md). The frame-block broad phase of the
# self-collision tests is a2r's.
# Reused in a2r/benchmark/bimanual_rl/harness for dual-arm Piper X (isolated from contact_rl).
"""Compiled inner loops for ``kinematics.py`` and ``motion_planner.py`` (numba, with the numpy code as fallback).

Why. The copied kinematics and planner are numpy on 3-vectors and 4x4 matrices: one TCP FK + Jacobian costs about
0.6 ms of interpreter and small-array overhead, and IK with its collision checks is most of ``approach.reach``
(issue #578). The functions here do the same arithmetic in scalar loops compiled by numba ``@njit(cache=True)``.

Selection. ``ENABLED`` is True when ``import numba`` works, the environment variable ``A2R_HARNESS_NUMBA`` is not
``0`` and the kernels compile. When it is False nothing here is called and ``kinematics.py`` / ``motion_planner.py``
run their original numpy code, so the harness still imports and works without numba (or with
``A2R_HARNESS_NUMBA=0``, e.g. to compare the two paths). numba that imports but cannot be used also falls back,
with one line on stderr saying why: no writable cache location (``@njit(cache=True)`` raises at decoration when
neither this directory nor numba's user-wide cache is writable and ``NUMBA_CACHE_DIR`` is unset), or a kernel that
fails to compile. To catch the second case before any caller has taken the compiled path, ``ENABLED`` is not set at
import: the first read of ``kernels.ENABLED`` (module ``__getattr__``) compiles, or loads from the cache, every public
kernel on small arguments of the callers' types and then fixes the value for the process.

Numerics. Same formulas and the same branch tests as the numpy code they replace; only the rounding of sums and
products may differ (last bits, ~1e-16 relative). The 6x6 (or 3x3, position-only) damped least-squares system is
solved by Gaussian elimination with partial pivoting instead of LAPACK ``gesv`` (numba's ``np.linalg`` needs SciPy,
which the planning workers do not have); an exactly zero pivot raises ``numpy.linalg.LinAlgError("Singular
matrix")`` as ``np.linalg.solve`` does (possible only with ``damping=0``). Arm joint vectors must hold at least six
values (``joint_vector``; the kernels index them without bounds checks). Non-finite values: a configuration with a
NaN or infinite joint is invalid in ``arm_config_valid`` and a non-finite sphere centre counts as a hit in
``spheres_hit_scene`` (the numpy code in ``motion_planner.py`` gives the same answers).

Compile cache. ``cache=True`` stores the machine code next to this file (``__pycache__/*.nbi``, ``*.nbc``); when
that directory is not writable numba uses its user-wide cache (``$XDG_CACHE_HOME`` or ``~/.cache``, under
``numba``), or ``NUMBA_CACHE_DIR`` when set. The first process with an empty cache compiles (a few seconds, once per
source change); later processes, including the spawned planning workers, only load it. Compilation is lazy: the
first read of ``ENABLED``, not the import, pays it.

Frames returned by ``link_frames`` (fixed order, ``FRAME_NAMES``): the world 4x4 transforms of base_link, link1..6,
flange_link, gripper_base, camera, tcp, gripper_link1, gripper_link2.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

FRAME_NAMES = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "flange_link", "gripper_base",
               "camera", "tcp", "gripper_link1", "gripper_link2")
FRAME_INDEX = {n: i for i, n in enumerate(FRAME_NAMES)}

_numba_njit = None
if os.environ.get("A2R_HARNESS_NUMBA", "1") != "0":
  try:
    from numba import njit as _numba_njit
  except Exception:  # noqa: BLE001  (missing, or broken against this numpy: use the numpy code)
    _numba_njit = None


def _fall_back(reason: str) -> None:
  """Turn the compiled path off for this process and say why (one line on stderr)."""
  global _numba_njit
  globals()["ENABLED"] = False
  if _numba_njit is not None:
    print(f"a2r harness kernels: numba unusable, using the numpy code ({reason})", file=sys.stderr, flush=True)
  _numba_njit = None


def njit(*args, **kwargs):
  """``numba.njit`` while numba is usable; after a failure (or without numba) the plain Python function, which is
  never called because ``ENABLED`` is then False."""
  def deco(f):
    if _numba_njit is None:
      return f
    try:
      return _numba_njit(**kwargs)(f)
    except Exception as e:  # noqa: BLE001  e.g. "cannot cache function ...: no locator available"
      _fall_back(f"{type(e).__name__} at decoration of {f.__name__}: {e}")
      return f
  if len(args) == 1 and callable(args[0]) and not kwargs:
    return deco(args[0])
  return deco


def joint_vector(q) -> np.ndarray:
  """The first six values of ``q`` as a contiguous float64 (6,) array; ValueError when ``q`` has fewer than six
  (the kernels index q[0..5] without bounds checks)."""
  q = np.ascontiguousarray(q, dtype=np.float64).reshape(-1)
  if q.size < 6:
    raise ValueError(f"expected 6 arm joint values, got {q.size}")
  return q[:6]


# ---------------------------------------------------------------------------
# small dense helpers (explicit loops; numba unrolls / vectorises them)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _mul44(a, b, out):
  for i in range(4):
    for j in range(4):
      s = 0.0
      for k in range(4):
        s += a[i, k] * b[k, j]
      out[i, j] = s


@njit(cache=True)
def _joint_rot(axis, ang, out):
  """4x4 of ``kinematics._axis_angle(axis, ang)``: I + sin(ang) K + (1 - cos(ang)) K @ K (axis already unit)."""
  ax, ay, az = axis[0], axis[1], axis[2]
  s = math.sin(ang)
  c1 = 1.0 - math.cos(ang)
  # K = [[0, -az, ay], [az, 0, -ax], [-ay, ax, 0]];  K @ K below
  kk00 = -az * az - ay * ay
  kk01 = ay * ax
  kk02 = az * ax
  kk10 = ax * ay
  kk11 = -az * az - ax * ax
  kk12 = az * ay
  kk20 = ax * az
  kk21 = ay * az
  kk22 = -ay * ay - ax * ax
  out[0, 0] = 1.0 + c1 * kk00
  out[0, 1] = s * -az + c1 * kk01
  out[0, 2] = s * ay + c1 * kk02
  out[1, 0] = s * az + c1 * kk10
  out[1, 1] = 1.0 + c1 * kk11
  out[1, 2] = s * -ax + c1 * kk12
  out[2, 0] = s * -ay + c1 * kk20
  out[2, 1] = s * ax + c1 * kk21
  out[2, 2] = 1.0 + c1 * kk22
  for i in range(3):
    out[i, 3] = 0.0
    out[3, i] = 0.0
  out[3, 3] = 1.0


@njit(cache=True)
def _tool(t_l6_gb, tcp_offset, tcp_rot, out):
  """``t_l6_gb @ make_transform(tcp_offset, tcp_rot)``: the TCP in link6."""
  m = np.eye(4)
  for i in range(3):
    for j in range(3):
      m[i, j] = tcp_rot[i, j]
    m[i, 3] = tcp_offset[i]
  _mul44(t_l6_gb, m, out)


@njit(cache=True)
def _arm_chain(q, t_base, origins, axes, frames):
  """frames[0] = base, frames[1 + i] = link(i + 1) for the six arm joints (``link_transforms``' recursion)."""
  tmp = np.empty((4, 4))
  rot = np.empty((4, 4))
  frames[0, :, :] = t_base
  for i in range(6):
    _mul44(frames[i], origins[i], tmp)
    _joint_rot(axes[i], q[i], rot)
    _mul44(tmp, rot, frames[i + 1])


@njit(cache=True)
def tcp_pose(q, t_base, origins, axes, t_l6_gb, tcp_offset, tcp_rot):
  """(pos (3,), rot (3, 3)) of the TCP: ``PiperXKinematics.fk``."""
  frames = np.empty((7, 4, 4))
  _arm_chain(q, t_base, origins, axes, frames)
  tool = np.empty((4, 4))
  _tool(t_l6_gb, tcp_offset, tcp_rot, tool)
  t = np.empty((4, 4))
  _mul44(frames[6], tool, t)
  return t[:3, 3].copy(), t[:3, :3].copy()


@njit(cache=True)
def _tcp_and_jacobian(q, t_base, origins, axes, tool, t_l6_off, p_out, r_out, jac):
  """TCP pose (into p_out, r_out) and the 6x6 geometric Jacobian [v; w] (into jac), as ``fk`` + ``jacobian``."""
  frames = np.empty((7, 4, 4))
  tj = np.empty((4, 4))
  rot = np.empty((4, 4))
  frames[0, :, :] = t_base
  for i in range(6):
    _mul44(frames[i], origins[i], tj)
    for r in range(3):
      jac[3 + r, i] = tj[r, 0] * axes[i, 0] + tj[r, 1] * axes[i, 1] + tj[r, 2] * axes[i, 2]
      jac[r, i] = tj[r, 3]           # joint origin for now; replaced by the cross product below
    _joint_rot(axes[i], q[i], rot)
    _mul44(tj, rot, frames[i + 1])
  t = np.empty((4, 4))
  _mul44(frames[6], tool, t)
  for r in range(3):
    p_out[r] = t[r, 3]
    for c in range(3):
      r_out[r, c] = t[r, c]
  # jacobian's TCP point: (t6 @ t_l6_gb @ translate(tcp_offset))[:3, 3]
  _mul44(frames[6], t_l6_off, t)
  px, py, pz = t[0, 3], t[1, 3], t[2, 3]
  for i in range(6):
    dx, dy, dz = px - jac[0, i], py - jac[1, i], pz - jac[2, i]
    ax, ay, az = jac[3, i], jac[4, i], jac[5, i]
    jac[0, i] = ay * dz - az * dy
    jac[1, i] = az * dx - ax * dz
    jac[2, i] = ax * dy - ay * dx


@njit(cache=True)
def jacobian(q, t_base, origins, axes, t_l6_gb, tcp_offset):
  """6x6 geometric Jacobian of the TCP ([v; w], world frame): ``PiperXKinematics.jacobian``."""
  tool = np.eye(4)
  t_l6_off = np.empty((4, 4))
  m = np.eye(4)
  for i in range(3):
    m[i, 3] = tcp_offset[i]
  _mul44(t_l6_gb, m, t_l6_off)
  p = np.empty(3)
  r = np.empty((3, 3))
  jac = np.empty((6, 6))
  _tcp_and_jacobian(q, t_base, origins, axes, tool, t_l6_off, p, r, jac)
  return jac


@njit(cache=True)
def link_frames(q, t_base, origins, axes, t_fl, t_gb, t_cam, t_l6_gb, tcp_offset, tcp_rot,
                g_origins, g_axes, width, has_width):
  """(13, 4, 4) world transforms in ``FRAME_NAMES`` order (``PiperXKinematics.link_transforms``). Without
  ``has_width`` the two finger frames are left as zeros."""
  out = np.zeros((13, 4, 4))
  frames = np.empty((7, 4, 4))
  _arm_chain(q, t_base, origins, axes, frames)
  for i in range(7):
    out[i, :, :] = frames[i]
  _mul44(out[6], t_fl, out[7])
  _mul44(out[7], t_gb, out[8])
  _mul44(out[8], t_cam, out[9])
  m = np.eye(4)
  for i in range(3):
    for j in range(3):
      m[i, j] = tcp_rot[i, j]
    m[i, 3] = tcp_offset[i]
  _mul44(out[8], m, out[10])
  if has_width:
    w = min(max(width, 0.0), 0.100)
    h = 0.5 * w
    tmp = np.empty((4, 4))
    for f in range(2):
      val = h if f == 0 else -h
      _mul44(out[8], g_origins[f], tmp)
      m = np.eye(4)
      for i in range(3):
        m[i, 3] = g_axes[f, i] * val
      _mul44(tmp, m, out[11 + f])
  return out


# ---------------------------------------------------------------------------
# IK: the inner iteration of one restart of PiperXKinematics.solve_ik
# ---------------------------------------------------------------------------
@njit(cache=True)
def _rotation_error(r_cur, r_tgt, out):
  """``kinematics.rotation_error``: world rotation vector taking r_cur to r_tgt."""
  r_err = np.empty((3, 3))
  for i in range(3):
    for j in range(3):
      r_err[i, j] = r_tgt[i, 0] * r_cur[j, 0] + r_tgt[i, 1] * r_cur[j, 1] + r_tgt[i, 2] * r_cur[j, 2]
  cos_t = ((r_err[0, 0] + r_err[1, 1] + r_err[2, 2]) - 1.0) * 0.5
  cos_t = min(max(cos_t, -1.0), 1.0)
  ang = math.acos(cos_t)
  if ang < 1e-9:
    out[0] = 0.0
    out[1] = 0.0
    out[2] = 0.0
    return
  if abs(math.pi - ang) < 1e-6:
    best, bi = -1.0, 0
    for i in range(3):
      w = math.sqrt(max((r_err[i, i] + 1.0) * 0.5, 0.0))
      if w > best:
        best, bi = w, i
    ax0, ax1, ax2 = r_err[0, bi], r_err[1, bi], r_err[2, bi]
    if bi == 0:
      ax0 += 1.0
    elif bi == 1:
      ax1 += 1.0
    else:
      ax2 += 1.0
    n = math.sqrt(ax0 * ax0 + ax1 * ax1 + ax2 * ax2)
    out[0] = ax0 / n * ang
    out[1] = ax1 / n * ang
    out[2] = ax2 / n * ang
    return
  f = ang / (2.0 * math.sin(ang))
  out[0] = (r_err[2, 1] - r_err[1, 2]) * f
  out[1] = (r_err[0, 2] - r_err[2, 0]) * f
  out[2] = (r_err[1, 0] - r_err[0, 1]) * f


@njit(cache=True)
def _solve_lu(a, b, n, x):
  """x = a^-1 b for the leading n x n block (Gaussian elimination, partial pivoting); a and b are overwritten.
  An exactly zero pivot raises ``LinAlgError("Singular matrix")``, like ``np.linalg.solve``."""
  for k in range(n):
    p = k
    best = abs(a[k, k])
    for i in range(k + 1, n):
      v = abs(a[i, k])
      if v > best:
        best, p = v, i
    if p != k:
      for j in range(n):
        a[k, j], a[p, j] = a[p, j], a[k, j]
      b[k], b[p] = b[p], b[k]
    piv = a[k, k]
    if piv == 0.0:  # LAPACK getrf's test; np.linalg.solve raises the same error
      raise np.linalg.LinAlgError("Singular matrix")
    for i in range(k + 1, n):
      f = a[i, k] / piv
      if f != 0.0:
        for j in range(k + 1, n):
          a[i, j] -= f * a[k, j]
        b[i] -= f * b[k]
  for i in range(n - 1, -1, -1):
    s = b[i]
    for j in range(i + 1, n):
      s -= a[i, j] * x[j]
    x[i] = s / a[i, i]


@njit(cache=True)
def ik_iterate(q0, tgt_p, tgt_r, has_rot, pos_tol, rot_tol, max_iters, damping, rot_weight, q_min, q_max,
               t_base, origins, axes, t_l6_gb, tcp_offset, tcp_rot):
  """The ``for _ in range(max_iters)`` loop of ``PiperXKinematics.solve_ik`` for one start ``q0``; returns q."""
  q = q0.copy()
  tool = np.empty((4, 4))
  _tool(t_l6_gb, tcp_offset, tcp_rot, tool)
  t_l6_off = np.empty((4, 4))
  m = np.eye(4)
  for i in range(3):
    m[i, 3] = tcp_offset[i]
  _mul44(t_l6_gb, m, t_l6_off)
  p = np.empty(3)
  r = np.empty((3, 3))
  jac = np.empty((6, 6))
  e_r = np.zeros(3)
  err = np.empty(6)
  a = np.empty((6, 6))
  y = np.empty(6)
  nrow = 6 if has_rot else 3
  d2 = damping ** 2
  for _ in range(max_iters):
    _tcp_and_jacobian(q, t_base, origins, axes, tool, t_l6_off, p, r, jac)
    for i in range(3):
      err[i] = tgt_p[i] - p[i]
    if has_rot:
      _rotation_error(r, tgt_r, e_r)
      for i in range(3):
        err[3 + i] = rot_weight * e_r[i]
        for j in range(6):
          jac[3 + i, j] *= rot_weight
    ep = math.sqrt(err[0] * err[0] + err[1] * err[1] + err[2] * err[2])
    er = math.sqrt(e_r[0] * e_r[0] + e_r[1] * e_r[1] + e_r[2] * e_r[2])
    if ep < pos_tol and er < rot_tol:
      break
    # dq = J^T (J J^T + d^2 I)^-1 err
    for i in range(nrow):
      for j in range(nrow):
        s = 0.0
        for k in range(6):
          s += jac[i, k] * jac[j, k]
        a[i, j] = s + (d2 if i == j else 0.0)
    _solve_lu(a, err, nrow, y)
    nn = 0.0
    dq = np.empty(6)
    for k in range(6):
      s = 0.0
      for i in range(nrow):
        s += jac[i, k] * y[i]
      dq[k] = s
      nn += s * s
    nn = math.sqrt(nn)
    if nn > 0.3:
      sc = 0.3 / nn
      for k in range(6):
        dq[k] *= sc
    for k in range(6):
      v = q[k] + dq[k]
      q[k] = min(max(v, q_min[k]), q_max[k])
  return q


# ---------------------------------------------------------------------------
# planner: collision spheres and self-collision pairs
# ---------------------------------------------------------------------------
@njit(cache=True)
def sphere_centers(frames, slot, local):
  """World centres (N, 3) of spheres given per-sphere frame slots into ``frames`` and local centres (N, 3)."""
  n = local.shape[0]
  out = np.empty((n, 3))
  for s in range(n):
    f = frames[slot[s]]
    cx, cy, cz = local[s, 0], local[s, 1], local[s, 2]
    for i in range(3):
      out[s, i] = f[i, 0] * cx + f[i, 1] * cy + f[i, 2] * cz + f[i, 3]
  return out


@njit(cache=True)
def _frame_bounds(w, radii, slot, nslot):
  """Per frame slot: centroid of its collision-sphere centres and the radius of a sphere around it holding them."""
  cnt = np.zeros(nslot)
  cen = np.zeros((nslot, 3))
  for s in range(w.shape[0]):
    f = slot[s]
    cnt[f] += 1.0
    for i in range(3):
      cen[f, i] += w[s, i]
  for f in range(nslot):
    if cnt[f] > 0.0:
      for i in range(3):
        cen[f, i] /= cnt[f]
  rad = np.zeros(nslot)
  for s in range(w.shape[0]):
    f = slot[s]
    dx = w[s, 0] - cen[f, 0]
    dy = w[s, 1] - cen[f, 1]
    dz = w[s, 2] - cen[f, 2]
    v = math.sqrt(dx * dx + dy * dy + dz * dz) + radii[s]
    if v > rad[f]:
      rad[f] = v
  return cen, rad


@njit(cache=True)
def _block_near(w, radii, slot, cen, rad, fa, fb, near):
  """False when the two frames' bounding spheres are apart (no pair of the block can touch); otherwise marks in
  ``near`` the spheres of the two frames that reach the other frame's bounding sphere (1e-9 m slack)."""
  dx = cen[fa, 0] - cen[fb, 0]
  dy = cen[fa, 1] - cen[fb, 1]
  dz = cen[fa, 2] - cen[fb, 2]
  if math.sqrt(dx * dx + dy * dy + dz * dz) >= rad[fa] + rad[fb] + 1e-9:
    return False
  for s in range(w.shape[0]):
    f = slot[s]
    if f == fa:
      o = fb
    elif f == fb:
      o = fa
    else:
      near[s] = False
      continue
    dx = w[s, 0] - cen[o, 0]
    dy = w[s, 1] - cen[o, 1]
    dz = w[s, 2] - cen[o, 2]
    near[s] = math.sqrt(dx * dx + dy * dy + dz * dz) < rad[o] + radii[s] + 1e-9
  return True


@njit(cache=True)
def self_collision_any_blocked(w, radii, slot, nslot, pi, pj, r_sum, blk_a, blk_b, blk_start, blk_end):
  """True when any pair k has |w[pi[k]] - w[pj[k]]| < r_sum[k] (``_is_arm_config_valid_fast``'s test).

  Broad phase (conservative, so the answer is the full scan's): the pairs are grouped in blocks by the frames of
  their two spheres (``blk_*``; ``pi`` / ``pj`` / ``r_sum`` in block order); a block is skipped when the bounding
  spheres of its two frames are apart, and inside a block a pair is tested only when each sphere reaches the other
  frame's bounding sphere. The pair test itself is the original one."""
  near = np.zeros(w.shape[0], dtype=np.bool_)
  cen, rad = _frame_bounds(w, radii, slot, nslot)
  for b in range(blk_a.shape[0]):
    if not _block_near(w, radii, slot, cen, rad, blk_a[b], blk_b[b], near):
      continue
    for k in range(blk_start[b], blk_end[b]):
      a, c = pi[k], pj[k]
      if not (near[a] and near[c]):
        continue
      dx = w[a, 0] - w[c, 0]
      dy = w[a, 1] - w[c, 1]
      dz = w[a, 2] - w[c, 2]
      if math.sqrt(dx * dx + dy * dy + dz * dz) < r_sum[k]:
        return True
  return False


@njit(cache=True)
def self_collision_hits_blocked(w, radii, slot, nslot, pi, pj, r_sum, k_orig, blk_a, blk_b, blk_start, blk_end):
  """(original pair indices in increasing order, signed distances) of the pairs with
  |w[pi[k]] - w[pj[k]]| - r_sum[k] < 0 (``RobotArmPlanner._self_collisions``' test), with the broad phase of
  ``self_collision_any_blocked``; ``k_orig`` maps block order back to the original pair order."""
  near = np.zeros(w.shape[0], dtype=np.bool_)
  cen, rad = _frame_bounds(w, radii, slot, nslot)
  ks = np.empty(pi.shape[0], dtype=np.int64)
  ds = np.empty(pi.shape[0])
  n = 0
  for b in range(blk_a.shape[0]):
    if not _block_near(w, radii, slot, cen, rad, blk_a[b], blk_b[b], near):
      continue
    for k in range(blk_start[b], blk_end[b]):
      a, c = pi[k], pj[k]
      if not (near[a] and near[c]):
        continue
      dx = w[a, 0] - w[c, 0]
      dy = w[a, 1] - w[c, 1]
      dz = w[a, 2] - w[c, 2]
      d = math.sqrt(dx * dx + dy * dy + dz * dz) - r_sum[k]
      if d < 0.0:
        ks[n] = k_orig[k]
        ds[n] = d
        n += 1
  idx = np.argsort(ks[:n])
  return ks[:n][idx].copy(), ds[:n][idx].copy()


# ---------------------------------------------------------------------------
# planner: spheres against the scene primitives (motion_planner._any_spheres_collide_with_scene)
# ---------------------------------------------------------------------------
@njit(cache=True)
def spheres_hit_scene(pts, r_pts, sp_c, sp_r, bx_c, bx_he, bx_rot, cp_a, cp_ab, cp_inv, cp_r, cy_c, cy_r, cy_hh):
  """True when any sphere (pts[s], r_pts[s]) hits a primitive of the (already inflated) packed scene, with the
  per-pair tests of ``_any_spheres_collide_with_scene`` term for term. That function's AABB culling only skips
  pairs whose test is false, so it is left out here. A sphere with a non-finite centre or radius counts as a hit
  (the numpy function answers the same)."""
  n = pts.shape[0]
  for s in range(n):
    px, py, pz = pts[s, 0], pts[s, 1], pts[s, 2]
    rp = r_pts[s]
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz) and math.isfinite(rp)):
      return True
    for m in range(sp_c.shape[0]):
      d0 = px - sp_c[m, 0]
      d1 = py - sp_c[m, 1]
      d2 = pz - sp_c[m, 2]
      buf = d0 * d0 + d1 * d1
      buf = buf + d2 * d2
      th = rp + sp_r[m] - 1e-6
      if th > 0.0 and buf < th * th:
        return True
    for m in range(cp_a.shape[0]):
      r0 = px - cp_a[m, 0]
      r1 = py - cp_a[m, 1]
      r2 = pz - cp_a[m, 2]
      proj = r0 * cp_ab[m, 0] + r1 * cp_ab[m, 1]
      proj = proj + r2 * cp_ab[m, 2]
      t = min(max(proj * cp_inv[m], 0.0), 1.0)
      c0 = r0 - t * cp_ab[m, 0]
      c1 = r1 - t * cp_ab[m, 1]
      c2 = r2 - t * cp_ab[m, 2]
      d2s = c0 * c0 + c1 * c1
      d2s = d2s + c2 * c2
      th = rp + cp_r[m] - 1e-6
      if th > 0.0 and d2s < th * th:
        return True
    for m in range(bx_c.shape[0]):
      d0 = px - bx_c[m, 0]
      d1 = py - bx_c[m, 1]
      d2 = pz - bx_c[m, 2]
      out2 = 0.0
      inside = np.inf
      for j in range(3):
        loc = d0 * bx_rot[m, 0, j] + d1 * bx_rot[m, 1, j]
        loc = abs(loc + d2 * bx_rot[m, 2, j])
        o = max(0.0, loc - bx_he[m, j])
        out2 = out2 + o * o
        inside = min(inside, bx_he[m, j] - loc)
      out_n = math.sqrt(out2)
      surf = out_n if out_n > 0.0 else -inside
      if surf - rp < -1e-6:
        return True
    for m in range(cy_c.shape[0]):
      d0 = px - cy_c[m, 0]
      d1 = py - cy_c[m, 1]
      d2 = pz - cy_c[m, 2]
      dr = math.hypot(d0, d1) - cy_r[m]
      dz = abs(d2) - cy_hh[m]
      if dr <= 0.0 and dz <= 0.0:
        surf = max(dr, dz)
      else:
        surf = math.hypot(max(0.0, dr), max(0.0, dz))
      if surf - rp < -1e-6:
        return True
  return False


@njit(cache=True)
def arm_config_valid(q, q_min, q_max, t_base, origins, axes, t_fl, t_gb, t_cam, t_l6_gb, tcp_offset, tcp_rot,
                     g_origins, g_axes, width, slot, local, radii, nslot, pi, pj, r_sum, blk_a, blk_b, blk_start,
                     blk_end, sp_c, sp_r, bx_c, bx_he, bx_rot, cp_a, cp_ab, cp_inv, cp_r, cy_c, cy_r, cy_hh):
  """``RobotArmPlanner._is_arm_config_valid_fast`` in one call: joint limits (1e-6 slack), collision-sphere
  centres at ``q``, self-collision pairs, then the (inflated) scene. A NaN joint value is invalid (it fails the
  limit test)."""
  for k in range(6):
    if not (q_min[k] - 1e-6 <= q[k] <= q_max[k] + 1e-6):
      return False
  frames = link_frames(q, t_base, origins, axes, t_fl, t_gb, t_cam, t_l6_gb, tcp_offset, tcp_rot, g_origins, g_axes,
                       width, True)
  w = sphere_centers(frames, slot, local)
  if pi.shape[0] > 0 and self_collision_any_blocked(w, radii, slot, nslot, pi, pj, r_sum, blk_a, blk_b, blk_start,
                                                     blk_end):
    return False
  if radii.shape[0] == 0:
    return True
  return not spheres_hit_scene(w, radii, sp_c, sp_r, bx_c, bx_he, bx_rot, cp_a, cp_ab, cp_inv, cp_r, cy_c, cy_r, cy_hh)


# ---------------------------------------------------------------------------
# ENABLED: decided on first read, after compiling (or loading) every public kernel
# ---------------------------------------------------------------------------
def _warm_up() -> None:
  """Call each public kernel once on small arguments with the types the callers pass (float64 C arrays, int64
  index arrays, Python float / int / bool scalars), so a kernel that does not compile fails here."""
  q = np.zeros(6)
  t = np.eye(4)
  origins = np.ascontiguousarray(np.broadcast_to(np.eye(4), (6, 4, 4)))
  axes = np.ascontiguousarray(np.broadcast_to(np.array([0.0, 0.0, 1.0]), (6, 3)))
  off = np.zeros(3)
  rot = np.eye(3)
  g_origins = np.ascontiguousarray(np.broadcast_to(np.eye(4), (2, 4, 4)))
  g_axes = np.ascontiguousarray(np.broadcast_to(np.array([0.0, 1.0, 0.0]), (2, 3)))
  q_min, q_max = np.full(6, -1.0), np.full(6, 1.0)
  tcp_pose(q, t, origins, axes, t, off, rot)
  jacobian(q, t, origins, axes, t, off)
  frames = link_frames(q, t, origins, axes, t, t, t, t, off, rot, g_origins, g_axes, 0.04, True)
  ik_iterate(q, np.array([0.1, 0.0, 0.1]), rot, True, 1e-3, 1.5e-2, 2, 1e-2, 0.3, q_min, q_max, t, origins, axes, t,
             off, rot)
  nslot = len(FRAME_NAMES)
  slot = np.array([1, 2], dtype=np.int64)
  local = np.zeros((2, 3))
  radii = np.full(2, 0.01)
  w = sphere_centers(frames, slot, local)
  pi, pj = np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
  r_sum = np.array([0.02])
  blk_a, blk_b = np.array([1], dtype=np.int64), np.array([2], dtype=np.int64)
  blk_start, blk_end = np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
  self_collision_any_blocked(w, radii, slot, nslot, pi, pj, r_sum, blk_a, blk_b, blk_start, blk_end)
  self_collision_hits_blocked(w, radii, slot, nslot, pi, pj, r_sum, np.array([0], dtype=np.int64), blk_a, blk_b,
                              blk_start, blk_end)
  v3, v1 = np.zeros((1, 3)), np.ones(1)
  scene = (v3, v1, v3, v3 + 0.1, np.ascontiguousarray(np.eye(3)[None]), v3, v3 + 0.1, v1, v1, v3, v1, v1)
  spheres_hit_scene(w, radii, *scene)
  arm_config_valid(q, q_min, q_max, t, origins, axes, t, t, t, t, off, rot, g_origins, g_axes, 0.04, slot, local,
                   radii, nslot, pi, pj, r_sum, blk_a, blk_b, blk_start, blk_end, *scene)


if _numba_njit is None:
  ENABLED = False


def __getattr__(name):
  """Module attribute hook (PEP 562): only reached for ``ENABLED`` before its first read."""
  if name != "ENABLED":
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  if _numba_njit is not None:
    try:
      _warm_up()
    except Exception as e:  # noqa: BLE001  compilation (or cache loading) failed: use the numpy code
      _fall_back(f"{type(e).__name__} compiling the kernels: {str(e).splitlines()[0] if str(e) else ''}")
    else:
      globals()["ENABLED"] = True
  return globals().setdefault("ENABLED", False)
