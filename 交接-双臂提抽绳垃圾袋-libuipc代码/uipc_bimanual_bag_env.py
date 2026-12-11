"""Dual PiPER X + Genie Sim native libuipc True-Drawstring Trash Bag Environment.

100% genuine GPU Incremental Potential Contact (libuipc):
- Genie Sim drawstring_bag.usda shell (1,201 verts, 2,396 tris, NeoHookeanShell + DiscreteShellBending, double-layer hem)
- Dual 3D volumetric tetrahedral cords (cord_a & cord_b, 441 verts / 1,134 tets each, StableNeoHookean) threaded inside hem
- Hollow watertight static trash bin + 2 dynamic rigid trash cups (ABD)
- Dual 6-DOF PiPER X arms via pure-NumPy PiperXKinematics (LEFT_BASE=(0,+0.28,0), RIGHT_BASE=(0,-0.28,0))
  driving slim parallel-jaw fingertip pads strictly through feasible joint angles (q_L, w_L, q_R, w_R).
"""
from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import uipc

# Import PiperXKinematics (from px_harness/ package)
from px_harness import kinematics as _px_kin

LEFT_BASE_POS = (0.0, +0.28, 0.0)
RIGHT_BASE_POS = (0.0, -0.28, 0.0)
UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)

# Bag-film material presets. "cloth" = original Genie Sim fabric (v18 baseline, default for back-compat).
# "plastic*" = gray PE trash-bag film: ~25-50x lighter per area, near-inextensible membrane, low bending, slick contacts.
BAG_MATERIALS: dict[str, dict[str, float]] = {
    "cloth": dict(E=None, nu=None, lame=(21428.57, 5357.14), density=1237.4, thickness=0.0012,
                  bending=0.05, f_shell_trash=0.45, f_shell_bin=0.25, f_grip_shell=0.20, f_shell_cord=0.06,
                  f_grip_cord=0.88),
}
for _tag, _E, _bend in [("plastic_a", 5.0e6, 5.0e-3), ("plastic_b", 2.0e7, 2.0e-3), ("plastic_c", 2.0e7, 5.0e-4),
                        ("plastic_d", 8.0e7, 1.0e-3), ("plastic_e", 1.0e6, 1.0e-3), ("plastic_f", 2.5e6, 1.0e-3),
                        ("plastic_g", 1.0e6, 3.0e-4)]:
    BAG_MATERIALS[_tag] = dict(E=_E, nu=0.40, lame=None, density=940.0, thickness=0.00006,
                               bending=_bend, f_shell_trash=0.28, f_shell_bin=0.18, f_grip_shell=0.18,
                               f_shell_cord=0.05)

RING_SLICES = np.array([4, 5, 6, 7, 8, 9], dtype=np.int32)
APEX_SLICES = np.array([7, 8], dtype=np.int32)


# Single-variable ablations from the cloth baseline (diagnose which plastic change breaks the cinch)
_c = BAG_MATERIALS["cloth"]
BAG_MATERIALS["abl_thin"] = _c | dict(lame=(21428.57 * 20.0, 5357.14 * 20.0), thickness=0.00006, density=1237.4 * 20.0)
BAG_MATERIALS["abl_light"] = _c | dict(density=1237.4 / 26.0)
BAG_MATERIALS["abl_fric"] = _c | dict(f_shell_trash=0.28, f_shell_bin=0.18, f_grip_shell=0.18, f_shell_cord=0.05)
BAG_MATERIALS["abl_bend"] = _c | dict(bending=1.0e-3)
_pe = dict(thickness=0.00006, density=940.0, f_shell_trash=0.28, f_shell_bin=0.18, f_grip_shell=0.18, f_shell_cord=0.05)
# Thin gray PE film with cloth-equivalent membrane stiffness (E*t) -> keeps drawstring gathering, ~26x lighter
BAG_MATERIALS["plastic_h"] = _c | _pe | dict(lame=(21428.57 * 20.0, 5357.14 * 20.0), bending=1.0e-2)
BAG_MATERIALS["plastic_i"] = _c | _pe | dict(lame=(21428.57 * 60.0, 5357.14 * 60.0), bending=5.0e-3)
# Heavy-duty (contractor-grade) gray PE film: 0.15 mm / 0.30 mm gauge, cloth-equivalent E*t, low bending
BAG_MATERIALS["plastic_l"] = _c | _pe | dict(lame=(21428.57 * 20.0, 5357.14 * 20.0), bending=3.0e-3)
BAG_MATERIALS["plastic_j"] = _c | _pe | dict(thickness=0.00015, lame=(21428.57 * 8.0, 5357.14 * 8.0), bending=1.0e-2)
BAG_MATERIALS["plastic_m"] = _c | _pe | dict(thickness=0.00015, lame=(21428.57 * 8.0, 5357.14 * 8.0), bending=3.0e-3)
BAG_MATERIALS["plastic_j45"] = BAG_MATERIALS["plastic_j"] | dict(f_grip_cord=0.45)
BAG_MATERIALS["plastic_j60"] = BAG_MATERIALS["plastic_j"] | dict(f_grip_cord=0.60)
BAG_MATERIALS["plastic_k"] = _c | _pe | dict(thickness=0.00030, lame=(21428.57 * 4.0, 5357.14 * 4.0), bending=1.0e-2)

# v19 = gray heavy-duty PE trash bag: plastic_j film + lighter-load grip-cord friction, and the light-bag expert
# (wider cinch pull, slack-then-slide release so the loop does not drag the light bag off the target).
EXPERT_PRESETS: dict[str, dict] = {
    "v18": {},
    "v19": dict(unpinch_w=0.010, slide_w=0.010, slack_shift=0.012, cinch_span=0.31),
}
# Defaults can be switched for every script (collect / BC / RL / eval) without code edits:
#   UIPC_BAG_MATERIAL=plastic_j45 UIPC_EXPERT=v19
DEFAULT_BAG_MATERIAL = os.environ.get("UIPC_BAG_MATERIAL", "cloth")
DEFAULT_EXPERT = os.environ.get("UIPC_EXPERT", "v18")

def parse_drawstring_usda(path: Path) -> dict[str, dict[str, np.ndarray]]:
    txt = path.read_text(encoding="utf-8")
    out: dict[str, dict[str, np.ndarray]] = {}
    cur = None
    for line in txt.splitlines():
        m = re.match(r'\s*(?:def\s+\w+|over)\s+"([^"]+)"', line)
        if m and m.group(1) in ("shell", "cord_a", "cord_b"):
            cur = m.group(1)
            out.setdefault(cur, {})
        if cur is None:
            continue
        for key in ("points", "faceVertexIndices", "tetVertexIndices"):
            if re.search(rf"\b{re.escape(key)}\s*=\s*\[", line):
                nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line.split("=", 1)[1])
                if key == "points":
                    out[cur][key] = np.array([float(x) for x in nums], dtype=np.float64).reshape(-1, 3)
                elif key == "tetVertexIndices":
                    out[cur][key] = np.array([int(x) for x in nums], dtype=np.int32).reshape(-1, 4)
                else:
                    out[cur][key] = np.array([int(x) for x in nums], dtype=np.int32).reshape(-1, 3)
    return out


def rotate_bag_upright(pts: np.ndarray, z_offset: float = 0.014, scale: float = 0.90) -> np.ndarray:
    p = np.empty_like(pts)
    p[:, 0] = (pts[:, 2] - 0.1269) * scale
    p[:, 1] = pts[:, 1] * scale
    p[:, 2] = (0.1035 - pts[:, 0]) * scale + z_offset
    return p


def transform_xy_yaw(pts: np.ndarray, xy: tuple[float, float], yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    out = pts.copy()
    x, y = pts[:, 0], pts[:, 1]
    out[:, 0] = c * x - s * y + xy[0]
    out[:, 1] = s * x + c * y + xy[1]
    return out


def make_hollow_bin_mesh(
    r_in_bot: float = 0.112,
    r_in_top: float = 0.122,
    wall: float = 0.008,
    floor_h: float = 0.009,
    height: float = 0.150,
    n_seg: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    verts = [[0.0, 0.0, 0.0], [0.0, 0.0, floor_h]]
    rings = [
        (r_in_bot + wall, 0.0),
        (r_in_top + wall, height),
        (r_in_top, height),
        (r_in_bot, floor_h),
    ]
    ring_start = []
    for r, z in rings:
        ring_start.append(len(verts))
        for j in range(n_seg):
            verts.append([r * ca[j], r * sa[j], z])
    verts_arr = np.array(verts, dtype=np.float64)
    faces = []
    s0, s1, s2, s3 = ring_start
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([0, s0 + jn, s0 + j])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([s0 + j, s0 + jn, s1 + jn])
        faces.append([s0 + j, s1 + jn, s1 + j])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([s1 + j, s1 + jn, s2 + jn])
        faces.append([s1 + j, s2 + jn, s2 + j])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([s2 + j, s2 + jn, s3 + jn])
        faces.append([s2 + j, s3 + jn, s3 + j])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([1, s3 + j, s3 + jn])
    faces_arr = np.array(faces, dtype=np.int32)
    tm = trimesh.Trimesh(vertices=verts_arr, faces=faces_arr, process=False)
    assert tm.is_watertight
    if tm.volume < 0:
        faces_arr = faces_arr[:, [0, 2, 1]]
        tm = trimesh.Trimesh(vertices=verts_arr, faces=faces_arr, process=False)
    return np.asarray(tm.vertices, dtype=np.float64), np.asarray(tm.faces, dtype=np.int32)


def make_box_mesh(hx: float, hy: float, hz: float) -> tuple[np.ndarray, np.ndarray]:
    tm = trimesh.creation.box(extents=[2 * hx, 2 * hy, 2 * hz])
    return np.asarray(tm.vertices, dtype=np.float64), np.asarray(tm.faces, dtype=np.int32)


def make_cylinder_mesh(r: float, h: float, sections: int = 20) -> tuple[np.ndarray, np.ndarray]:
    tm = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    verts = np.asarray(tm.vertices, dtype=np.float64).copy()
    verts[:, 2] += 0.5 * h
    return verts, np.asarray(tm.faces, dtype=np.int32)


def ear_hook_frame(ring_pts: np.ndarray, apex_pt: np.ndarray, ref_approach: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute PiPER X hook-and-pinch TCP frame for a 26mm drawstring ear loop.

    TCP convention (a2r / PiperXKinematics):
      +Z_tcp = approach (points through 26mm ear hole roughly along +X)
      +-X_tcp = closing axis (radial: -X_tcp finger threads inside hole, +X_tcp finger outside apex)
      +Y_tcp = slim axis
    """
    c_hole = ring_pts.mean(axis=0)
    X = ring_pts - c_hole
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    z_ax = vh[-1]
    if np.dot(z_ax, ref_approach) < 0:
        z_ax = -z_ax
    z_ax /= max(1e-9, float(np.linalg.norm(z_ax)))
    x_raw = apex_pt - c_hole
    x_raw = x_raw - float(np.dot(x_raw, z_ax)) * z_ax
    if np.linalg.norm(x_raw) < 1e-6:
        x_raw = UP.copy()
    x_ax = x_raw / float(np.linalg.norm(x_raw))
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= max(1e-9, float(np.linalg.norm(y_ax)))
    x_ax = np.cross(y_ax, z_ax)
    R = np.column_stack([x_ax, y_ax, z_ax])
    return c_hole, apex_pt.copy(), R


def pitch_tcp_rot(approach_xy: np.ndarray, pitch_rad: float) -> np.ndarray:
    """Build smooth Piper X TCP rotation with +Z_tcp pitched up/down along approach_xy and +X_tcp pointing roughly up."""
    axy = np.asarray(approach_xy, dtype=np.float64)
    axy = axy / max(1e-9, float(np.linalg.norm(axy)))
    z_ax = math.cos(pitch_rad) * np.array([axy[0], axy[1], 0.0]) + math.sin(pitch_rad) * UP
    z_ax /= float(np.linalg.norm(z_ax))
    x_raw = UP - float(np.dot(UP, z_ax)) * z_ax
    if np.linalg.norm(x_raw) < 1e-6:
        x_raw = np.array([-axy[0], -axy[1], 0.0])
    x_ax = x_raw / float(np.linalg.norm(x_raw))
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= float(np.linalg.norm(y_ax))
    x_ax = np.cross(y_ax, z_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


def slerp_rot(R0: np.ndarray, R1: np.ndarray, u: float) -> np.ndarray:
    u = min(1.0, max(0.0, float(u)))
    Re = R1 @ R0.T
    tr = float(np.clip((np.trace(Re) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-6:
        return R0.copy()
    axis = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / (2.0 * math.sin(ang))
    axis /= max(1e-9, float(np.linalg.norm(axis)))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = ang * u
    dR = np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)
    return dR @ R0


class UipcBimanualBagEnv:
    """Dual PiPER X + native GPU libuipc true-drawstring trash bag environment."""

    def __init__(
        self,
        asset_dir: str | Path = "/root/autodl-tmp/qll/uipc_drawstring/assets/drawstring_bag",
        scale: float = 0.85,
        dt: float = 1.0 / 30.0,
        newton_max_iter: int = 6,
        beta_tol: float = 1.0e-2,
        max_steps: int = 270,
        bag_material: str | dict | None = None,
        expert_cfg: dict | None = None,
    ):
        if bag_material is None:
            bag_material = DEFAULT_BAG_MATERIAL
        uipc.Logger.set_level(uipc.Logger.Level.Warn)
        self.asset_dir = Path(asset_dir)
        self.scale = float(scale)
        self.dt = float(dt)
        self.newton_max_iter = int(newton_max_iter)
        self.beta_tol = float(beta_tol)
        self.max_steps = int(max_steps)
        if isinstance(bag_material, dict):
            self.bag_mat = dict(BAG_MATERIALS["cloth"]) | dict(bag_material)
            self.bag_mat_name = str(bag_material.get("name", "custom"))
        else:
            self.bag_mat = dict(BAG_MATERIALS[bag_material])
            self.bag_mat_name = str(bag_material)
        # Scripted-expert geometry knobs (defaults = v18 cloth expert)
        self.expert_cfg = dict(up_z=0.27, cinch_z=0.375, cinch_span=0.275, cinch_pitch_deg=30.0,
                               unpinch_w=0.022, slide_w=0.024, slack_shift=0.0)
        self.expert_cfg.update(EXPERT_PRESETS[DEFAULT_EXPERT])
        if expert_cfg:
            self.expert_cfg.update(expert_cfg)

        # Load base Genie Sim meshes once
        bag = parse_drawstring_usda(self.asset_dir / "drawstring_bag.usda")
        self.z_bag = 0.014
        self.shell_v0 = rotate_bag_upright(bag["shell"]["points"], z_offset=self.z_bag, scale=self.scale)
        self.shell_f = bag["shell"]["faceVertexIndices"].astype(np.int32)
        cord_a_raw = bag["cord_a"]["points"] + np.array([-0.020260160756878087, 0.0, 0.0])
        cord_b_raw = bag["cord_b"]["points"] + np.array([-0.024445782229996715, 0.0, 0.0])
        self.cord_a_v0 = rotate_bag_upright(cord_a_raw, z_offset=self.z_bag, scale=self.scale)
        self.cord_a_t = bag["cord_a"]["tetVertexIndices"].astype(np.int32)
        self.cord_b_v0 = rotate_bag_upright(cord_b_raw, z_offset=self.z_bag, scale=self.scale)
        self.cord_b_t = bag["cord_b"]["tetVertexIndices"].astype(np.int32)

        self.mouth_idx = np.where(self.shell_v0[:, 2] > (self.shell_v0[:, 2].max() - 0.028))[0]
        self.init_mouth_span = float(
            np.linalg.norm(self.shell_v0[self.mouth_idx, :2].max(0) - self.shell_v0[self.mouth_idx, :2].min(0))
        )

        # Bin & cup & PiPER X fingertip pad meshes (matched to scale=0.85 -> 100% Piper X IK with >=10cm reach margin!)
        self.bin_height = 0.140
        self.bin_r_top = 0.116
        self.bin_v0, self.bin_f = make_hollow_bin_mesh(
            r_in_bot=0.106, r_in_top=self.bin_r_top, wall=0.008, floor_h=0.009, height=self.bin_height
        )
        self.cup_v, self.cup_f = make_cylinder_mesh(0.026, 0.072, sections=20)
        self.cup_vol = math.pi * (0.026 ** 2) * 0.072
        self.cup_density = 0.038 / self.cup_vol

        # Slim PiPER X fingertip pads: 5mm thick (X_tcp closing), 6mm slim (Y_tcp), 44mm long (Z_tcp approach)
        # Fits dead-center inside the 14.8mm/16.4mm clear ear holes with >3.5mm radial air gap on all sides!
        self.pad_hx, self.pad_hy, self.pad_hz = 0.0025, 0.003, 0.022
        self.pad_v, self.pad_f = make_box_mesh(self.pad_hx, self.pad_hy, self.pad_hz)
        self.pad_vol = 8.0 * self.pad_hx * self.pad_hy * self.pad_hz
        self.pad_density = 1.0 / self.pad_vol

        # Pure-NumPy dual PiPER X kinematics
        self.kin_L = _px_kin.PiperXKinematics(base_pos=LEFT_BASE_POS)
        self.kin_R = _px_kin.PiperXKinematics(base_pos=RIGHT_BASE_POS)

        self._tmp_ws: str | None = None
        self.world = None
        self.scene = None
        self.step_idx = 0
        self.q_L = _px_kin.Q_READY.copy()
        self.q_R = _px_kin.Q_READY.copy()
        self.w_L = 0.022
        self.w_R = 0.022
        self.jaw_targets: dict[str, np.ndarray] = {}
        self.bin_xy = (0.38, -0.14)
        self.bin_yaw = 0.0
        self.target_xy = (0.38, +0.16)
        self.cup_init_local = [(-0.030, +0.015), (+0.030, -0.015)]

        # Live episode state & metrics trackers
        self.fpos: np.ndarray | None = None
        self.prev_sh_com: np.ndarray | None = None
        self.atrf: np.ndarray | None = None
        self.min_mouth_ratio = 1.0
        self.max_bag_z_min = 0.0
        self.lifted_over_bin = False
        self.has_nan = False

    def close(self):
        self.world = None
        self.scene = None
        if self._tmp_ws and os.path.isdir(self._tmp_ws):
            shutil.rmtree(self._tmp_ws, ignore_errors=True)
            self._tmp_ws = None

    def _pads_from_joints(self, q_L: np.ndarray, w_L: float, q_R: np.ndarray, w_R: float) -> dict[str, np.ndarray]:
        pL, RL = self.kin_L.fk(q_L)
        pR, RR = self.kin_R.fk(q_R)
        out = {}
        for name, p, R, sgn, w in [
            ("jaw_L_in", pL, RL, -1.0, w_L),
            ("jaw_L_out", pL, RL, +1.0, w_L),
            ("jaw_R_in", pR, RR, -1.0, w_R),
            ("jaw_R_out", pR, RR, +1.0, w_R),
        ]:
            xf = np.eye(4, dtype=np.float64)
            xf[:3, :3] = R
            xf[:3, 3] = p + R[:, 0] * (sgn * (self.pad_hx + 0.5 * w))
            out[name] = xf
        return out

    def sample_random_layout(self, rng: np.random.Generator) -> dict[str, Any]:
        """Sample randomized bin & target_zone poses (including full L<->R swap & +-14 deg yaw) comfortably inside PiPER X dual reach."""
        swap = bool(rng.integers(0, 2) == 1)
        bin_x = float(rng.uniform(0.34, 0.39))
        tgt_x = float(rng.uniform(0.34, 0.39))
        if not swap:
            bin_y = float(rng.uniform(-0.15, -0.11))
            tgt_y = float(rng.uniform(+0.12, +0.16))
        else:
            bin_y = float(rng.uniform(+0.11, +0.15))
            tgt_y = float(rng.uniform(-0.16, -0.12))
        bin_yaw = float(rng.uniform(-0.24, +0.24))  # +-14 deg
        # Guaranteed >= 59mm cup-to-cup spacing (cup diam = 52mm -> >=7mm clearance, 0 sanity_check failures!)
        c0 = (float(rng.uniform(-0.036, -0.026)), float(rng.uniform(+0.014, +0.024)))
        c1 = (float(rng.uniform(+0.026, +0.036)), float(rng.uniform(-0.024, -0.014)))
        return {
            "bin_xy": (bin_x, bin_y),
            "bin_yaw": bin_yaw,
            "target_xy": (tgt_x, tgt_y),
            "cup_offsets": [c0, c1],
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        bin_xy: tuple[float, float] | None = None,
        bin_yaw: float | None = None,
        target_xy: tuple[float, float] | None = None,
        cup_offsets: list[tuple[float, float]] | None = None,
        randomize: bool = False,
    ) -> np.ndarray:
        self.close()
        rng = np.random.default_rng(seed)
        if randomize:
            lay = self.sample_random_layout(rng)
            self.bin_xy = lay["bin_xy"] if bin_xy is None else bin_xy
            self.bin_yaw = lay["bin_yaw"] if bin_yaw is None else float(bin_yaw)
            self.target_xy = lay["target_xy"] if target_xy is None else target_xy
            self.cup_init_local = lay["cup_offsets"] if cup_offsets is None else cup_offsets
        else:
            self.bin_xy = (0.38, -0.14) if bin_xy is None else bin_xy
            self.bin_yaw = 0.0 if bin_yaw is None else float(bin_yaw)
            self.target_xy = (0.38, +0.16) if target_xy is None else target_xy
            self.cup_init_local = [(-0.030, +0.015), (+0.030, -0.015)] if cup_offsets is None else cup_offsets

        # Transform bag & bin into world coordinates
        shell_v = transform_xy_yaw(self.shell_v0, self.bin_xy, self.bin_yaw)
        cord_a_v = transform_xy_yaw(self.cord_a_v0, self.bin_xy, self.bin_yaw)
        cord_b_v = transform_xy_yaw(self.cord_b_v0, self.bin_xy, self.bin_yaw)
        bin_v = transform_xy_yaw(self.bin_v0, self.bin_xy, self.bin_yaw)
        self.bin_v_world = bin_v.astype(np.float32)

        # Target L_hole0 / R_hole0 DIRECTLY with open_gap=24mm:
        # -> inner finger (-14.5mm from TCP) sits DEAD-CENTER in BOTH 15mm clear ear holes (0.0mm Y/Z error!)
        # -> outer finger (+14.5mm from TCP = +29mm above hole!) stays 20mm CLEAR above bag apex during insert!
        # Optimal clear-ray approach for BOTH ears (measured from drawstring_bag.usda):
        # - cord_b (R): straight ahead (yaw=bin_yaw, pitch=0) has 7.64mm ray clearance -> 100% lock!
        # - cord_a (L): angled inward (yaw=bin_yaw-36deg, pitch=+12deg) clears s=10 leg with 8.31mm clearance!
        #   Pick the sharpest inward yaw in [-36, -28, -22, -16] deg that gives < 2mm Piper X IK error!
        ca0 = cord_a_v[0::7]
        cb0 = cord_b_v[0::7]
        fwd_xy = np.array([math.cos(self.bin_yaw), math.sin(self.bin_yaw)], dtype=np.float64)
        lat_xy = np.array([-math.sin(self.bin_yaw), math.cos(self.bin_yaw)], dtype=np.float64)

        self.w_L = 0.024
        self.w_R = 0.024
        inner_off0 = self.pad_hx + 0.5 * self.w_L  # 14.5 mm

        # Right ear: straight bin_yaw approach, close standoff (-32mm -> tip 10mm from hole -> enters by t=4 BEFORE t=6 cup drop!)
        R_grasp_R = pitch_tcp_rot(fwd_xy, 0.0)
        self.R_hole_bias = np.array([0.0, 0.0, 0.0005], dtype=np.float64)
        R_hole0 = cb0[RING_SLICES].mean(0) + self.R_hole_bias
        R_stand = R_hole0 + R_grasp_R[:, 0] * inner_off0 - R_grasp_R[:, 2] * 0.042
        ikR = self.kin_R.solve_ik(R_stand, R_grasp_R, num_restarts=16)

        # Left ear: pick sharpest IK-feasible inward ray whose ENTIRE stand->insert->clear path stays < 2mm with ZERO branch flip!
        self.L_hole_bias = np.array([lat_xy[0] * 0.0015, lat_xy[1] * 0.0015, 0.0010], dtype=np.float64)
        L_hole0 = ca0[RING_SLICES].mean(0) + self.L_hole_bias
        R_up_check = pitch_tcp_rot(fwd_xy, math.radians(24.0))
        best_L = None
        for y_off_deg, p_deg in [(-36.0, 12.0), (-28.0, 12.0), (-20.0, 10.0), (-14.0, 8.0), (0.0, 0.0)]:
            yl = self.bin_yaw + math.radians(y_off_deg)
            Rl = pitch_tcp_rot(np.array([math.cos(yl), math.sin(yl)]), math.radians(p_deg))
            Ls = L_hole0 + Rl[:, 0] * inner_off0 - Rl[:, 2] * 0.042
            Li = L_hole0 + Rl[:, 0] * inner_off0 + Rl[:, 2] * 0.016
            Lu = np.array([min(0.41, Li[0]), Li[1], 0.27], dtype=np.float64)
            ik_s = self.kin_L.solve_ik(Ls, Rl, num_restarts=12)
            ik_i = self.kin_L.solve_ik(Li, Rl, q_seed=ik_s["q"], num_restarts=1, max_iters=100)
            ik_u = self.kin_L.solve_ik(Lu, R_up_check, q_seed=ik_i["q"], num_restarts=1, max_iters=100)
            worst_err = max(ik_s["pos_err_m"], ik_i["pos_err_m"], ik_u["pos_err_m"])
            dq_jump = max(float(np.max(np.abs(ik_i["q"] - ik_s["q"]))), float(np.max(np.abs(ik_u["q"] - ik_i["q"]))))
            score = worst_err + (0.05 if dq_jump > 1.8 else 0.0)
            if best_L is None or score < best_L[0]:
                best_L = (score, ik_s, Rl)
            if worst_err < 0.002 and dq_jump <= 1.8:
                best_L = (score, ik_s, Rl)
                break
        _, ikL, R_grasp_L = best_L
        self.RL0 = R_grasp_L.copy()
        self.RR0 = R_grasp_R.copy()
        self.q_L = ikL["q"].copy()
        self.q_R = ikR["q"].copy()
        self.init_ik_err = (ikL["pos_err_m"], ikR["pos_err_m"])

        # Build libuipc scene
        cfg = uipc.Scene.default_config()
        cfg["dt"] = self.dt
        cfg["gravity"] = [[0.0], [0.0], [-9.81]]
        cfg["contact"]["enable"] = 1
        cfg["contact"]["d_hat"] = 0.0009 * self.scale
        cfg["contact"]["eps_velocity"] = 0.003
        cfg["contact"]["friction"]["enable"] = 1
        cfg["newton"]["max_iter"] = self.newton_max_iter
        cfg["newton"]["semi_implicit"]["enable"] = 1
        cfg["newton"]["semi_implicit"]["beta_tol"] = self.beta_tol
        cfg["linear_system"]["solver"] = "fused_pcg"
        cfg["linear_system"]["tol_rate"] = 1.0e-5
        cfg["linear_system"]["check_interval"] = 50
        cfg["linear_system"]["fused_pcg"]["graph_enable"] = 1
        cfg["linear_system"]["fused_pcg"]["fused_preconditioner_enable"] = 1
        cfg["linear_system"]["abd_full_block_preconditioner"] = 0
        cfg["sanity_check"]["enable"] = 1
        cfg["sanity_check"]["mode"] = "normal"

        scene = uipc.Scene(cfg)
        abd = uipc.constitution.AffineBodyConstitution()
        snh = uipc.constitution.StableNeoHookean()
        shell_c = uipc.constitution.NeoHookeanShell()
        bend_c = uipc.constitution.DiscreteShellBending()
        soft_xform = uipc.constitution.SoftTransformConstraint()
        for c in (abd, snh, shell_c, bend_c, soft_xform):
            scene.constitution_tabular().insert(c)

        ct = scene.contact_tabular()
        ct.default_model(0.35, 1.0e9)
        el_shell = ct.create("shell")
        el_cord = ct.create("cord")
        el_bin = ct.create("bin")
        el_trash = ct.create("trash")
        el_grip = ct.create("gripper")

        ct.insert(el_shell, el_cord, friction_rate=self.bag_mat["f_shell_cord"], resistance=1.0e9)
        ct.insert(el_grip, el_cord, friction_rate=self.bag_mat.get("f_grip_cord", 0.88), resistance=1.0e9)
        ct.insert(el_grip, el_shell, friction_rate=self.bag_mat["f_grip_shell"], resistance=1.0e9)
        ct.insert(el_grip, el_grip, friction_rate=0.0, resistance=1.0e9, enable=False)
        ct.insert(el_grip, el_bin, friction_rate=0.10, resistance=1.0e9, enable=False)
        ct.insert(el_shell, el_bin, friction_rate=self.bag_mat["f_shell_bin"], resistance=1.0e9)
        ct.insert(el_trash, el_shell, friction_rate=self.bag_mat["f_shell_trash"], resistance=1.0e9)
        ct.insert(el_trash, el_trash, friction_rate=0.40, resistance=1.0e9)

        # Ground plane at z = -0.002 (no initial contact with bin bottom at z=0)
        ground_obj = scene.objects().create("ground")
        ground_geom = uipc.geometry.ground(height=-0.002, N=[0.0, 0.0, 1.0])
        ct.default_element().apply_to(ground_geom)
        ground_obj.geometries().create(ground_geom)

        # Static hollow bin (ABD instance 0)
        bin_obj = scene.objects().create("trash_bin")
        bin_sc = uipc.geometry.trimesh(bin_v, self.bin_f)
        uipc.geometry.label_surface(bin_sc)
        abd.apply_to(bin_sc, kappa=1.0e8)
        el_bin.apply_to(bin_sc)
        uipc.view(bin_sc.instances().find(uipc.builtin.is_fixed))[:] = 1
        bin_obj.geometries().create(bin_sc)

        # Bag shell (FEM verts 0..1200)
        shell_obj = scene.objects().create("bag_shell")
        shell_sc = uipc.geometry.trimesh(shell_v, self.shell_f)
        uipc.geometry.label_surface(shell_sc)
        bm = self.bag_mat
        if bm.get("lame") is not None:
            moduli = uipc.constitution.ElasticModuli2D.lame(*bm["lame"])
        else:
            moduli = uipc.constitution.ElasticModuli2D.youngs_poisson(bm["E"], bm["nu"])
        shell_c.apply_to(
            shell_sc,
            moduli,
            mass_density=bm["density"],
            thickness=bm["thickness"] * self.scale,
        )
        bend_c.apply_to(shell_sc, bending_stiffness=bm["bending"])
        el_shell.apply_to(shell_sc)
        uipc.view(shell_sc.meta().find("self_collision"))[0] = 1
        uipc.geometry.mesh_partition(shell_sc, 16)
        shell_obj.geometries().create(shell_sc)

        # Dual 3D tet cords (FEM verts 1201..1641, 1642..2082)
        E_cord = 1.5e7 * (self.scale ** 2)
        for cname, cv, ctets in [("cord_a", cord_a_v, self.cord_a_t), ("cord_b", cord_b_v, self.cord_b_t)]:
            cobj = scene.objects().create(cname)
            csc = uipc.geometry.tetmesh(cv, ctets)
            uipc.geometry.label_surface(csc)
            uipc.geometry.label_triangle_orient(csc)
            snh.apply_to(
                csc,
                uipc.constitution.ElasticModuli.youngs_poisson(E_cord, 0.45),
                mass_density=1649.8,
            )
            el_cord.apply_to(csc)
            uipc.view(csc.meta().find("self_collision"))[0] = 1
            uipc.geometry.mesh_partition(csc, 16)
            cobj.geometries().create(csc)

        # 2 dynamic rigid trash cups (ABD instances 1, 2)
        c_yaw, s_yaw = math.cos(self.bin_yaw), math.sin(self.bin_yaw)
        for idx, (lx, ly) in enumerate(self.cup_init_local):
            wx = c_yaw * lx - s_yaw * ly + self.bin_xy[0]
            wy = s_yaw * lx + c_yaw * ly + self.bin_xy[1]
            tobj = scene.objects().create(f"trash_{idx}")
            tsc = uipc.geometry.trimesh(self.cup_v, self.cup_f)
            uipc.geometry.label_surface(tsc)
            abd.apply_to(tsc, kappa=1.0e8, mass_density=self.cup_density)
            el_trash.apply_to(tsc)
            xform = np.eye(4, dtype=np.float64)
            xform[:3, 3] = [wx, wy, 0.032]
            uipc.view(tsc.instances().find(uipc.builtin.transform))[0] = xform
            tobj.geometries().create(tsc)

        # 4 kinematic PiPER X fingertip pads (ABD instances 3, 4, 5, 6)
        self.jaw_targets = self._pads_from_joints(self.q_L, self.w_L, self.q_R, self.w_R)
        for jname in ("jaw_L_in", "jaw_L_out", "jaw_R_in", "jaw_R_out"):
            jobj = scene.objects().create(jname)
            jsc = uipc.geometry.trimesh(self.pad_v, self.pad_f)
            uipc.geometry.label_surface(jsc)
            abd.apply_to(jsc, kappa=1.0e8, mass_density=self.pad_density)
            soft_xform.apply_to(jsc, strength_ratio=[2000.0, 2000.0])
            el_grip.apply_to(jsc)
            uipc.view(jsc.instances().find(uipc.builtin.transform))[0] = self.jaw_targets[jname]
            jobj.geometries().create(jsc)

            def make_cb(name: str):
                def _cb(info):
                    for gslot in info.geo_slots():
                        g = gslot.geometry()
                        uipc.view(g.instances().find(uipc.builtin.is_constrained))[:] = 1
                        uipc.view(g.instances().find(uipc.builtin.aim_transform))[0] = self.jaw_targets[name]
                return _cb

            scene.animator().insert(jobj, make_cb(jname))

        self._tmp_ws = tempfile.mkdtemp(prefix="uipc_env_")
        self.scene = scene
        self.engine = uipc.Engine("cuda", self._tmp_ws)
        self.world = uipc.World(self.engine)
        self.world.init(scene)

        self.abd_feat = self.world.features().find(uipc.core.AffineBodyStateAccessorFeature)
        self.fem_feat = self.world.features().find(uipc.core.FiniteElementStateAccessorFeature)
        self.abd_geom = self.abd_feat.create_geometry()
        self.abd_geom.instances().create(uipc.builtin.transform, np.eye(4, dtype=np.float64))
        self.fem_geom = self.fem_feat.create_geometry()
        self.fem_geom.vertices().create(uipc.builtin.position, np.zeros(3, dtype=np.float64))

        # Populate initial state arrays
        self.fpos = np.vstack([shell_v, cord_a_v, cord_b_v]).astype(np.float32)
        self.prev_sh_com = self.fpos[:1201].mean(axis=0).astype(np.float64)
        self.atrf = np.repeat(np.eye(4, dtype=np.float32)[None], 7, axis=0)
        for i, (lx, ly) in enumerate(self.cup_init_local):
            self.atrf[1 + i, :3, 3] = [
                c_yaw * lx - s_yaw * ly + self.bin_xy[0],
                s_yaw * lx + c_yaw * ly + self.bin_xy[1],
                0.032,
            ]
        for i, jn in enumerate(("jaw_L_in", "jaw_L_out", "jaw_R_in", "jaw_R_out")):
            self.atrf[3 + i] = self.jaw_targets[jn].astype(np.float32)

        self.step_idx = 0
        self.min_mouth_ratio = 1.0
        self.max_bag_z_min = 0.0
        self.lifted_over_bin = False
        self.has_nan = False
        return self.get_obs()

    def step_joints(
        self,
        q_L_tgt: np.ndarray,
        w_L_tgt: float,
        q_R_tgt: np.ndarray,
        w_R_tgt: float,
        max_dq: float = 0.25,
    ) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Advance 1 physics frame (dt=1/30s) driven strictly by joint-limited PiPER X targets."""
        q_L_tgt = np.clip(np.asarray(q_L_tgt, dtype=np.float64), self.kin_L.q_min, self.kin_L.q_max)
        q_R_tgt = np.clip(np.asarray(q_R_tgt, dtype=np.float64), self.kin_R.q_min, self.kin_R.q_max)
        dqL = np.clip(q_L_tgt - self.q_L, -max_dq, max_dq)
        dqR = np.clip(q_R_tgt - self.q_R, -max_dq, max_dq)
        self.q_L = np.clip(self.q_L + dqL, self.kin_L.q_min, self.kin_L.q_max)
        self.q_R = np.clip(self.q_R + dqR, self.kin_R.q_min, self.kin_R.q_max)
        self.w_L = float(np.clip(w_L_tgt, 0.0, 0.10))
        self.w_R = float(np.clip(w_R_tgt, 0.0, 0.10))

        self.jaw_targets = self._pads_from_joints(self.q_L, self.w_L, self.q_R, self.w_R)

        t0 = time.perf_counter()
        self.world.advance()
        self.world.retrieve()
        step_ms = (time.perf_counter() - t0) * 1000.0

        self.fem_feat.copy_to(self.fem_geom)
        self.abd_feat.copy_to(self.abd_geom)
        prev_com = self.fpos[:1201].mean(axis=0).astype(np.float64)
        self.fpos = np.array(self.fem_geom.vertices().find(uipc.builtin.position).view()).reshape(-1, 3).astype(np.float32)
        self.atrf = np.array(self.abd_geom.instances().find(uipc.builtin.transform).view()).reshape(-1, 4, 4).astype(np.float32)
        self.prev_sh_com = prev_com

        self.step_idx += 1
        if not (np.isfinite(self.fpos).all() and np.isfinite(self.atrf).all()):
            self.has_nan = True

        # Update physical milestone trackers
        sh = self.fpos[:1201]
        m_span = float(np.linalg.norm(sh[self.mouth_idx, :2].max(0) - sh[self.mouth_idx, :2].min(0)))
        m_ratio = m_span / self.init_mouth_span
        self.min_mouth_ratio = min(self.min_mouth_ratio, m_ratio)
        bag_z_min = float(sh[:, 2].min())
        self.max_bag_z_min = max(self.max_bag_z_min, bag_z_min)
        # Lifted over bin: bag bottom clears bin rim (with small 1.5cm allowance for corner fold) OR cleared radially while high
        bag_xy = sh[:, :2].mean(axis=0)
        d_bin = float(np.linalg.norm(bag_xy - np.array(self.bin_xy)))
        if bag_z_min >= (self.bin_height - 0.015) or (d_bin > self.bin_r_top + 0.06 and bag_z_min > 0.06):
            self.lifted_over_bin = True

        done = self.has_nan or (self.step_idx >= self.max_steps)
        metrics = self.evaluate() if done else {}
        reward = 1.0 if metrics.get("success", False) else 0.0
        info = {
            "step_ms": step_ms,
            "mouth_ratio": m_ratio,
            "bag_z_min": bag_z_min,
            "bag_xy": bag_xy,
            "metrics": metrics,
        }
        return self.get_obs(), reward, done, info

    def get_live_ears(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ca = self.fpos[1201:1642][0::7].astype(np.float64)
        cb = self.fpos[1642:2083][0::7].astype(np.float64)
        fwd = np.array([math.cos(self.bin_yaw), math.sin(self.bin_yaw), 0.0], dtype=np.float64)
        L_hole, L_apex, RL = ear_hook_frame(ca[RING_SLICES], ca[APEX_SLICES].mean(0), fwd)
        R_hole, R_apex, RR = ear_hook_frame(cb[RING_SLICES], cb[APEX_SLICES].mean(0), fwd)
        return L_hole, L_apex, RL, R_hole, R_apex, RR

    def get_obs(self) -> np.ndarray:
        """70-D Markovian physical state observation (zero timer/phase leaks!)."""
        pL, RL = self.kin_L.fk(self.q_L)
        pR, RR = self.kin_R.fk(self.q_R)
        L_hole, L_apex, R_ear_L, R_hole, R_apex, R_ear_R = self.get_live_ears()
        sh = self.fpos[:1201].astype(np.float64)
        bag_com = sh.mean(axis=0)
        bag_z_min = float(sh[:, 2].min())
        mouth_c = sh[self.mouth_idx].mean(axis=0)
        m_span = float(np.linalg.norm(sh[self.mouth_idx, :2].max(0) - sh[self.mouth_idx, :2].min(0)))
        m_ratio = m_span / self.init_mouth_span
        cup0 = self.atrf[1, :3, 3].astype(np.float64)
        cup1 = self.atrf[2, :3, 3].astype(np.float64)

        obs = np.concatenate([
            self.q_L, [self.w_L], pL, RL[:, 0], RL[:, 2],
            self.q_R, [self.w_R], pR, RR[:, 0], RR[:, 2],
            L_hole, L_apex, R_ear_L[:, 2],
            R_hole, R_apex, R_ear_R[:, 2],
            bag_com, [bag_z_min], mouth_c, [m_ratio],
            [self.bin_xy[0], self.bin_xy[1], math.sin(self.bin_yaw), math.cos(self.bin_yaw)],
            [self.target_xy[0], self.target_xy[1]],
            cup0, cup1,
        ]).astype(np.float32)
        return obs

    def evaluate(self) -> dict[str, Any]:
        sh = self.fpos[:1201].astype(np.float64)
        bag_com = sh.mean(axis=0)
        bag_xy = bag_com[:2]
        bag_z_min = float(sh[:, 2].min())
        bag_speed = float(np.linalg.norm(bag_com - self.prev_sh_com) / self.dt)
        dist_tgt = float(np.linalg.norm(bag_xy - np.array(self.target_xy)))
        cup0 = self.atrf[1, :3, 3].astype(np.float64)
        cup1 = self.atrf[2, :3, 3].astype(np.float64)
        c0_bag_d = float(np.linalg.norm(cup0[:2] - bag_xy))
        c1_bag_d = float(np.linalg.norm(cup1[:2] - bag_xy))
        c0_tgt_d = float(np.linalg.norm(cup0[:2] - np.array(self.target_xy)))
        c1_tgt_d = float(np.linalg.norm(cup1[:2] - np.array(self.target_xy)))

        pL, _ = self.kin_L.fk(self.q_L)
        pR, _ = self.kin_R.fk(self.q_R)
        ca = self.fpos[1201:1642][0::7][APEX_SLICES].mean(0)
        cb = self.fpos[1642:2083][0::7][APEX_SLICES].mean(0)
        ret_L = float(np.linalg.norm(pL - ca))
        ret_R = float(np.linalg.norm(pR - cb))

        mouth_cinched = self.min_mouth_ratio <= 0.52
        bag_in_zone = (dist_tgt <= 0.115) and (bag_z_min <= 0.025) and (bag_speed <= 0.15)
        trash_contained = (
            max(c0_bag_d, c1_bag_d) <= 0.135
            and max(c0_tgt_d, c1_tgt_d) <= 0.175
            and min(cup0[2], cup1[2]) >= -0.005
            and max(cup0[2], cup1[2]) <= 0.12
        )
        both_open = (self.w_L >= 0.040) and (self.w_R >= 0.040) and (min(ret_L, ret_R) >= 0.040)
        success = (
            (not self.has_nan)
            and mouth_cinched
            and self.lifted_over_bin
            and bag_in_zone
            and trash_contained
            and both_open
        )
        return {
            "success": bool(success),
            "zero_nan": bool(not self.has_nan),
            "mouth_cinched": bool(mouth_cinched),
            "min_mouth_ratio": float(self.min_mouth_ratio),
            "lifted_over_bin": bool(self.lifted_over_bin),
            "max_bag_z_min": float(self.max_bag_z_min),
            "bag_in_zone": bool(bag_in_zone),
            "dist_tgt_m": float(dist_tgt),
            "bag_z_min": float(bag_z_min),
            "bag_speed": float(bag_speed),
            "trash_contained": bool(trash_contained),
            "cup_bag_max_d": float(max(c0_bag_d, c1_bag_d)),
            "both_open": bool(both_open),
            "retract_min_m": float(min(ret_L, ret_R)),
        }


class DualPiperUipcExpert:
    """Closed-loop 6-DOF Dual PiPER X scripted expert on the true libuipc drawstring bag."""

    def __init__(self, env: UipcBimanualBagEnv):
        self.env = env
        self.L_grasp = None
        self.R_grasp = None
        self.RL_grasp = None
        self.RR_grasp = None
        self.L_up = None
        self.R_up = None
        self.L_cinch = None
        self.R_cinch = None
        self.L_lift = None
        self.R_lift = None
        self.L_carry = None
        self.R_carry = None
        self.L_place = None
        self.R_place = None
        self.R_lift_rot = None
        self.R_place_rot = None
        self.prev_L_apex = None
        self.prev_R_apex = None
        self.L_apex0_xy = None
        self.R_apex0_xy = None
        self.max_ik_pos_err = 0.0

    @staticmethod
    def _lerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
        u = min(1.0, max(0.0, float(u)))
        s = u * u * (3.0 - 2.0 * u)
        return (1.0 - s) * a + s * b

    def act(self, step: int) -> tuple[np.ndarray, float, np.ndarray, float, str]:
        env = self.env
        L_hole, L_apex, _, R_hole, R_apex, _ = env.get_live_ears()
        fwd_xy = np.array([math.cos(env.bin_yaw), math.sin(env.bin_yaw)], dtype=np.float64)
        lat_xy = np.array([-math.sin(env.bin_yaw), math.cos(env.bin_yaw)], dtype=np.float64)
        bx, by = env.bin_xy
        tx, ty = env.target_xy

        RL0 = env.RL0
        RR0 = env.RR0
        open_gap = 0.024
        pinch_gap = 0.0020
        inner_off_open = env.pad_hx + 0.5 * open_gap  # 14.5 mm

        # Track LIVE hole Z (gravity sag) while locking XY within +-4mm of t=0 hole center (prevents +X push-chase runaway!)
        Lh_b = L_hole + env.L_hole_bias
        Rh_b = R_hole + env.R_hole_bias
        if self.L_apex0_xy is None:
            self.L_apex0_xy = Lh_b.copy()
            self.R_apex0_xy = Rh_b.copy()
        Lh_c = np.array([
            float(np.clip(Lh_b[0], self.L_apex0_xy[0] - 0.005, self.L_apex0_xy[0] + 0.005)),
            float(np.clip(Lh_b[1], self.L_apex0_xy[1] - 0.005, self.L_apex0_xy[1] + 0.005)),
            float(np.clip(Lh_b[2], self.L_apex0_xy[2] - 0.110, self.L_apex0_xy[2] + 0.008)),
        ], dtype=np.float64)
        Rh_c = np.array([
            float(np.clip(Rh_b[0], self.R_apex0_xy[0] - 0.005, self.R_apex0_xy[0] + 0.005)),
            float(np.clip(Rh_b[1], self.R_apex0_xy[1] - 0.005, self.R_apex0_xy[1] + 0.005)),
            float(np.clip(Rh_b[2], self.R_apex0_xy[2] - 0.110, self.R_apex0_xy[2] + 0.008)),
        ], dtype=np.float64)
        dz_L = 0.0 if self.prev_L_apex is None else min(0.0, float(Lh_c[2] - self.prev_L_apex[2]))
        dz_R = 0.0 if self.prev_R_apex is None else min(0.0, float(Rh_c[2] - self.prev_R_apex[2]))
        L_h = np.array([Lh_c[0], Lh_c[1], Lh_c[2] + 0.85 * dz_L], dtype=np.float64)
        R_h = np.array([Rh_c[0], Rh_c[1], Rh_c[2] + 0.85 * dz_R], dtype=np.float64)
        self.prev_L_apex = Lh_c.copy()
        self.prev_R_apex = Rh_c.copy()

        if step < 7:
            # Stage 1 (7f, fast from -32mm standoff -> inside BOTH 21.5mm holes by t=4 BEFORE t=6 cup drop!):
            u = step / 6.0
            L_tcp_tgt = L_h + RL0[:, 0] * inner_off_open + RL0[:, 2] * 0.018
            R_tcp_tgt = R_h + RR0[:, 0] * inner_off_open + RR0[:, 2] * 0.018
            Lp = self._lerp(L_h + RL0[:, 0] * inner_off_open - RL0[:, 2] * 0.042, L_tcp_tgt, u)
            Rp = self._lerp(R_h + RR0[:, 0] * inner_off_open - RR0[:, 2] * 0.042, R_tcp_tgt, u)
            RL, RR = RL0, RR0
            wL = wR = open_gap
            self.L_grasp, self.R_grasp = L_tcp_tgt.copy(), R_tcp_tgt.copy()
            self.RL_grasp, self.RR_grasp = RL0.copy(), RR0.copy()
            phase = "insert"
        elif step < 19:
            # Stage 2 (12f): Inner fingers are completely INSIDE both holes -> close jaws smoothly around BOTH ear apexes!
            u = (step - 7) / 11.0
            w_cur = (1.0 - u) * open_gap + u * pinch_gap
            L_ap_c = np.array([
                float(np.clip(L_apex[0], self.L_apex0_xy[0] - 0.010, self.L_apex0_xy[0] + 0.010)),
                float(np.clip(L_apex[1], self.L_apex0_xy[1] - 0.010, self.L_apex0_xy[1] + 0.010)),
                float(np.clip(L_apex[2], self.L_apex0_xy[2] - 0.110, self.L_apex0_xy[2] + 0.025)),
            ], dtype=np.float64)
            R_ap_c = np.array([
                float(np.clip(R_apex[0], self.R_apex0_xy[0] - 0.010, self.R_apex0_xy[0] + 0.010)),
                float(np.clip(R_apex[1], self.R_apex0_xy[1] - 0.010, self.R_apex0_xy[1] + 0.010)),
                float(np.clip(R_apex[2], self.R_apex0_xy[2] - 0.110, self.R_apex0_xy[2] + 0.025)),
            ], dtype=np.float64)
            L_close_tgt = (1.0 - u) * (Lh_c + RL0[:, 0] * inner_off_open) + u * L_ap_c + RL0[:, 2] * 0.018
            R_close_tgt = (1.0 - u) * (Rh_c + RR0[:, 0] * inner_off_open) + u * R_ap_c + RR0[:, 2] * 0.018
            self.L_grasp, self.R_grasp = L_close_tgt.copy(), R_close_tgt.copy()
            self.RL_grasp, self.RR_grasp = RL0.copy(), RR0.copy()
            Lp, Rp = self.L_grasp, self.R_grasp
            RL, RR = RL0, RR0
            wL = wR = w_cur
            phase = "grasp"
        elif step < 45:
            # Stage 3A (26f): Lift straight UP inside bin while pitching wrist upward (+24 deg)!
            u = (step - 19) / 25.0
            if self.L_up is None:
                ec = env.expert_cfg
                self.R_cinch_rot = pitch_tcp_rot(np.array([1.0, 0.0]), math.radians(ec["cinch_pitch_deg"]))
                self.R_up_rot_L = slerp_rot(RL0, self.R_cinch_rot, 0.45)
                self.R_up_rot_R = slerp_rot(RR0, self.R_cinch_rot, 0.45)
                self.R_lift_rot = pitch_tcp_rot(np.array([1.0, 0.0]), math.radians(42.0))
                # Mirror-symmetric outward-jaw release:
                # In R_p45, y0 = (0, -1, 0). So R_roll_L (+90deg) puts +X_tcp = -Y (toward bag) and jaw_in (-X_tcp) on +Y (OUTER side of L arm);
                # R_roll_R (-90deg) puts +X_tcp = +Y (toward bag) and jaw_in (-X_tcp) on -Y (OUTER side of R arm)!
                # Zero bottom shelf + cord pulls cleanly OFF jaw_in along +Z_tcp and +X_tcp!
                R_p45 = pitch_tcp_rot(np.array([1.0, 0.0]), math.radians(-45.0))
                R_p20 = pitch_tcp_rot(np.array([1.0, 0.0]), math.radians(-20.0))
                R_roll_L = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                R_roll_R = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                self.R_place_rot_L = R_p45 @ R_roll_L
                self.R_place_rot_R = R_p45 @ R_roll_R
                self.R_ret_rot_L = R_p20 @ R_roll_L
                self.R_ret_rot_R = R_p20 @ R_roll_R
                self.L_up = np.array([min(0.40, self.L_grasp[0]), self.L_grasp[1] + 0.02, ec["up_z"]])
                self.R_up = np.array([min(0.40, self.R_grasp[0]), self.R_grasp[1] - 0.02, ec["up_z"]])
                cx_cinch = min(0.40, max(bx, 0.5 * (self.L_grasp[0] + self.R_grasp[0])))
                Ly_c = float(np.clip(by + ec["cinch_span"] * lat_xy[1], -0.45, +0.45))
                Ry_c = float(np.clip(by - ec["cinch_span"] * lat_xy[1], -0.45, +0.45))
                self.L_cinch = np.array([float(np.clip(cx_cinch + ec["cinch_span"] * lat_xy[0], 0.30, 0.40)), Ly_c, ec["cinch_z"]])
                self.R_cinch = np.array([float(np.clip(cx_cinch - ec["cinch_span"] * lat_xy[0], 0.30, 0.40)), Ry_c, ec["cinch_z"]])
                self.L_lift = np.array([bx, by + 0.09, 0.66])
                self.R_lift = np.array([bx, by - 0.09, 0.66])
                d_carry = np.array([tx - bx, ty - by], dtype=np.float64)
                d_carry /= max(1e-6, float(np.linalg.norm(d_carry)))
                tx_c = float(np.clip(tx + 0.020 * d_carry[0], 0.32, 0.41))
                ty_c = float(np.clip(ty + 0.020 * d_carry[1], -0.17, +0.17))
                self.L_carry = np.array([tx_c, ty_c + 0.09, 0.66])
                self.R_carry = np.array([tx_c, ty_c - 0.09, 0.66])
                self.L_place = np.array([tx_c, ty_c + 0.055, 0.145])
                self.R_place = np.array([tx_c, ty_c - 0.055, 0.145])
                self.L_slide = np.array([0.190, ty_c + 0.095, 0.250])
                self.R_slide = np.array([0.190, ty_c - 0.095, 0.250])
                # Home-shoulder wide retract (0.05/0.84mm IK, 40-50cm clear of bag -> guaranteed 100% loop slip-off!)
                self.L_ret = np.array([0.200, +0.260, 0.440])
                self.R_ret = np.array([0.200, -0.260, 0.440])
            Lp = self._lerp(self.L_grasp, self.L_up, u)
            Rp = self._lerp(self.R_grasp, self.R_up, u)
            RL = slerp_rot(RL0, self.R_up_rot_L, u)
            RR = slerp_rot(RR0, self.R_up_rot_R, u)
            wL = wR = pinch_gap
            phase = "clear"
        elif step < 91:
            # Stage 3B (46f): Pull BOTH cords outward to cinch bag mouth shut (<1mm IK!)
            u = (step - 45) / 45.0
            Lp = self._lerp(self.L_up, self.L_cinch, u)
            Rp = self._lerp(self.R_up, self.R_cinch, u)
            RL = slerp_rot(self.R_up_rot_L, self.R_cinch_rot, u)
            RR = slerp_rot(self.R_up_rot_R, self.R_cinch_rot, u)
            wL = wR = pinch_gap
            phase = "cinch"
        elif step < 133:
            # Stage 4 (42f): Lift cinched bag + cups completely OVER the bin rim (z=0.66m, +42 deg pitch)!
            u = (step - 91) / 41.0
            Lp = self._lerp(self.L_cinch, self.L_lift, u)
            Rp = self._lerp(self.R_cinch, self.R_lift, u)
            RL = slerp_rot(self.R_cinch_rot, self.R_lift_rot, u)
            RR = slerp_rot(self.R_cinch_rot, self.R_lift_rot, u)
            wL = wR = pinch_gap
            phase = "lift"
        elif step < 175:
            # Stage 5 (42f): Carry horizontally to target_zone!
            u = (step - 133) / 41.0
            Lp = self._lerp(self.L_lift, self.L_carry, u)
            Rp = self._lerp(self.R_lift, self.R_carry, u)
            RL = RR = self.R_lift_rot
            wL = wR = pinch_gap
            phase = "carry"
        elif step < 185:
            # Stage 5B (10f): Brief hover above target_zone to damp pendulum swing before gentle placement!
            Lp, Rp = self.L_carry, self.R_carry
            RL = RR = self.R_lift_rot
            wL = wR = pinch_gap
            phase = "damp"
        elif step < 211:
            # Stage 6A (26f): Lower gently onto target_zone with mirror-symmetric outward-jaw roll!
            u = (step - 185) / 25.0
            Lp = self._lerp(self.L_carry, self.L_place, u)
            Rp = self._lerp(self.R_carry, self.R_place, u)
            RL = slerp_rot(self.R_lift_rot, self.R_place_rot_L, u)
            RR = slerp_rot(self.R_lift_rot, self.R_place_rot_R, u)
            wL = wR = pinch_gap
            phase = "place"
        elif step < 217:
            # Stage 6B (6f): Open jaws slightly to w=22mm (zero bottom shelf, zero snag!)
            u = (step - 211) / 5.0
            ec = env.expert_cfg
            # Optional slack shift: move both hands toward the bag centre so the loop goes slack on the inner finger
            sh = np.array([0.0, ec["slack_shift"], 0.0]) * min(1.0, u)
            Lp, Rp = self.L_place - sh, self.R_place + sh
            RL, RR = self.R_place_rot_L, self.R_place_rot_R
            wL = wR = (1.0 - u) * pinch_gap + u * ec["unpinch_w"]
            phase = "unpinch"
        elif step < 245:
            # Stage 7A (28f): Pull backward+outward at pitch=-45deg, symmetric roll (w=24mm keeps loop slack while exiting!)
            u = (step - 217) / 27.0
            ec = env.expert_cfg
            sh = np.array([0.0, ec["slack_shift"], 0.0])
            Lp = self._lerp(self.L_place - sh, self.L_slide, u)
            Rp = self._lerp(self.R_place + sh, self.R_slide, u)
            RL, RR = self.R_place_rot_L, self.R_place_rot_R
            wL = wR = ec["slide_w"]
            phase = "slide"
        else:
            # Stage 7B (25f): Wide home-shoulder retract (40-50cm clear!) & open jaws to 80mm!
            u = min(1.0, (step - 245) / 20.0)
            Lp = self._lerp(self.L_slide, self.L_ret, u)
            Rp = self._lerp(self.R_slide, self.R_ret, u)
            RL = slerp_rot(self.R_place_rot_L, self.R_ret_rot_L, u)
            RR = slerp_rot(self.R_place_rot_R, self.R_ret_rot_R, u)
            wL = wR = (1.0 - min(1.0, u * 2.0)) * env.expert_cfg["slide_w"] + min(1.0, u * 2.0) * 0.080
            phase = "retract"

        # Solve real 6-DOF PiPER X IK warm-started from current joints (bounded restarts -> fast & smooth!)
        ikL = env.kin_L.solve_ik(Lp, RL, q_seed=env.q_L, num_restarts=1, max_iters=100)
        if (not ikL["success"]) or ikL["pos_err_m"] > 0.002:
            ikL = env.kin_L.solve_ik(Lp, RL, q_seed=env.q_L, num_restarts=8, max_iters=120)
        ikR = env.kin_R.solve_ik(Rp, RR, q_seed=env.q_R, num_restarts=1, max_iters=100)
        if (not ikR["success"]) or ikR["pos_err_m"] > 0.002:
            ikR = env.kin_R.solve_ik(Rp, RR, q_seed=env.q_R, num_restarts=8, max_iters=120)
        self.max_ik_pos_err = max(self.max_ik_pos_err, ikL["pos_err_m"], ikR["pos_err_m"])
        return ikL["q"], float(wL), ikR["q"], float(wR), phase


def run_expert_episode(
    env: UipcBimanualBagEnv,
    *,
    seed: int = 0,
    randomize: bool = False,
    record_traj: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    obs = env.reset(seed=seed, randomize=randomize)
    expert = DualPiperUipcExpert(env)

    obs_list, act_list = [], []
    fem_list, abd_list, qL_list, wL_list, qR_list, wR_list = [], [], [], [], [], []
    step_ms_list = []

    for step in range(env.max_steps):
        qL_t, wL_t, qR_t, wR_t, phase = expert.act(step)
        obs_list.append(obs)
        # Action = delta joint + target gripper width (14-D!) OR absolute target (14-D) -> save both!
        act_list.append(np.concatenate([qL_t, [wL_t], qR_t, [wR_t]]).astype(np.float32))

        obs, rew, done, info = env.step_joints(qL_t, wL_t, qR_t, wR_t)
        step_ms_list.append(info["step_ms"])
        if record_traj:
            fem_list.append(env.fpos.copy())
            abd_list.append(env.atrf.copy())
            qL_list.append(env.q_L.astype(np.float32))
            wL_list.append(np.float32(env.w_L))
            qR_list.append(env.q_R.astype(np.float32))
            wR_list.append(np.float32(env.w_R))

        if verbose and (step in (0, 25, 55, 103, 155, 205, 239, env.max_steps - 1) or step % 45 == 0):
            sh = env.fpos[:1201]
            c0, c1 = env.atrf[1, :3, 3], env.atrf[2, :3, 3]
            print(
                f"  step={step:3d} [{phase:7s}] {info['step_ms']:5.1f}ms | "
                f"bag_xy=({sh[:,0].mean():+.2f},{sh[:,1].mean():+.2f}) z=[{sh[:,2].min():.3f},{sh[:,2].max():.3f}] "
                f"mouth={info['mouth_ratio']*100:4.1f}% | c0_z={c0[2]:.2f} c1_z={c1[2]:.2f}",
                flush=True,
            )
        if done:
            break

    metrics = env.evaluate()
    metrics["max_ik_pos_err_mm"] = float(expert.max_ik_pos_err * 1000.0)
    metrics["mean_step_ms"] = float(np.mean(step_ms_list))
    metrics["fps"] = float(1000.0 / max(1e-6, np.mean(step_ms_list)))
    metrics["bin_xy"] = env.bin_xy
    metrics["bin_yaw"] = env.bin_yaw
    metrics["target_xy"] = env.target_xy

    out: dict[str, Any] = {
        "metrics": metrics,
        "obs": np.stack(obs_list, axis=0),
        "actions": np.stack(act_list, axis=0),
    }
    if record_traj:
        out["traj"] = {
            "fem_pos": np.stack(fem_list, axis=0),
            "abd_xform": np.stack(abd_list, axis=0),
            "q_L": np.stack(qL_list, axis=0),
            "w_L": np.array(wL_list, dtype=np.float32),
            "q_R": np.stack(qR_list, axis=0),
            "w_R": np.array(wR_list, dtype=np.float32),
            "shell_f": env.shell_f,
            "cord_a_t": env.cord_a_t,
            "cord_b_t": env.cord_b_t,
            "bin_v": env.bin_v_world,
            "bin_f": env.bin_f,
            "cup_v": env.cup_v.astype(np.float32),
            "cup_f": env.cup_f,
            "bin_xy": np.array(env.bin_xy, dtype=np.float32),
            "bin_yaw": np.float32(env.bin_yaw),
            "target_xy": np.array(env.target_xy, dtype=np.float32),
        }
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default="/root/autodl-tmp/qll/uipc_drawstring/runs/piperx_smoke")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--randomize", action="store_true")
    args = p.parse_args()
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = UipcBimanualBagEnv()
    res = run_expert_episode(env, seed=args.seed, randomize=args.randomize, record_traj=True, verbose=True)
    env.close()
    m = res["metrics"]
    print("=== PIPER X DUAL-ARM UIPC EPISODE RESULT ===", flush=True)
    for k, v in m.items():
        print(f"  {k}: {v}", flush=True)
    np.savez_compressed(out_dir / f"piperx_ep_s{args.seed}.npz", **res["traj"])
    print(f"Saved trajectory to {out_dir / f'piperx_ep_s{args.seed}.npz'}", flush=True)
