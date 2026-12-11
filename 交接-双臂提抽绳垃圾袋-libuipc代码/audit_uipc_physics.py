"""Quantitative physics smoothness & fidelity audit for libuipc drawstring bag trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def audit_traj(npz_path: Path) -> dict:
    d = np.load(npz_path)
    fem = d["fem_pos"].astype(np.float64)       # (T, 2083, 3)
    abd = d["abd_xform"].astype(np.float64)     # (T, 7, 4, 4)
    qL = d["q_L"].astype(np.float64)            # (T, 6)
    qR = d["q_R"].astype(np.float64)            # (T, 6)
    wL = d["w_L"].astype(np.float64)            # (T,)
    wR = d["w_R"].astype(np.float64)            # (T,)
    target_xy = d["target_xy"].astype(np.float64)
    bin_xy = d["bin_xy"].astype(np.float64)

    T = fem.shape[0]
    sh = fem[:, :1201, :]      # bag shell
    ca = fem[:, 1201:1642, :]  # cord A
    cb = fem[:, 1642:2083, :]  # cord B

    # 1. Second-order frame-to-frame vertex acceleration (smoothness / jitter, mm/frame^2)
    # Match V2aw's air_d2 (during lift/carry, frames ~100..200) and set_d2 (settled on target, frames ~235..269)
    d2_sh = np.linalg.norm(sh[2:] - 2.0 * sh[1:-1] + sh[:-2], axis=-1) * 1000.0  # (T-2, 1201) in mm
    air_sl = slice(min(100, T - 3), min(200, T - 2))
    set_sl = slice(min(235, T - 3), T - 2)
    air_d2_mm = float(np.mean(d2_sh[air_sl]))
    air_d2_p95_mm = float(np.percentile(d2_sh[air_sl], 95))
    set_d2_mm = float(np.mean(d2_sh[set_sl]))
    set_d2_p95_mm = float(np.percentile(d2_sh[set_sl], 95))

    # 2. Cord smoothness & zero NaN / explosion check
    max_step_disp_mm = float(np.max(np.linalg.norm(fem[1:] - fem[:-1], axis=-1)) * 1000.0)
    zero_nan = bool(np.isfinite(fem).all() and np.isfinite(abd).all())

    # 3. Mouth cinch ratio
    z0 = sh[0, :, 2]
    mouth_idx = np.where(z0 >= z0.max() - 0.03)[0]
    spans = np.array([np.linalg.norm(sh[t, mouth_idx, :2].max(0) - sh[t, mouth_idx, :2].min(0)) for t in range(T)])
    mouth_ratios = spans / max(1e-6, spans[0])
    min_mouth_ratio = float(mouth_ratios.min())

    # 4. Lift clearance & target landing
    bag_z_min_t = sh[:, :, 2].min(axis=1)
    max_bag_z_min_m = float(bag_z_min_t.max())
    final_bag_xy = sh[-1, :, :2].mean(axis=0)
    final_dist_tgt_m = float(np.linalg.norm(final_bag_xy - target_xy))

    # 5. Cup containment & floor/penetration check
    c0 = abd[:, 1, :3, 3]
    c1 = abd[:, 2, :3, 3]
    bag_xy_t = sh[:, :, :2].mean(axis=1)
    c0_bag_final = float(np.linalg.norm(c0[-1, :2] - bag_xy_t[-1]))
    c1_bag_final = float(np.linalg.norm(c1[-1, :2] - bag_xy_t[-1]))
    min_floor_z_mm = float(min(sh[:, :, 2].min(), ca[:, :, 2].min(), cb[:, :, 2].min()) * 1000.0)

    # 6. Joint smoothness (max |dq| rad/step)
    max_dq_L = float(np.max(np.abs(np.diff(qL, axis=0))))
    max_dq_R = float(np.max(np.abs(np.diff(qR, axis=0))))

    return {
        "file": npz_path.name,
        "frames": int(T),
        "zero_nan": zero_nan,
        "air_d2_mm": round(air_d2_mm, 3),
        "air_d2_p95_mm": round(air_d2_p95_mm, 3),
        "set_d2_mm": round(set_d2_mm, 3),
        "set_d2_p95_mm": round(set_d2_p95_mm, 3),
        "max_step_disp_mm": round(max_step_disp_mm, 2),
        "min_floor_z_mm": round(min_floor_z_mm, 2),
        "min_mouth_ratio": round(min_mouth_ratio, 4),
        "max_bag_z_min_m": round(max_bag_z_min_m, 4),
        "final_dist_tgt_m": round(final_dist_tgt_m, 4),
        "cup_bag_max_d_m": round(max(c0_bag_final, c1_bag_final), 4),
        "max_dq_rad": round(max(max_dq_L, max_dq_R), 4),
        "bin_xy": [round(float(bin_xy[0]), 3), round(float(bin_xy[1]), 3)],
        "target_xy": [round(float(target_xy[0]), 3), round(float(target_xy[1]), 3)],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="Trajectory .npz files or directories")
    p.add_argument("--out", default="", help="Optional JSON output path")
    args = p.parse_args()

    files: list[Path] = []
    for raw in args.paths:
        pt = Path(raw)
        if pt.is_dir():
            files.extend(sorted(pt.glob("*.npz")))
        elif pt.exists():
            files.append(pt)

    rows = [audit_traj(f) for f in files]
    agg = {}
    if rows:
        for k in ("air_d2_mm", "set_d2_mm", "min_mouth_ratio", "max_bag_z_min_m", "final_dist_tgt_m", "cup_bag_max_d_m"):
            agg[f"mean_{k}"] = round(float(np.mean([r[k] for r in rows])), 4)
        agg["min_floor_z_mm"] = round(float(min(r["min_floor_z_mm"] for r in rows)), 2)
        agg["all_zero_nan"] = all(r["zero_nan"] for r in rows)
    out = {"count": len(rows), "aggregate": agg, "per_traj": rows}
    txt = json.dumps(out, indent=2)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt)


if __name__ == "__main__":
    main()
