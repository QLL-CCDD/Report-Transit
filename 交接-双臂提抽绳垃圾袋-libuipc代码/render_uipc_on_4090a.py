#!/usr/bin/env python3
"""Render native libuipc Dual-PiPER X true-drawstring trash bag trajectories in IsaacLab HD RTX on 4090a."""
from __future__ import annotations

import argparse
import json
import lzma
import os
import pickle
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

# NumPy 2.x -> 1.x compatibility shim for .npz created on Python 3.12 / numpy 2.x
if not hasattr(np, "_core"):
    import numpy.core as _nc
    sys.modules["numpy._core"] = _nc
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core._multiarray_umath"] = np.core._multiarray_umath


def extract_tet_surface_faces(tets: np.ndarray) -> np.ndarray:
    """Extract outward-oriented boundary triangles of a 3D tetrahedral mesh."""
    tets = np.asarray(tets, dtype=np.int32).reshape(-1, 4)
    face_count: Counter[tuple[int, int, int]] = Counter()
    face_orient: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    local_tris = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
    for tet in tets:
        for a, b, c in local_tris:
            tri = (int(tet[a]), int(tet[b]), int(tet[c]))
            key = tuple(sorted(tri))
            face_count[key] += 1
            face_orient[key] = tri
    surf = [face_orient[k] for k, cnt in face_count.items() if cnt == 1]
    return np.array(surf, dtype=np.int32)


def compute_vertex_normals(pts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = pts[faces[:, 0]]
    v1 = pts[faces[:, 1]]
    v2 = pts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn /= np.maximum(norms, 1e-8)
    return vn


def make_mat(stage, path: str, rgb: tuple[float, float, float], roughness: float = 0.55, metallic: float = 0.0, opacity: float = 1.0,
             clearcoat: float = 0.0, clearcoat_roughness: float = 0.01):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if clearcoat > 0.0:
        sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def define_mesh(stage, path: str, pts: np.ndarray, faces: np.ndarray, mat, double_sided: bool = True):
    from pxr import UsdGeom, UsdShade, Vt

    pts_f = np.ascontiguousarray(pts, dtype=np.float32)
    faces_i = np.ascontiguousarray(faces, dtype=np.int32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts_f))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(compute_vertex_normals(pts_f, faces_i)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces_i))
    mesh.CreateFaceVertexIndicesAttr(faces_i.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(bool(double_sided))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def update_mesh(mesh, pts: np.ndarray, faces: np.ndarray):
    from pxr import Vt

    pts_f = np.ascontiguousarray(pts, dtype=np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts_f))
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(compute_vertex_normals(pts_f, faces)))


def make_box_mesh(hx: float, hy: float, hz: float, center: tuple[float, float, float]):
    cx, cy, cz = center
    v = np.array([
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
    ], dtype=np.float32)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    return v, f


def main() -> int:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description="Render libuipc Dual-PiPER X drawstring bag trajectories in IsaacLab HD RTX")
    p.add_argument("--traj", required=True, help="Path to .npz trajectory (or comma-separated list)")
    p.add_argument("--spec", default="cloth/bimanual_lift_drawstring_trash_bag")
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--slow", type=float, default=0.75)
    p.add_argument("--crf", type=int, default=17)
    p.add_argument("--spp", type=int, default=24)
    p.add_argument("--label", default="libuipc True-Cord Drawstring Bag")
    p.add_argument("--bag-look", choices=["cloth", "plastic"], default="cloth",
                   help="cloth = original blue fabric look; plastic = gray glossy PE trash-bag film + white ties")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    app = AppLauncher(args).app  # noqa: F841
    rc = 1
    try:
        import carb
        import omni.usd
        import torch
        from pxr import Gf, UsdGeom
        from a2r.benchmark.bimanual_rl.factory.render_videos import (
            compose_three_view_frame,
            encode_frames_h264,
            make_contact_strip,
            verify_camera_rgb_std,
        )
        from a2r.benchmark.bimanual_rl.factory.spec_env import BimanualSpecEnv, make_bimanual_cfg

        # Enable RTX PathTracing (24 spp + OptiX denoiser) for photorealistic transparent LDPE + crisp cords!
        try:
            settings = carb.settings.get_settings()
            settings.set("/rtx/rendermode", "PathTracing")
            settings.set("/rtx/pathtracing/spp", int(args.spp))
            settings.set("/rtx/pathtracing/totalSpp", int(args.spp))
            settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
            settings.set("/rtx/pathtracing/maxBounces", 4)
        except Exception as e:
            print(f"[warn] pathtracing setting skipped: {e}", flush=True)

        cfg = make_bimanual_cfg(args.spec)
        cfg.split = "train"
        cfg.scene.num_envs = 1
        cfg.keep_visuals = True
        cfg.enable_render_cameras = True
        cfg.render_width = int(args.width)
        cfg.render_height = int(args.height)
        cfg.scene.env_spacing = 4.0
        env = BimanualSpecEnv(cfg, render_mode="rgb_array")
        env.reset()

        stage = omni.usd.get_context().get_stage()
        # Hide original a2r task objects cleanly (both USD invisible AND move rigid bodies below floor z=-10!)
        for prim in stage.Traverse():
            pp = str(prim.GetPath())
            if any(k in pp for k in ("/World/Cloths", "/bin", "/trash_", "/target_zone")) and "LeftArm" not in pp and "RightArm" not in pp:
                try:
                    UsdGeom.Imageable(prim).MakeInvisible()
                except Exception:
                    pass
        for name, obj in getattr(env, "rigid_objects", {}).items():
            try:
                p0 = obj.data.root_state_w[:, :7].clone()
                p0[:, 2] = -10.0
                obj.write_root_pose_to_sim(p0)
            except Exception:
                pass
        for name, slot in getattr(env, "slots", {}).items():
            try:
                for asset in getattr(slot, "assets", []):
                    p0 = asset.data.root_state_w[:, :7].clone()
                    p0[:, 2] = -10.0
                    asset.write_root_pose_to_sim(p0)
            except Exception:
                pass

        # Map exact joint indices by name for left_arm & right_arm (bulletproof against joint ordering!)
        l_jnames = list(env.left_arm.joint_names)
        r_jnames = list(env.right_arm.joint_names)
        l_arm_idx = [l_jnames.index(f"joint{i}") for i in range(1, 7)]
        r_arm_idx = [r_jnames.index(f"joint{i}") for i in range(1, 7)]
        l_g1, l_g2 = l_jnames.index("gripper_joint1"), l_jnames.index("gripper_joint2")
        r_g1, r_g2 = r_jnames.index("gripper_joint1"), r_jnames.index("gripper_joint2")

        # Create crisp PBR materials for our libuipc meshes
        if args.bag_look == "plastic":
            # Gray polyethylene trash-bag film: opaque mid-gray, low roughness + clearcoat sheen (crinkly specular highlights)
            mat_shell = make_mat(stage, "/World/UipcMat/BagShell", (0.235, 0.24, 0.25), roughness=0.28, opacity=1.0,
                                 clearcoat=0.55, clearcoat_roughness=0.10)
            mat_cord_a = make_mat(stage, "/World/UipcMat/CordA", (0.86, 0.86, 0.84), roughness=0.32)
            mat_cord_b = make_mat(stage, "/World/UipcMat/CordB", (0.86, 0.86, 0.84), roughness=0.32)
            # Darker slate bin so the gray bag reads clearly against it
            mat_bin = make_mat(stage, "/World/UipcMat/Bin", (0.055, 0.075, 0.10), roughness=0.50, metallic=0.05)
        else:
            mat_shell = make_mat(stage, "/World/UipcMat/BagShell", (0.20, 0.44, 0.72), roughness=0.42, opacity=0.78)
            mat_cord_a = make_mat(stage, "/World/UipcMat/CordA", (0.98, 0.40, 0.06), roughness=0.38)
            mat_cord_b = make_mat(stage, "/World/UipcMat/CordB", (0.92, 0.18, 0.10), roughness=0.38)
            mat_bin = make_mat(stage, "/World/UipcMat/Bin", (0.22, 0.25, 0.30), roughness=0.55, metallic=0.10)
        mat_cup0 = make_mat(stage, "/World/UipcMat/Cup0", (0.92, 0.72, 0.14), roughness=0.45)
        mat_cup1 = make_mat(stage, "/World/UipcMat/Cup1", (0.10, 0.68, 0.64), roughness=0.45)
        mat_mat = make_mat(stage, "/World/UipcMat/TargetMat", (0.16, 0.58, 0.38), roughness=0.75)

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        traj_paths = [Path(s.strip()) for s in args.traj.split(",") if s.strip()]
        reports = []

        for ti, tp in enumerate(traj_paths):
            if tp.suffix == ".xz":
                d = pickle.loads(lzma.decompress(tp.read_bytes()))
                fem_pos = (d["fem_q"].astype(np.float32) / 10000.0) + d["fem_origin"].astype(np.float32)
                orig_stride = int(d.get("orig_stride", 1))
            else:
                d = np.load(tp, allow_pickle=True)
                fem_pos = d["fem_pos"].astype(np.float32)
                orig_stride = 1
            abd_xform = d["abd_xform"].astype(np.float32)   # (T, 7, 4, 4)
            q_L = d["q_L"].astype(np.float32)               # (T, 6)
            w_L = d["w_L"].astype(np.float32)               # (T,)
            q_R = d["q_R"].astype(np.float32)               # (T, 6)
            w_R = d["w_R"].astype(np.float32)               # (T,)
            shell_f = d["shell_f"].astype(np.int32)
            cord_a_f = extract_tet_surface_faces(d["cord_a_t"])
            cord_b_f = extract_tet_surface_faces(d["cord_b_t"])
            bin_v = d["bin_v"].astype(np.float32)
            bin_f = d["bin_f"].astype(np.int32)
            cup_v = d["cup_v"].astype(np.float32)
            cup_f = d["cup_f"].astype(np.int32)
            target_xy = d["target_xy"].astype(np.float32)
            T = len(fem_pos)

            root = f"/World/UipcVis_{ti}"
            m_shell = define_mesh(stage, f"{root}/bag_shell", fem_pos[0, :1201], shell_f, mat_shell)
            m_ca = define_mesh(stage, f"{root}/cord_a", fem_pos[0, 1201:1642], cord_a_f, mat_cord_a, double_sided=False)
            m_cb = define_mesh(stage, f"{root}/cord_b", fem_pos[0, 1642:2083], cord_b_f, mat_cord_b, double_sided=False)
            m_bin = define_mesh(stage, f"{root}/trash_bin", bin_v, bin_f, mat_bin, double_sided=False)
            c0_v0 = cup_v @ abd_xform[0, 1, :3, :3].T + abd_xform[0, 1, :3, 3]
            c1_v0 = cup_v @ abd_xform[0, 2, :3, :3].T + abd_xform[0, 2, :3, 3]
            m_c0 = define_mesh(stage, f"{root}/cup_0", c0_v0, cup_f, mat_cup0, double_sided=False)
            m_c1 = define_mesh(stage, f"{root}/cup_1", c1_v0, cup_f, mat_cup1, double_sided=False)
            mat_v, mat_f = make_box_mesh(0.11, 0.11, 0.0015, (float(target_xy[0]), float(target_xy[1]), 0.0015))
            m_tgt = define_mesh(stage, f"{root}/target_mat", mat_v, mat_f, mat_mat, double_sided=False)

            dev = env.device
            sample_idx = sorted(set(range(0, T, max(1, int(args.stride)))) | {T - 1})
            frames_by_cam = []
            sampled_meta = []
            comp_frames = []
            dual_frames = []

            for ki, t in enumerate(sample_idx):
                # Set exact Dual PiPER X joints (6 arm + 2 mimic gripper joints!)
                jtL = env.left_arm.data.default_joint_pos.clone()
                jtR = env.right_arm.data.default_joint_pos.clone()
                for ji, idx_j in enumerate(l_arm_idx):
                    jtL[0, idx_j] = float(q_L[t, ji])
                jtL[0, l_g1] = float(0.5 * w_L[t])
                jtL[0, l_g2] = float(-0.5 * w_L[t])
                for ji, idx_j in enumerate(r_arm_idx):
                    jtR[0, idx_j] = float(q_R[t, ji])
                jtR[0, r_g1] = float(0.5 * w_R[t])
                jtR[0, r_g2] = float(-0.5 * w_R[t])
                zvL = torch.zeros_like(jtL)
                zvR = torch.zeros_like(jtR)
                env.left_arm.write_joint_state_to_sim(jtL, zvL)
                env.right_arm.write_joint_state_to_sim(jtR, zvR)

                # Update deformed libuipc meshes (shell + dual 3D tet cords + dynamic rigid cups)
                update_mesh(m_shell, fem_pos[t, :1201], shell_f)
                update_mesh(m_ca, fem_pos[t, 1201:1642], cord_a_f)
                update_mesh(m_cb, fem_pos[t, 1642:2083], cord_b_f)
                c0_vt = cup_v @ abd_xform[t, 1, :3, :3].T + abd_xform[t, 1, :3, 3]
                c1_vt = cup_v @ abd_xform[t, 2, :3, :3].T + abd_xform[t, 2, :3, 3]
                update_mesh(m_c0, c0_vt, cup_f)
                update_mesh(m_c1, c1_vt, cup_f)

                env.sim.forward()
                for _ in range(6 if ki == 0 else 2):
                    env.sim.render()
                views = env.render_all_views(env_id=0)
                frames_by_cam.append(views)
                sampled_meta.append({"step": int(t), "t_s": t / 30.0, "phase": ""})

                # 2-view crisp HD side-by-side (main + overhead -> 1920x720!)
                if "main" in views and "overhead" in views:
                    dual_frames.append(np.concatenate([views["main"], views["overhead"]], axis=1))
                comp = compose_three_view_frame(
                    views,
                    title=f"Dual-PiPER X · {args.label} · {tp.stem}",
                    subtitle=f"Native GPU libuipc (1201v shell + 2x441v 3D tet cords + ABD cups) · RTX PathTracing {args.spp} spp",
                    footer=f"step {t}/{T-1} · t = {t/30.0:.2f} s",
                    outcome="success",
                )
                comp_frames.append(comp)

            # Hide this trajectory's meshes before next one
            for m in (m_shell, m_ca, m_cb, m_bin, m_c0, m_c1, m_tgt):
                UsdGeom.Imageable(m.GetPrim()).MakeInvisible()

            std_info = verify_camera_rgb_std(frames_by_cam)
            fps = max(1.0, 30.0 * float(args.slow) / max(1, int(args.stride) * orig_stride))
            mp4_3v = encode_frames_h264(comp_frames, out_dir / f"{tp.stem}_3view.mp4", fps=fps, crf=args.crf)
            mp4_2v = None
            if dual_frames:
                mp4_2v = encode_frames_h264(dual_frames, out_dir / f"{tp.stem}_hd2view.mp4", fps=fps, crf=args.crf)
            strip = make_contact_strip(
                frames_by_cam,
                sampled_meta,
                out_dir / f"strip_{tp.stem}.png",
                title=f"Dual-PiPER X · {args.label} · {tp.stem}",
                outcome="success",
            )
            reports.append({
                "name": tp.stem,
                "frames": len(comp_frames),
                "mp4_3view": str(mp4_3v),
                "mp4_hd2view": str(mp4_2v) if mp4_2v else None,
                "contact_strip": str(strip),
                **std_info,
            })

        rep = {"videos": reports, "non_black_ok": all(r["non_black_ok"] for r in reports)}
        (out_dir / "render_report.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2), flush=True)
        rc = 0 if rep["non_black_ok"] else 1
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
