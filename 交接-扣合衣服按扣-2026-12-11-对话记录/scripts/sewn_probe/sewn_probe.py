"""Sewn-rigid probe: zero-action drift, pull dose-response, reaction consistency, saturation, throughput (test-only)."""
import argparse, ast, json, os, pathlib, sys, time


def start_app(device):
    from isaaclab.app import AppLauncher
    launch = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(launch)
    a = launch.parse_args([])
    a.headless = True
    a.enable_cameras = False
    a.device = device
    a.experience = a.experience or "isaaclab.python.headless.kit"
    try:
        from a2r.benchmark.contact_rl.factory import app_env
        app_env.apply(a)
    except Exception:
        pass
    return AppLauncher(a).app


ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True)
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--tests", default="t1,pull")
ap.add_argument("--out", required=True)
ap.add_argument("--set", action="append", default=[])
ap.add_argument("--levels", default="0.5,1,2,3,4,5")
ap.add_argument("--steps_t6", type=int, default=100)
ap.add_argument("--device", default="cuda:0")
args = ap.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=False)
app = start_app(args.device)

import numpy as np
import torch
from a2r.benchmark.bimanual_rl.factory import authoring
authoring.enforce = lambda *a, **k: None  # test-only specs skip the authoring checks
from a2r.benchmark.bimanual_rl import harness as H

ov = {}
for kv in args.set:
    k, v = kv.split("=", 1)
    ov[k] = ast.literal_eval(v)
N = args.num_envs
env = H.make_env(args.spec, N, seed=0, nominal=True, device=args.device, **ov)
H.reset_home(env, 0, settle_steps=20)
dev = env.device
ctrl_dt = float(env.cfg.sim.dt) * int(env.cfg.decimation)
h = env.cloth_handler
sol = h.warp_solver
plug = next((i for i in env.implementations if i.name == "sewn_rigid"), None)
P = plug.patches[0] if plug else None
box = env.slots["sewn_box"].asset
orig = env.scene.env_origins
zero = torch.zeros(N, 14, device=dev)
res = {"spec": args.spec, "num_envs": N, "sim_dt": float(env.cfg.sim.dt), "decimation": int(env.cfg.decimation),
       "ctrl_dt": ctrl_dt, "P": int(sol.P), "n_cloth_sub": sol.cfg.n_cloth_sub, "n_iters": sol.cfg.n_iters,
       "K": None if P is None else P.K, "alpha": None if P is None else P.alpha,
       "cap_n": None if P is None else P.cap_n, "cap_v": None if P is None else P.cap_v}
print("CONFIG", json.dumps(res), flush=True)


def box_pos():
    return box.data.root_pos_w - orig


def dump():
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))


def stats(x):
    x = x.detach().float().cpu().numpy()
    return {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max())}


tests = args.tests.split(",")

if "t1" in tests:
    n_steps = int(round(2.0 / ctrl_dt))
    b0, c0 = box_pos().clone(), sol.pos_t[:, P.idx].mean(dim=1).clone() if P else None
    traj = []
    rel = []; ab = []; offm = []; reac = []; zmin_b = []; zmin_c = []; vmax = []; fin = True
    for _ in range(n_steps):
        env.step(zero)
        b = box_pos()
        ab.append((b - b0).norm(dim=-1))
        zmin_b.append(b[:, 2] - 0.003)
        zmin_c.append(sol.pos_t[..., 2].amin(dim=1))
        vmax.append(box.data.root_lin_vel_w.norm(dim=-1))
        fin = fin and bool(torch.isfinite(sol.pos_t).all()) and bool(torch.isfinite(b).all())
        if P:
            d = P.diag()
            if len(traj) < 12:
                traj.append({"b": b[0].tolist(), "v": box.data.root_lin_vel_w[0].tolist(), "q": box.data.root_quat_w[0].tolist(),
                             "w": box.data.root_ang_vel_w[0].tolist(), "fr": d["reaction_raw"][0].tolist(),
                             "tq": d["torque_couple"][0].tolist(), "off": d["offset_mean"][0].tolist()})
            rel.append(((b - b0) - (d["patch_centroid"] - c0)).norm(dim=-1))
            offm.append(d["offset_max"]); reac.append(d["reaction_sent"].norm(dim=-1))
    T = lambda L: torch.stack(L, 0)
    res["t1"] = {"steps": n_steps, "finite": fin,
                 "box_abs_drift_mm_max_over_t": stats(T(ab).amax(0) * 1e3),
                 "box_z_above_table_min_mm": float(T(zmin_b).min()) * 1e3,
                 "cloth_min_z_mm": float(T(zmin_c).min()) * 1e3,
                 "box_speed_max_mm_s": float(T(vmax).max()) * 1e3}
    if P:
        res["t1"].update({"box_vs_patch_drift_mm_max_over_t": stats(T(rel).amax(0) * 1e3),
                          "anchor_offset_max_mm": float(T(offm).max()) * 1e3,
                          "reaction_max_N": float(T(reac).max())})
    res["t1"]["traj_env0"] = traj if P else None
    print("T1", json.dumps(res["t1"]), flush=True); dump()

if "pull" in tests:
    levels = torch.tensor([float(x) for x in args.levels.split(",")], device=dev)
    res_n = int(sol.cfg.__dict__.get("n_cloth_sub", 8))
    # test-only: pin the cloth edge x_min (inv_mass 0 for these vertices, instance rows), and push the box with a known
    # force through the same sink path (the sinks on one body are summed).
    n_side = int(round(sol.P ** 0.5))
    inv = sol.wp_inv_mass.numpy().copy()
    inv[:, :n_side] = 0.0
    sol.wp_inv_mass.assign(inv)
    F_buf = torch.zeros(N, 3, device=dev)
    h.add_reaction_sink(box, [0], lambda: F_buf[:, None, :])
    ids = torch.arange(N, device=dev)
    lateral = (ids % 2 == 0)
    lvl_idx = (ids // 2) % len(levels)
    F_lvl = levels[lvl_idx]
    direction = torch.zeros(N, 3, device=dev)
    direction[lateral, 0] = 1.0     # even envs: pull the box along +x (away from the pinned edge)
    direction[~lateral, 2] = -1.0   # odd envs: push the box down into the table / cloth
    ramp = 0.5
    n_steps = int(round(2.0 / ctrl_dt))
    b0 = box_pos().clone(); c0 = sol.pos_t[:, P.idx].mean(dim=1).clone()
    m_box = float(box.root_physx_view.get_masses()[0].sum())
    rec = {k: [] for k in ("react", "fext", "bx", "cx", "resid", "offmax", "vx", "tau", "pmax")}
    fin = True
    for s in range(n_steps):
        t = (s + 1) * ctrl_dt
        F_buf[:] = direction * (F_lvl * min(1.0, t / ramp))[:, None]
        env.step(zero)
        d = P.diag()
        rec["react"].append(d["reaction_sent"]); rec["fext"].append(F_buf.clone())
        rec["bx"].append(box_pos() - b0); rec["cx"].append(d["patch_centroid"] - c0)
        rec["resid"].append(d["offset_mean"]); rec["offmax"].append(d["offset_max"])
        rec["vx"].append(box.data.root_lin_vel_w.clone()); rec["tau"].append(d["torque_couple"])
        rec["pmax"].append((sol.pos_t - 0).abs().amax(dim=(1, 2)))
        fin = fin and bool(torch.isfinite(sol.pos_t).all()) and bool(torch.isfinite(box.data.root_pos_w).all())
    R = {k: torch.stack(v, 0) for k, v in rec.items()}
    last = slice(-10, None)
    out_levels = []
    for li, Fv in enumerate(levels.tolist()):
        msk = lateral & (lvl_idx == li)
        if not msk.any():
            continue
        react_x = R["react"][last][:, msk, 0].mean(0)
        row = {"F_N": Fv, "n_env": int(msk.sum()),
               "box_dx_mm": stats(R["bx"][last][:, msk, 0].mean(0) * 1e3),
               "patch_dx_mm": stats(R["cx"][last][:, msk, 0].mean(0) * 1e3),
               "anchor_offset_x_mm": stats(R["resid"][last][:, msk, 0].mean(0) * 1e3),
               "anchor_offset_max_mm": stats(R["offmax"][last][:, msk].mean(0) * 1e3),
               "reaction_x_N": stats(react_x),
               "rel_err_reaction_vs_F": stats((-react_x - Fv).abs() / Fv),
               "torque_neglected_Nm": stats(R["tau"][last][:, msk].norm(dim=-1).mean(0)),
               "box_speed_end_mm_s": stats(R["vx"][-1][msk].norm(dim=-1) * 1e3),
               "net_force_x_end_N": stats(R["react"][last][:, msk, 0].mean(0) + R["fext"][last][:, msk, 0].mean(0))}
        # impulse check: m * dv(box, PhysX) vs integral of (known push + sink reaction) over the run
        dv = R["vx"][-1][msk, 0] - 0.0
        imp = ((R["react"][:, msk, 0] + R["fext"][:, msk, 0]).sum(0) * ctrl_dt)
        row["impulse_check"] = {"m_dv_Ns": stats(m_box * dv), "int_net_force_Ns": stats(imp),
                                "int_Fext_Ns": float((R["fext"][:, msk, 0].sum(0) * ctrl_dt).mean())}
        out_levels.append(row)
    down = []
    for li, Fv in enumerate(levels.tolist()):
        msk = (~lateral) & (lvl_idx == li)
        if not msk.any():
            continue
        down.append({"F_N": Fv, "n_env": int(msk.sum()),
                     "reaction_z_N": stats(R["react"][last][:, msk, 2].mean(0)),
                     "reaction_norm_max_N": float(R["react"][:, msk].norm(dim=-1).max()),
                     "box_dz_mm": stats(R["bx"][last][:, msk, 2].mean(0) * 1e3),
                     "box_lateral_mm": stats(R["bx"][last][:, msk, :2].norm(dim=-1).mean(0) * 1e3)})
    res["pull"] = {"m_box_kg": m_box, "steps": n_steps, "finite": fin, "levels": out_levels, "push_down": down,
                   "reaction_norm_max_N": float(R["react"].norm(dim=-1).max()),
                   "cloth_abs_pos_max_m": float(R["pmax"].max()),
                   "box_speed_max_m_s": float(R["vx"].norm(dim=-1).max())}
    print("PULL", json.dumps(res["pull"]), flush=True); dump()

if "t6" in tests:
    for _ in range(10):
        env.step(zero)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps_t6):
        env.step(zero)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res["t6"] = {"steps": args.steps_t6, "wall_s": dt, "env_steps_per_s": N * args.steps_t6 / dt,
                 "gpu_mem_alloc_gb": torch.cuda.max_memory_allocated() / 2**30}
    print("T6", json.dumps(res["t6"]), flush=True); dump()

dump()
print("DONE", flush=True)
sys.stdout.flush(); os._exit(0)
