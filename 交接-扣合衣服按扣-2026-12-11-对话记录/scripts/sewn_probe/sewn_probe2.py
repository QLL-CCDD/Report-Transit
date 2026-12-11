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
ap.add_argument("--dash", type=float, default=1.0, help="test-load dashpot c (N s/m): F = F_target - c v_box")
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
res_n = int(round(sol.P ** 0.5))
spacing = 0.22 / (res_n - 1)


def pin_edges():
    idx = torch.arange(sol.P)
    i, j = idx // res_n, idx % res_n
    m = ((i == 0) | (j == 0) | (j == res_n - 1)).numpy()  # x_min edge and the two side edges; x_max edge free
    inv = sol.wp_inv_mass.numpy().copy()
    inv[:, m] = 0.0
    sol.wp_inv_mass.assign(inv)


def near_patch_strain():
    p = sol.pos_t.reshape(N, res_n, res_n, 3)
    c = res_n // 2
    w = p[:, c - 6:c + 7, c - 6:c + 7]
    ln = (w[:, 1:] - w[:, :-1]).norm(dim=-1)
    return (ln / spacing - 1.0).mean(dim=(1, 2))


def run_prog(levels, mode, ramp=1.0, hold=2.0, last_s=0.5):
    """mode 'force': known force on the box through a second sink; mode 'kin': the box is replaced by kinematically moved
    anchors (cloth-only attribution), levels are anchor displacements in m."""
    lv = torch.tensor(levels, device=dev)
    ids = torch.arange(N, device=dev)
    lvl = lv[ids % len(lv)]
    F_buf = torch.zeros(N, 3, device=dev)
    rec = {"on": False, "p": [], "v": []}
    def sink():
        if rec["on"]:
            rec["p"].append((box.data.root_pos_w - orig).clone()); rec["v"].append(box.data.root_lin_vel_w.clone())
        return (F_buf - args.dash * box.data.root_lin_vel_w)[:, None, :] if mode == "force" else F_buf[:, None, :]
    h.add_reaction_sink(box, [0], sink)
    n_steps = int(round((ramp + hold) / ctrl_dt)); n_last = int(round(last_s / ctrl_dt))
    pin_edges()
    if mode == "kin":
        st = {"t": 0.0, "A0": None}
        orig_before = P.before_step
        def kin_before(dt):
            orig_before(dt)
            if st["A0"] is None:
                st["A0"] = P.a_curr.clone()
            t0, t1 = st["t"], st["t"] + dt; st["t"] = t1
            for buf, t in ((P.a_prev, t0), (P.a_curr, t1)):
                buf.copy_(st["A0"]); buf[..., 0] += (lvl * min(1.0, t / ramp))[:, None]
        h.warp_solver if False else None
        hooks = sol.host_pre_step_hooks; hooks[hooks.index(orig_before)] = kin_before
    b0 = box_pos().clone(); c0 = sol.pos_t[:, P.idx].mean(dim=1).clone()
    keys = ("react", "bx", "cx", "resid", "offmax", "v", "strain")
    R = {k: [] for k in keys}
    for s in range(n_steps):
        t = (s + 1) * ctrl_dt
        if mode == "force":
            F_buf[:, 0] = lvl * min(1.0, t / ramp)
        rec["on"] = s >= n_steps - n_last
        env.step(zero)
        d = P.diag()
        R["react"].append(d["reaction_sent"]); R["bx"].append(box_pos() - b0); R["cx"].append(d["patch_centroid"] - c0)
        R["resid"].append(d["offset_mean"]); R["offmax"].append(d["offset_max"]); R["v"].append(box.data.root_lin_vel_w.clone())
        R["strain"].append(near_patch_strain())
    R = {k: torch.stack(v, 0) for k, v in R.items()}
    L = slice(-n_last, None)
    fin = bool(torch.isfinite(sol.pos_t).all())
    rows = []
    for li, Lv in enumerate(levels):
        m = (ids % len(lv)) == li
        row = {"level": Lv, "n_env": int(m.sum()),
               "offset_x_mm": stats(R["resid"][L][:, m, 0].mean(0) * 1e3),
               "offset_max_mm": stats(R["offmax"][L][:, m].mean(0) * 1e3),
               "patch_dx_mm": stats(R["cx"][L][:, m, 0].mean(0) * 1e3),
               "box_dx_mm": stats(R["bx"][L][:, m, 0].mean(0) * 1e3),
               "reaction_x_N": stats(R["react"][L][:, m, 0].mean(0)),
               "near_patch_x_strain": stats(R["strain"][L][:, m].mean(0)),
               "box_speed_mean_mm_s": stats(R["v"][L][:, m].norm(dim=-1).mean(0) * 1e3),
               "steadiness_dx_last_mm": stats((R["bx"][-1][m, 0] - R["bx"][-n_last][m, 0]) * 1e3)}
        if mode == "force":
            row["rel_err_reaction_vs_F"] = stats((-R["react"][L][:, m, 0].mean(0) - Lv).abs() / Lv)
        if rec["p"]:
            Pp = torch.stack(rec["p"], 0)[:, m]; Vv = torch.stack(rec["v"], 0)[:, m]
            row["jitter_pos_rms_mm"] = stats(((Pp - Pp.mean(0)) ** 2).sum(-1).mean(0).sqrt() * 1e3)
            row["jitter_vel_rms_mm_s"] = stats((Vv ** 2).sum(-1).mean(0).sqrt() * 1e3)
            row["jitter_samples"] = int(Pp.shape[0])
        rows.append(row)
    return {"mode": mode, "finite": fin, "ramp_s": ramp, "hold_s": hold, "last_s": last_s, "levels": rows}


levels = [float(x) for x in args.levels.split(",")]
if "steady" in tests:
    res["steady"] = run_prog(levels, "force"); print("STEADY", json.dumps(res["steady"]), flush=True); dump()
if "kin" in tests:
    res["kin"] = run_prog([x * 1e-3 for x in levels], "kin"); print("KIN", json.dumps(res["kin"]), flush=True); dump()
if "t6" in tests:
    for _ in range(10):
        env.step(zero)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps_t6):
        env.step(zero)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res["t6"] = {"steps": args.steps_t6, "wall_s": dt, "env_steps_per_s": N * args.steps_t6 / dt}
    print("T6", json.dumps(res["t6"]), flush=True); dump()
dump(); print("DONE", flush=True); sys.stdout.flush(); os._exit(0)
