"""64-env zero-action 2 s settle of the vest asset through BimanualSpecEnv (static test only). python s8.py <spec.yaml> <out_dir> [num_envs]"""
import argparse, json, os, sys
import numpy as np
spec, out = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 64
os.makedirs(out, exist_ok=False)
from a2r.benchmark.bimanual_rl.harness import run as R
app = R._start_app("cuda:0")
import torch
from a2r.benchmark.bimanual_rl import harness as H
env = H.make_env(spec, N, seed=0, nominal=True, device="cuda:0")
valid = H.reset_home(env, 0, settle_steps=20)
ch = env.cloth_handler; sol = ch.warp_solver
pos = lambda: sol.pos_t.detach().cpu().numpy().copy()
p_start = pos(); dt = float(env.cfg.sim.dt); print("sim dt", dt, "decimation", env.cfg.decimation, "valid", int(valid.sum()), "/", N, flush=True)
n_total = int(round(2.0 / dt)); n_last = int(round(1.0 / dt))
env.physics_step(n_total - n_last); p_mid = pos(); env.physics_step(n_last); p_end = pos()
vel = sol.vel_t.detach().cpu().numpy()
vg = json.load(open("/root/contact_rl/factory/bimanual_645_vest_r1/train/vest_r1.flat_v5/vertex_groups.json"))
front = np.zeros(p_end.shape[1], bool); front[vg["layer_front"]] = True
d = np.load("/root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/a100_pull/stage_s7a/settled.npz"); T = d["T"].astype(np.int64); P0 = d["P0"]
bk = np.all(~front[T], axis=1); bf = T[bk]; fr_idx = np.where(front)[0]
from scipy.spatial import cKDTree
def layer_inv(X):
    kd = cKDTree(X[bf][:, :, :2].mean(1)); g = []
    for v in fr_idx:
        q = X[v]
        for ci in kd.query(q[:2], k=8)[1]:
            a, b, c = X[bf[ci]]; Tm = np.array([[b[0]-a[0], c[0]-a[0]], [b[1]-a[1], c[1]-a[1]]])
            if abs(np.linalg.det(Tm)) < 1e-12: continue
            l = np.linalg.solve(Tm, q[:2]-a[:2])
            if l.min() >= -1e-6 and l.sum() <= 1+1e-6: g.append(q[2]-(a[2]+l[0]*(b[2]-a[2])+l[1]*(c[2]-a[2]))); break
    g = np.array(g); return len(g), int((g < 0).sum()), float(np.percentile(g, 5)*1e3)
e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u = np.unique(e, axis=0)
L0 = np.linalg.norm(P0[u[:, 0]] - P0[u[:, 1]], axis=1)
rows = []
ztab = 0.0008
origins = env.scene.env_origins.cpu().numpy()
for i in range(N):
    X = p_end[i].astype(float); XL = X - origins[i] if False else X
    drift = np.linalg.norm(p_end[i] - p_mid[i], axis=1); disp0 = np.linalg.norm(p_end[i] - p_start[i], axis=1)
    r = np.linalg.norm(X[u[:, 0]] - X[u[:, 1]], axis=1) / L0 - 1
    n_over, n_inv, gap5 = layer_inv(X)
    # base keepout: arm bases at (0, +-0.28), r 0.15 (env-local frame assumed)
    dl = np.linalg.norm(X[:, :2] - np.array([0.0, 0.28]), axis=1).min(); dr = np.linalg.norm(X[:, :2] - np.array([0.0, -0.28]), axis=1).min()
    rows.append(dict(env=i, drift_last1s_max_mm=float(drift.max()*1e3), drift_last1s_p95_mm=float(np.percentile(drift, 95)*1e3), disp_from_start_max_mm=float(disp0.max()*1e3),
        speed_max=float(np.linalg.norm(vel[i], axis=1).max()), z_min_minus_table_mm=float((X[:, 2].min() - ztab)*1e3), z_max_cm=float(X[:, 2].max()*100),
        strain_rms=float(np.sqrt((r**2).mean())), layer_over=n_over, layer_inverted=n_inv, layer_gap_p5_mm=gap5, min_dist_to_base_L=float(dl), min_dist_to_base_R=float(dr),
        snap_L=[float(x) for x in X[json.load(open("/root/contact_rl/factory/bimanual_645_vest_r1/train/vest_r1.flat_v5/named.json"))["snap_L"]]],
        snap_R=[float(x) for x in X[json.load(open("/root/contact_rl/factory/bimanual_645_vest_r1/train/vest_r1.flat_v5/named.json"))["snap_R"]]],
        nan=bool(np.isnan(X).any())))
json.dump(rows, open(out + "/rows.json", "w"), indent=1)
np.savez_compressed(out + "/cloth.npz", start=p_start, mid=p_mid, end=p_end, origins=origins)
agg = lambda k: (float(np.min([r[k] for r in rows])), float(np.median([r[k] for r in rows])), float(np.max([r[k] for r in rows])))
print("SUMMARY", json.dumps({k: agg(k) for k in ("drift_last1s_max_mm", "drift_last1s_p95_mm", "disp_from_start_max_mm", "speed_max", "z_min_minus_table_mm", "z_max_cm", "strain_rms", "layer_inverted", "layer_gap_p5_mm", "min_dist_to_base_L", "min_dist_to_base_R")}))
print("snap_L env0", rows[0]["snap_L"], "snap_R env0", rows[0]["snap_R"])
print("DONE"); sys.stdout.flush(); os._exit(0)
