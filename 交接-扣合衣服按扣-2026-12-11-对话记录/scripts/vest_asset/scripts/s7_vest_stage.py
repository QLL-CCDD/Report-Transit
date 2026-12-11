"""Vest staging (offline asset prep, no episode): 3D worn tube -> random pose dropped 10-20 cm (32 substeps, front-up) -> two
position-controlled probes spread hem corners then shoulder corners -> production-numerics settle -> drift over last 1 s.
Recipe after #1047 / bimanual_1046_trousers_r4 v2_stage_drop.py. python s7.py <A2R_ROOT> <out_dir>"""
import json, math, os, sys
import numpy as np, torch
A2R, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, A2R)
from a2r.benchmark.bimanual_rl.warp_cloth import WarpClothCfg, WarpClothSolver
os.makedirs(OUT, exist_ok=False)
CV = "/home/ma-user/work/qll/issue645_garment_snap/cloth_v1"
DT = 1.0 / 240.0; dev = os.environ.get("DEV", "cuda:0")
d = np.load(CV + "/reduced3d.npz"); Q = d["Q"]; F = d["T"].astype(np.int32); XC = float(d["xc"]); Y0 = 1.36
P0 = np.stack([-(Q[:, 1] - Y0), Q[:, 0] - XC, Q[:, 2] - Q[:, 2].min()], 1).astype(np.float32)
tri = F.astype(np.int64)
area = float(0.5 * np.linalg.norm(np.cross(P0[tri[:, 1]] - P0[tri[:, 0]], P0[tri[:, 2]] - P0[tri[:, 0]]), axis=1).sum())
AD = 0.18; mass = AD * area
n = int(os.environ.get("NV", 4))
rng = np.random.default_rng(645)
variants = [dict(name=f"v{i}", yaw_deg=float(rng.uniform(-12, 12)), roll_deg=float(rng.uniform(-4, 4)), pitch_deg=float(rng.uniform(-4, 4)),
                 drop_h=float(rng.uniform(0.10, 0.20)), pull_hem_m=float(rng.uniform(0.05, 0.09)), pull_sh_m=float(rng.uniform(0.04, 0.08))) for i in range(n)]
fab = dict(areal_density=AD, stretch_stiffness=3000.0, bend_stiffness=2.3e-5, mu_table=0.4, mu_self=0.5, mu_pad=1.0, mu_pad_open=1.0,
           h_self=float(os.environ.get("H_SELF", 0.001)), damping_per_s=0.7, min_pinch_gap=0.0056, pinch_engage_gap=0.0076, rest_bend_zero=True,
           n_cloth_sub=8, n_iters=2, self_collision=True, self_hash_interval=1, sc_stack_stable=True, use_cuda_graph=False, cloth_mass=mass)
def cfg_with(**o):
    kw = dict(fab); kw.update(o); return WarpClothCfg(**{k: v for k, v in kw.items() if k in WarpClothCfg.__dataclass_fields__})
# named verts (corners)
X0, Y_ = P0[:, 0], P0[:, 1]
hem = np.where(X0 > X0.max() - 0.02)[0]; shl = np.where(X0 < X0.min() + 0.03)[0]
named = dict(hem_L=int(hem[Y_[hem].argmax()]), hem_R=int(hem[Y_[hem].argmin()]), sh_L=int(shl[Y_[shl].argmax()]), sh_R=int(shl[Y_[shl].argmin()]))
print("named", named, flush=True)
def rot_mat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]); Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]); Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
cfg_drop = cfg_with(n_cloth_sub=32, n_iters=4)
s = WarpClothSolver(n, [P0] * n, F.reshape(-1), device=dev, cfg=cfg_drop, env_inst=np.arange(n), cloth_masses=[mass] * n, n_hands=2,
                    sc_ref_points=[P0] * n, rest_ref_points=[P0] * n)
X = np.zeros((n, len(P0), 3))
for i, v in enumerate(variants):
    c = P0.mean(0); R = rot_mat(*(math.radians(v[k]) for k in ("roll_deg", "pitch_deg", "yaw_deg")))
    Yp = (P0 - c) @ R.T; Yp[:, 2] += -Yp[:, 2].min() + cfg_drop.z_table + v["drop_h"]; X[i] = Yp
xt = torch.as_tensor(X, dtype=torch.float32, device=dev); s.write_state(torch.arange(n, device=dev), xt, torch.zeros_like(xt))
q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n, 4)
far = torch.cat([torch.tensor([[5.0, 5.0, 2.0]], device=dev).expand(n, 3), q], -1).contiguous(); zf = torch.zeros(n, device=dev)
def run(sol, steps, hands=None):
    prev = None
    for k in range(steps):
        if hands is None: sol.step_multi(DT, [(far, far, far, far, zf, None)] * 2)
        else:
            h0, h1, fc0, fc1 = hands(k); prev = prev or (h0, h1)
            sol.step_multi(DT, [(prev[0][0], h0[0], prev[0][1], h0[1], fc0, None), (prev[1][0], h1[0], prev[1][1], h1[1], fc1, None)]); prev = (h0, h1)
def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1); w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2], -1)
s45 = math.sqrt(0.5)
def probe(c, gap, yaw):
    qz = torch.stack([torch.cos(0.5*yaw), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(0.5*yaw)], -1)
    off = torch.stack([0.00685*torch.cos(yaw), 0.00685*torch.sin(yaw), torch.zeros_like(yaw)], -1)
    hz = torch.stack([torch.zeros_like(gap), torch.zeros_like(gap), gap/2], -1)
    q1 = qmul(qz, torch.tensor([0.0, s45, s45, 0.0], device=dev).expand(len(c), 4)); q2 = qmul(qz, torch.tensor([s45, 0.0, 0.0, -s45], device=dev).expand(len(c), 4))
    return torch.cat([c + off - hz, q1], -1), torch.cat([c + off + hz, q2], -1)
t_drop = float(os.environ.get("T_DROP", 2.5))
run(s, int(t_drop / DT)); dropped = s.pos_t.clone().cpu().numpy()
print("dropped: zmax", dropped[..., 2].max(), flush=True)
def spread(na, nb, key):
    pos = s.pos_t; cen = pos.mean(1); ia, ib = named[na], named[nb]
    ca, cb = pos[:, ia].clone(), pos[:, ib].clone()
    da = ca[:, :2] - cen[:, :2]; db = cb[:, :2] - cen[:, :2]
    da = da / da.norm(dim=-1, keepdim=True).clamp(min=1e-6); db = db / db.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ya = torch.atan2(da[:, 1], da[:, 0]); yb = torch.atan2(db[:, 1], db[:, 0])
    pull = torch.tensor([v[key] for v in variants], device=dev)
    ca[:, :2] -= 0.006 * da; cb[:, :2] -= 0.006 * db
    nC, nP, nO = int(0.3/DT), int(1.0/DT), int(0.3/DT); fc = torch.full((n,), 20.0, device=dev); fz = torch.zeros(n, device=dev)
    def hands(k):
        if k < nC: g = 0.03 - (0.03-0.0056)*k/nC; t = 0.0; f = fc
        elif k < nC+nP: g = 0.0056; t = (k-nC)/nP; f = fc
        else: g = 0.0056 + 0.006*(k-nC-nP)/nO; t = 1.0; f = fz
        gg = torch.full((n,), g, device=dev); a_ = ca.clone(); b_ = cb.clone()
        a_[:, :2] += (t*pull)[:, None]*da; b_[:, :2] += (t*pull)[:, None]*db
        a_[:, 2] = ca[:, 2] + 0.01*math.sin(math.pi*t); b_[:, 2] = cb[:, 2] + 0.01*math.sin(math.pi*t)
        return probe(a_, gg, ya+math.pi), probe(b_, gg, yb+math.pi), f, f
    run(s, nC+nP+nO, hands=hands)
    def away(k):
        gg = torch.full((n,), 0.012, device=dev); a_ = ca.clone(); b_ = cb.clone()
        a_[:, :2] += pull[:, None]*da + 0.05*da*min(1.0, k/60); b_[:, :2] += pull[:, None]*db + 0.05*db*min(1.0, k/60)
        a_[:, 2] = ca[:, 2] + 0.15*max(0.0, (k-60)/60); b_[:, 2] = cb[:, 2] + 0.15*max(0.0, (k-60)/60)
        return probe(a_, gg, ya+math.pi), probe(b_, gg, yb+math.pi), fz, fz
    run(s, 120, hands=away)
spread("hem_L", "hem_R", "pull_hem_m"); print("spread hem done", s.pos_t[..., 2].max().item(), flush=True)
spread("sh_L", "sh_R", "pull_sh_m"); print("spread shoulder done", s.pos_t[..., 2].max().item(), flush=True)
run(s, int(1.0/DT)); staged = s.pos_t.clone().cpu().numpy()
# production-numerics resettle (8 sub, 2 iters), fresh solver
cfg_p = cfg_with(); T_s = float(os.environ.get("T_SET", 6.0))
s2 = WarpClothSolver(n, [P0] * n, F.reshape(-1), device=dev, cfg=cfg_p, env_inst=np.arange(n), cloth_masses=[mass] * n, n_hands=2, sc_ref_points=[P0] * n, rest_ref_points=[P0] * n)
x = torch.as_tensor(staged, device=dev); s2.write_state(torch.arange(n, device=dev), x, torch.zeros_like(x))
nsteps = int(T_s / DT); mark = nsteps - int(1.0 / DT); snap = None
for k in range(nsteps):
    s2.step_multi(DT, [(far, far, far, far, zf, None)] * 2)
    if k == mark: snap = s2.pos_t.clone()
final = s2.pos_t.clone(); disp = (final - snap).norm(dim=-1)
rep = {v["name"]: dict(v, z_extent=float(final[i, :, 2].max() - final[i, :, 2].min()), drift_last1s_max_m=float(disp[i].max()), drift_last1s_p95_m=float(torch.quantile(disp[i], 0.95)),
       speed_max=float(s2.vel_t[i].norm(dim=-1).max()), nan=bool(torch.isnan(final[i]).any())) for i, v in enumerate(variants)}
np.savez_compressed(OUT + "/settled.npz", P0=P0, T=F, Q=Q, xc=XC, area=area, mass=mass, dropped=dropped, staged=staged, final=final.cpu().numpy(), snap=snap.cpu().numpy())
json.dump(dict(fab=fab, variants=rep, named=named), open(OUT + "/report.json", "w"), indent=1)
print(json.dumps({k: (round(r["z_extent"], 4), round(r["drift_last1s_max_m"], 5), round(r["drift_last1s_p95_m"], 5)) for k, r in rep.items()}))
print("DONE")
