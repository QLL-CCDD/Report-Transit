"""Offline asset-preparation settle: reduced 3D vest tube (rest shape) pressed flat on the table with Warp XPBD (not part of an episode)."""
import sys, os, json, math, numpy as np, torch
sys.path.insert(0, "/root/autodl-tmp/qll/issue645_garment_snap/a2r_main")
from a2r.benchmark.bimanual_rl.warp_cloth import WarpClothSolver, WarpClothCfg
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=False)
CV = "/root/autodl-tmp/qll/issue645_garment_snap/cloth_v1"
d = np.load(CV + "/reduced3d.npz"); Q = d["Q"]; T = d["T"].astype(np.int32); XC = float(d["xc"])
Y0 = 1.36; z0 = 0.0008
# lay tube front-up: table X = -(y-Y0) (neck toward robot), Y = x-XC, Z = z - zmin + z0
P0 = np.stack([-(Q[:, 1] - Y0), Q[:, 0] - XC, Q[:, 2] - Q[:, 2].min() + z0], 1).astype(np.float32)
p0, p1, p2 = P0[T[:, 0]], P0[T[:, 1]], P0[T[:, 2]]
area = float(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum())
AD = 0.18; mass = AD * area
print("area", area, "mass", mass, "bbox", P0.min(0), P0.max(0), flush=True)
dev = os.environ.get("DEV","cuda:0")
def mk(mu_table, mu_self, ncs=8, air=0.98, vel=0.95):
    return WarpClothCfg(cloth_mass=mass, stretch_stiffness=3000.0, bend_stiffness=5.0e-6, rest_bend_zero=True, n_cloth_sub=ncs, n_iters=4,
        air_drag=air, vel_damp=vel, z_table=0.0008, mu_table=mu_table, mu_self=mu_self, self_collision=True, h_self=0.0016,
        r_broad=0.015, rest_min_dist=0.021, self_hash_interval=1, use_cuda_graph=False)
solver = WarpClothSolver(1, P0, T.reshape(-1), device=dev, cfg=mk(float(os.environ.get("PRESS_MU",0.0)), float(os.environ.get("PRESS_MUS",0.0))))
pos = torch.as_tensor(P0, device=dev)[None].contiguous()
solver.write_state(torch.zeros(1, dtype=torch.long, device=dev), pos, torch.zeros_like(pos))
fp = torch.tensor([[0.8, 0.8, 0.5, 1.0, 0.0, 0.0, 0.0]], device=dev); fp2 = torch.tensor([[0.8, 0.9, 0.5, 1.0, 0.0, 0.0, 0.0]], device=dev)
zf = torch.zeros(1, device=dev); dt = 1.0 / 240.0
N_PRESS = int(os.environ.get("N_PRESS", 1200)); N_HOLD = int(os.environ.get("N_HOLD",600)); Z_PRESS = float(os.environ.get("Z_PRESS", 0.0090))
zs = float(P0[:, 2].max()); log = []
def stats(tag):
    x = solver.pos_t[0].detach().cpu().numpy()
    v = solver.vel_t[0].detach().cpu().numpy()
    log.append((tag, float(x[:, 2].max()), float(np.linalg.norm(v, axis=1).max())))
    print(tag, "zmax", x[:, 2].max(), "zmin", x[:, 2].min(), "vmax", np.linalg.norm(v, axis=1).max(), "bbox", x.min(0), x.max(0), flush=True)
for s in range(N_PRESS):
    zc = zs * (1 - (s + 1) / N_PRESS) + Z_PRESS * ((s + 1) / N_PRESS)
    solver.step(dt, fp, fp, fp2, fp2, zf)
    with torch.no_grad():
        z = solver.pos_t[0, :, 2]; over = z > zc
        if over.any():
            solver.pos_t[0, over, 2] = zc; solver.vel_t[0, over, 2] = torch.clamp(solver.vel_t[0, over, 2], max=0.0)
    if s % 200 == 0: stats("press %d zc=%.4f" % (s, zc))
for s in range(N_HOLD):
    solver.step(dt, fp, fp, fp2, fp2, zf)
    with torch.no_grad():
        z = solver.pos_t[0, :, 2]; over = z > Z_PRESS
        if over.any():
            solver.pos_t[0, over, 2] = Z_PRESS; solver.vel_t[0, over, 2] = 0.0
stats("hold done")
pressed = solver.pos_t[0].detach().cpu().numpy().copy()
# release: free settle under gravity, table friction on, ~2 s
solver2 = WarpClothSolver(1, P0, T.reshape(-1), device=dev, cfg=mk(0.65, 0.45, air=float(os.environ.get("REL_AIR",0.98)), vel=float(os.environ.get("REL_VEL",0.95))))
pt = torch.as_tensor(pressed, device=dev)[None].contiguous()
solver2.write_state(torch.zeros(1, dtype=torch.long, device=dev), pt, torch.zeros_like(pt))
for s in range(int(os.environ.get("N_REL",480))): solver2.step(dt, fp, fp, fp2, fp2, zf)
solver = solver2; stats("released 2s")
final = solver2.pos_t[0].detach().cpu().numpy().copy()
np.savez(OUT + "/settled.npz", P0=P0, pressed=pressed, final=final, T=T, Q=Q, xc=XC, area=area, mass=mass)
json.dump(log, open(OUT + "/log.json", "w"))
print("DONE")
