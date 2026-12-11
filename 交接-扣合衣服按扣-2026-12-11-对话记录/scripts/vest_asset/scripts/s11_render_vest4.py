"""Visual-only RTX preview of the settled vest: render-only 2x loop-subdivided mesh with smooth normals + khaki cotton material
(colour from the DexGarmentLab 052 diffuse texture), front/back-layer shading, visual-only snap discs, 3 camera views, arm/cloth check.
Physics untouched: the zero-action settle is the same as s8/s9. python s10.py <spec> <out_dir>"""
import argparse, json, os, sys
from pathlib import Path
spec, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=False)
from isaaclab.app import AppLauncher
lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp); la = lp.parse_args([])
la.headless, la.enable_cameras, la.device = True, True, "cuda:0"
try:
    from a2r.benchmark.contact_rl.factory import app_env; app_env.apply(la)
except Exception: pass
app = AppLauncher(la).app
import numpy as np, torch
from PIL import Image
from a2r.benchmark.bimanual_rl import harness as H
from a2r.benchmark.bimanual_rl.factory import rtx_render
from a2r.benchmark.bimanual_rl.factory.spec_env import BimanualSpecEnv, make_bimanual_cfg
FD = "/root/contact_rl/factory/bimanual_645_vest_r1/train/vest_r1.flat_v5"
mode = os.environ.get("RENDER_MODE", "pathtracing")
cfg = make_bimanual_cfg(spec); cfg.scene.num_envs = 1; cfg.seed = 0; cfg.eval_mode = True; cfg.nominal_mode = True; cfg.cache_path = ""
cfg.keep_visuals = True; cfg.enable_render_cameras = True; cfg.render_width, cfg.render_height = 960, 720
rtx_render.configure_render_cfg(cfg, mode, pt_spp=24)
env = BimanualSpecEnv(cfg, render_mode="rgb_array")
print(rtx_render.apply_rtx_settings(mode, pt_spp=24), flush=True)
H.reset_home(env, 0, settle_steps=20)
dt = float(env.cfg.sim.dt); env.physics_step(int(round(2.0 / dt)))
sol = env.cloth_handler.warp_solver; X = sol.pos_t[0].detach().cpu().numpy().astype(np.float64)
origin = env.scene.env_origins[0].detach().cpu().numpy().astype(np.float64)
vg = json.load(open(FD + "/vertex_groups.json")); named = json.load(open(FD + "/named.json"))
T = np.asarray(env.cloth_handler.faces, dtype=np.int64).reshape(-1, 3)
front = np.zeros(len(X), bool); front[vg["layer_front"]] = True
flab = (front[T].sum(1) >= 2).astype(np.int8)
# ---- loop subdivision (render only)
def loop(V, F, lab):
    nv = len(V); edges = {}; opp = {}
    for fi, (a, b, c) in enumerate(F):
        for (u, v, w) in ((a, b, c), (b, c, a), (c, a, b)):
            k = (min(u, v), max(u, v)); opp.setdefault(k, []).append(w)
    nbr = [set() for _ in range(nv)]
    for (u, v) in opp: nbr[u].add(v); nbr[v].add(u)
    bnd = {k for k, w in opp.items() if len(w) == 1}; bv = [[] for _ in range(nv)]
    for (u, v) in bnd: bv[u].append(v); bv[v].append(u)
    newV = np.zeros_like(V); 
    for i in range(nv):
        if len(bv[i]) == 2: newV[i] = 0.75 * V[i] + 0.125 * (V[bv[i][0]] + V[bv[i][1]])
        else:
            n = len(nbr[i]); beta = 3.0 / 16 if n == 3 else 3.0 / (8 * n)
            newV[i] = (1 - n * beta) * V[i] + beta * sum(V[j] for j in nbr[i])
    ep = {}; extra = []
    for k, w in opp.items():
        u, v = k
        p = 0.5 * (V[u] + V[v]) if len(w) == 1 else 3.0 / 8 * (V[u] + V[v]) + 1.0 / 8 * (V[w[0]] + V[w[1]])
        ep[k] = nv + len(extra); extra.append(p)
    Vn = np.vstack([newV, np.array(extra)]); Fn = []; ln = []
    for fi, (a, b, c) in enumerate(F):
        ab = ep[(min(a, b), max(a, b))]; bc = ep[(min(b, c), max(b, c))]; ca = ep[(min(c, a), max(c, a))]
        Fn += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]; ln += [lab[fi]] * 4
    return Vn, np.array(Fn, dtype=np.int64), np.array(ln)
V2, F2, L2 = X.copy(), T.copy(), flab.copy()
for _ in range(2): V2, F2, L2 = loop(V2, F2, L2)
fn = np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]]); vn = np.zeros_like(V2)
for j in range(3): np.add.at(vn, F2[:, j], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True).clip(1e-12)
print("render mesh", V2.shape, F2.shape, flush=True)
# ---- stage edits
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
stage = omni.usd.get_context().get_stage()
for p in stage.Traverse():
    if p.GetPath().pathString.startswith("/World/Cloths") and p.IsA(UsdGeom.Mesh): UsdGeom.Imageable(p).MakeInvisible()
mesh = UsdGeom.Mesh.Define(stage, "/World/VestRender")
mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((V2 + origin).astype(np.float32)))
mesh.CreateFaceVertexCountsAttr([3] * len(F2)); mesh.CreateFaceVertexIndicesAttr(F2.reshape(-1).tolist())
mesh.CreateSubdivisionSchemeAttr("none"); mesh.CreateDoubleSidedAttr(True)
mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(vn.astype(np.float32))); mesh.SetNormalsInterpolation("vertex")
col = np.where(L2[:, None] == 1, np.array([0.42, 0.37, 0.26]), np.array([0.30, 0.27, 0.19])).astype(np.float32)
pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform); pv.Set(Vt.Vec3fArray.FromNumpy(col))
def pbr(path, rough, metal, diffuse=None):
    m = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path + "/Surface"); sh.CreateIdAttr("UsdPreviewSurface")
    if diffuse is None:
        rd = UsdShade.Shader.Define(stage, path + "/ColorReader"); rd.CreateIdAttr("UsdPrimvarReader_float3")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor"); rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(), "result")
    else: sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); return m
UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(pbr("/World/VestMat", 0.92, 0.0))
metal = pbr("/World/SnapMat", 0.22, 1.0, (0.78, 0.78, 0.80))
snaps = {}
for side in ("L", "R"):
    for i in range(4):
        k = f"snap_{side}{i}"; p = X[named[k]] + origin; snaps[k] = [float(v) for v in p]
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/{k}_disc"); cyl.CreateRadiusAttr(0.0075); cyl.CreateHeightAttr(0.0030); cyl.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(cyl).SetTranslate(Gf.Vec3d(p[0], p[1], p[2] + 0.0024)); UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(metal)
# ---- arm / gripper vs cloth footprint check
rep = {"snap_sites_env": snaps}
for side, arm in (("left", env.left_arm), ("right", env.right_arm)):
    bp = (arm.data.body_pos_w[0] - env.scene.env_origins[0]).detach().cpu().numpy(); names = list(arm.data.body_names)
    items = []
    for n, p in zip(names, bp):
        d = np.linalg.norm(X[:, :2] - p[:2], axis=1).min(); items.append((n, [round(float(v), 3) for v in p], round(float(d), 3)))
    rep[side + "_bodies"] = items
tl = env.left_tcp_pose()[0][0].detach().cpu().numpy() - origin; tr = env.right_tcp_pose()[0][0].detach().cpu().numpy() - origin
rep["tcp_left"] = [round(float(v), 3) for v in tl]; rep["tcp_right"] = [round(float(v), 3) for v in tr]
rep["cloth_zmax_m"] = float(X[:, 2].max()); rep["cloth_bbox_xy"] = [[float(v) for v in X[:, :2].min(0)], [float(v) for v in X[:, :2].max(0)]]
json.dump(rep, open(out / "arm_cloth_check.json", "w"), indent=1)
# ---- cameras
c = 0.5 * (X.min(0) + X.max(0)); sn = np.mean([X[named[f"snap_L{i}"]] + X[named[f"snap_R{i}"]] for i in range(4)], axis=0) * 0.5
views = {"top": ((c[0] - 0.03, c[1] - 0.02, 1.15), (c[0], c[1], 0.0)),
         "placket_34": ((sn[0] - 0.34, sn[1] - 0.30, 0.30), (sn[0], sn[1], 0.01))}
name = [n for n in env.render_cams][0]; imgs = []
for vname, (eye, at) in views.items():
    env.set_render_camera_pose(name, list(eye), list(at), env_id=0)
    for _ in range(12): env.sim.render()
    v = env.render_all_views(env_id=0)[name]; im = np.asarray(v)[..., :3].astype(np.uint8)
    Image.fromarray(im).save(out / f"vest_{vname}.png"); imgs.append(im)
Image.fromarray(np.concatenate(imgs, axis=1)).save(out / "vest_top_placket.png")
print("std", [float(np.std(i)) for i in imgs], "DONE", flush=True); sys.stdout.flush(); os._exit(0)
