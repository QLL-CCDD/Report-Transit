"""RTX preview of the settled vest (zero-action 2 s settle through BimanualSpecEnv), two views, 960x720, PathTracing 24 spp.
python s9.py <spec.yaml> <out_dir>"""
import argparse, os, sys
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
mode = os.environ.get("RENDER_MODE", "pathtracing")
cfg = make_bimanual_cfg(spec); cfg.scene.num_envs = 1; cfg.seed = 0; cfg.eval_mode = True; cfg.nominal_mode = True; cfg.cache_path = ""
cfg.keep_visuals = True; cfg.enable_render_cameras = True; cfg.render_width, cfg.render_height = 960, 720
rtx_render.configure_render_cfg(cfg, mode, pt_spp=24)
env = BimanualSpecEnv(cfg, render_mode="rgb_array")
print(rtx_render.apply_rtx_settings(mode, pt_spp=24), flush=True)
H.reset_home(env, 0, settle_steps=20)
dt = float(env.cfg.sim.dt); env.physics_step(int(round(2.0 / dt)))
names = list(env.render_cams.keys()); print("cams", names, flush=True)
pick = [n for n in names if "overhead" not in n][:2] if len(names) > 2 else names[:2]
c = np.array([0.33, 0.0, 0.0])
poses = {pick[0]: (c + np.array([-0.05, -0.12, 0.78]), c + np.array([0.0, 0.0, 0.0])),
         pick[1]: (c + np.array([0.50, -0.50, 0.38]), c + np.array([-0.02, 0.0, 0.01]))}
for n, (eye, at) in poses.items(): env.set_render_camera_pose(n, eye.tolist(), at.tolist(), env_id=0)
for _ in range(10): env.sim.render()
views = env.render_all_views(env_id=0); imgs = []
for k, n in enumerate(poses):
    im = np.asarray(views[n])[..., :3].astype(np.uint8); Image.fromarray(im).save(out / f"vest_view{k+1}_{n}.png"); imgs.append(im)
Image.fromarray(np.concatenate(imgs, axis=1)).save(out / "vest_two_views.png")
print("std", [float(np.std(i)) for i in imgs], "DONE", flush=True); sys.stdout.flush(); os._exit(0)
