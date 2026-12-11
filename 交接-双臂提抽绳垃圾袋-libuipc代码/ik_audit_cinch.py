"""CPU-only IK reachability audit for low/horizontal cinch targets (no physics)."""
import itertools, math, numpy as np
from uipc_bimanual_bag_env import (UipcBimanualBagEnv, transform_xy_yaw, APEX_SLICES, pitch_tcp_rot)
env = UipcBimanualBagEnv()
rows = []
seeds = list(range(24))
lays = []
for s in seeds:
    rng = np.random.default_rng(s)
    lay = env.sample_random_layout(rng)
    lays.append(lay)
for cz, span, pitch in itertools.product([0.20, 0.23, 0.26, 0.30, 0.375], [0.14, 0.18, 0.22, 0.275], [0.0, 15.0, 30.0]):
    R = pitch_tcp_rot(np.array([1.0, 0.0]), math.radians(pitch))
    errs = []
    for lay in lays:
        bx, by = lay["bin_xy"]; yaw = lay["bin_yaw"]
        lat = np.array([-math.sin(yaw), math.cos(yaw)])
        ca = transform_xy_yaw(env.cord_a_v0, (bx, by), yaw)[0::7][APEX_SLICES].mean(0)
        cb = transform_xy_yaw(env.cord_b_v0, (bx, by), yaw)[0::7][APEX_SLICES].mean(0)
        cx = min(0.40, max(bx, 0.5 * (ca[0] + cb[0])))
        L = np.array([np.clip(cx + span * lat[0], 0.30, 0.40), np.clip(by + span * lat[1], -0.45, 0.45), cz])
        Rr = np.array([np.clip(cx - span * lat[0], 0.30, 0.40), np.clip(by - span * lat[1], -0.45, 0.45), cz])
        e1 = env.kin_L.solve_ik(L, R, num_restarts=8, max_iters=150)["pos_err_m"]
        e2 = env.kin_R.solve_ik(Rr, R, num_restarts=8, max_iters=150)["pos_err_m"]
        errs.append(max(e1, e2))
    print(f"cz={cz:.3f} span={span:.3f} pitch={pitch:4.1f} max_err={max(errs)*1000:7.1f}mm mean={np.mean(errs)*1000:6.1f}mm", flush=True)
