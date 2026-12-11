"""Issue 645 probe A step 3 (CPU): placket pinch pose, lifted-pinch sweep with table check, and snap press layout."""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree
from a2r.benchmark.bimanual_rl import workstation as W
from a2r.benchmark.bimanual_rl.collision import seg_seg_dist_np
from a2r.benchmark.bimanual_dexhand_rl import hands as HD, kinematics as K
from a2r.benchmark.bimanual_dexhand_rl.factory import precheck as PC
from a2r.benchmark.bimanual_dexhand_rl.spec import HAND_JOINTS, SIDES, load_physics, FINGERS

desc, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
phys = load_physics("bimanual_dexhand_d7")
urdfs = PC.hull_urdfs(None, desc, out / "hulls")
hands = {s: K.HandModel(urdfs[s], s) for s in SIDES}
home_q = {j: float(v) for j, v in phys["hand"]["home_q"].items()}
mounts = {s: HD.side_mount(phys, s) for s in SIDES}
f2p = {s: K.flange_to_palm(s, mounts[s]) for s in SIDES}
arm_home = {s: np.asarray(phys["workstation"][f"{s}_home_q"], float) for s in SIDES}
Tmw = {s: K.transform(K.rpy_matrix(*K.WRIST_IN_MOUNT[s][1]), K.WRIST_IN_MOUNT[s][0]) for s in SIDES}
soft = {s: K.hand_soft_limits(hands[s].limits(), 0.9) for s in SIDES}
def sl(side, j): return soft[side][f"{hands[side].prefix}_{j}"]
def to_w(side, p): T = K.inv(Tmw[side]); return T[:3, :3] @ p + T[:3, 3]
def pads(side, q):
    fk = hands[side].fk(q); pr = hands[side].prefix; pad = K.pad_in_tip(side); o = {}
    for i, f in enumerate(FINGERS):
        T = fk[f"{pr}_{f}_tip"]; o[f] = (T[:3, :3] @ pad[i] + T[:3, 3], T[:3, :3] @ (pad[i] / np.linalg.norm(pad[i])))
    return o
def tuck(q, fs):
    for f in fs: q[f + "_mcp_flex"] = 1.3; q[f + "_pip"] = 1.75; q[f + "_dip"] = 1.25; q[f + "_mcp_abd"] = -0.05 if f != "pinky" else -0.15
    return q
def clipq(side, q): return {j: float(np.clip(v, *sl(side, j))) for j, v in q.items()}
def margin_h(side, q): return min(min(v - sl(side, j)[0], sl(side, j)[1] - v) for j, v in q.items())
print("link names right:", sorted(hands["right"].collision_points(home_q).keys()), flush=True)

# ---------------------------------------------------------------- 1. placket pinch pose (left hand)
TJ = ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip", "index_finger_mcp_flex", "index_finger_mcp_abd", "index_finger_pip", "index_finger_dip"]
base = tuck(dict(home_q), ["middle_finger", "ring_finger", "pinky"])
def build(x): q = dict(base); q.update({j: v for j, v in zip(TJ, x)}); return q
def cost(x, ret=False):
    q = build(x); p = pads("left", q); gap_v = p["index_finger"][0] - p["thumb"][0]; gap = np.linalg.norm(gap_v)
    nt, ni = p["thumb"][1], p["index_finger"][1]
    face = np.dot(nt, ni)                         # want pads facing: normals opposed
    # outward normal of thumb pad should point towards the index pad
    toward = np.dot(gap_v / max(gap, 1e-9), nt)
    rest = sum(((v - home_q[j]) / 1.0) ** 2 for j, v in zip(TJ, x))
    c = 4e4 * (gap - 0.0015) ** 2 + 3.0 * max(0.0, face + 0.5) ** 2 + 3.0 * max(0.0, 0.3 - toward) ** 2 + 0.05 * rest
    return (c, gap, face, toward) if ret else c
bounds = [sl("left", j) for j in TJ]
r = differential_evolution(cost, bounds, seed=0, maxiter=120, popsize=20, tol=1e-9, polish=False)
q_pinch = clipq("left", build(r.x)); c, gap, face, toward = cost(np.array([q_pinch[j] for j in TJ]), True)
pp = pads("left", q_pinch)
print(f"PINCH gap {gap*1000:.2f} mm  normal dot {face:.2f}  toward {toward:.2f}  cost {c:.4f}", flush=True)
# vertex gap between thumb and index distal link hulls
cp = hands["left"].collision_points(q_pinch)
tpts = np.concatenate([v for k, v in cp.items() if "thumb" in k and ("dip" in k or "tip" in k or "ip" in k.split("_")[-1])] or [cp["l_thumb_distal"]] if False else [v for k, v in cp.items() if "thumb" in k][-1:])
ipts = np.concatenate([v for k, v in cp.items() if "index" in k][-1:])
vgap = float(cKDTree(ipts).query(tpts)[0].min())
mid_w = to_w("left", 0.5 * (pp["thumb"][0] + pp["index_finger"][0]))
vec = lambda q: [round(float(np.clip(q[j], *sl("left", j))), 5) for j in HAND_JOINTS]
pose_dict = {j: round(q_pinch[j], 5) for j in HAND_JOINTS}
print("pinch hull vertex gap (distal links) mm", vgap * 1000, "margin to soft limits", margin_h("left", q_pinch), flush=True)
print("pinch mid in wrist frame", mid_w.round(4).tolist(), flush=True)

# ---------------------------------------------------------------- helpers
def orient(side, theta, psi, phi):
    a = math.radians(theta); f = np.array([math.sin(a), 0, -math.cos(a)])
    R0 = np.column_stack([np.cross([0, 1.0, 0], -f), [0, 1.0, 0], -f]); best = None
    for sgn in (1, -1):
        Rr = K.axis_angle(f, sgn * math.radians(psi)) @ R0; n = (-Rr[:, 1] if side == "left" else Rr[:, 1])
        if best is None or n[2] < best[1]: best = (Rr, n[2])
    return K.axis_angle([0, 0, 1], math.radians(phi)) @ best[0]
def hlinks(side, q, palm):
    Tm = palm @ K.inv(Tmw[side]); return {k: v @ Tm[:3, :3].T + Tm[:3, 3] for k, v in hands[side].collision_points(q).items()}
def ik(side, palm, k, nr=4, margin=0.15):
    r = K.solve_palm_ik(side, palm, f2p[side], q_seed=arm_home[side], margin=margin, num_restarts=nr, seed=k)
    return (np.asarray(r["q"]) if r["ok"] else None)
def exempt_pts(links, exempt_name):
    return np.concatenate([v for k, v in links.items() if not exempt_name(k)])
def pair_clear(LP, Lt, larm, RP, rarm):
    hh = float(Lt.query(RP)[0].min()); la = PC._point_capsule_clearance(LP, rarm); ra = PC._point_capsule_clearance(RP, larm)
    aa = min(float(seg_seg_dist_np(larm[i], larm[j], rarm[k], rarm[l]) - ri - rj) for i, j, ri in PC.ARM_CAPS for k, l, rj in PC.ARM_CAPS)
    return hh, la, ra, aa
supp_exempt = lambda k: "index_finger" in k and ("distal" in k or "tip" in k)

q_sup = tuck(dict(home_q), ['middle_finger','ring_finger','pinky']); q_sup['index_finger_pip']=0.3; q_sup=clipq('right',q_sup); ps=pads('right',q_sup); sup_loc=to_w('right',ps['index_finger'][0])
L_or = list(itertools.product((0, 15, 30, 45), (0, 30, 60, 90), (-30, 0, 30)))
R_or = list(itertools.product((0, 30, 45, 60), (0, 45, 90), (-30, 0, 30)))
sup_margin = {}; best = []; tot_n = tot_f = 0; res = []
# ---------------------------------------------------------------- 3. press layout
# thumb pad on snap_L1 (x=0.40, y=+0.02, z=0.02 = cloth + snap), palm down; right index pad under lower placket on the table.
SNAP = np.array([0.40, 0.02, 0.020])
q_press0 = tuck(dict(home_q), ["middle_finger", "ring_finger", "pinky"]); q_press0["index_finger_pip"] = 0.3
rng = np.random.default_rng(1); tj = ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip"]
Tsamp = []
for _ in range(500):
    q = dict(q_press0)
    for j in tj: q[j] = rng.uniform(*sl("left", j))
    p = pads("left", q)[ "thumb"][0]; lk = hands["left"].collision_points(q)
    th_pts = np.concatenate([v for k, v in lk.items() if "thumb" in k]); ot = np.concatenate([v for k, v in lk.items() if "thumb" not in k])
    Tsamp.append((q, to_w("left", p), th_pts, ot))
def press_or(beta, phi):
    f = np.array([math.cos(math.radians(beta)) * math.cos(math.radians(phi)), math.cos(math.radians(beta)) * math.sin(math.radians(phi)), -math.sin(math.radians(beta))])
    n0 = np.array([0, 0, -1.0]); n = n0 - (n0 @ f) * f; n /= np.linalg.norm(n)
    y = -n; z = -f; x_ = np.cross(y, z); return np.column_stack([x_, y, z])
sup_press = tuck(dict(home_q), ["middle_finger", "ring_finger", "pinky"]); sup_press["index_finger_pip"] = 0.3; sup_press = clipq("right", sup_press)
sup_loc2 = to_w("right", pads("right", sup_press)["index_finger"][0])
Tm_inv_l = K.inv(Tmw["left"])
press_res = []
for beta, phi in itertools.product((0, 15, 30, 45, 60, 75), (-90, -60, -30, 0, 30, 60, 90)):
    R = press_or(beta, phi)
    # pick the thumb sample whose pad is lowest-point-ish: all non-thumb hull >= 8 mm above the pad point, thumb tip lowest
    bestT = None
    for q, pw, thp, otp in Tsamp:
        palm = K.transform(R, SNAP - R @ pw)
        T = palm @ K.inv(Tmw["left"])
        lo_other = float((otp @ T[:3, :3].T + T[:3, 3])[:, 2].min()); lo_th = float((thp @ T[:3, :3].T + T[:3, 3])[:, 2].min())
        s = min(lo_other - 0.0, 0.0) * 0 + (lo_other - lo_th)         # margin that thumb is the lowest part
        if bestT is None or s > bestT[0]: bestT = (s, q, palm, lo_th)
    s, qt, palm, lo_th = bestT
    for dz, tag in ((0.0, "contact"), (-0.005, "pressed_5mm")):
        pm = palm.copy(); pm[2, 3] += dz
        qa = ik("left", pm, 7, margin=0.05)
        press_res.append(dict(beta=beta, phi=phi, tag=tag, thumb_lowest_margin=round(s, 4), left_ok=qa is not None, qa=None if qa is None else qa.tolist(),
                              arm_margin=None if qa is None else round(K.arm_joint_margin(qa), 3), palm=pm[:3, 3].tolist(), q=qt))
print("press: left IK ok at margin>=0.05 / >=0.15:", sum(1 for r in press_res if r["tag"] == "contact" and r["left_ok"]), "/", sum(1 for r in press_res if r["tag"] == "contact" and r["left_ok"] and r["arm_margin"] >= 0.15), "of", sum(1 for r in press_res if r["tag"] == "contact"), flush=True)
print("PRESS_LEFT", [(r["beta"],r["phi"],r["tag"],r["thumb_lowest_margin"],r["arm_margin"]) for r in press_res if r["left_ok"]], flush=True)
print("press: left orientations OK (contact):", sum(1 for r in press_res if r["tag"] == "contact" and r["left_ok"]), "/", sum(1 for r in press_res if r["tag"] == "contact"), flush=True)
cands = []
for r in press_res:
    if r["tag"] != "contact" or not r["left_ok"] or r["thumb_lowest_margin"] < -0.03: continue
    palm = K.transform(press_or(r["beta"], r["phi"]), np.zeros(3)); R = palm[:3, :3]
    pw = to_w("left", pads("left", r["q"])["thumb"][0]); palmL = K.transform(R, SNAP - R @ pw)
    lk = hlinks("left", r["q"], palmL); LP = np.concatenate(list(lk.values())); Lt = cKDTree(LP); larm = PC._arm_points("left", np.array(r["qa"]))
    pressed = [x for x in press_res if x["tag"] == "pressed_5mm" and x["beta"] == r["beta"] and x["phi"] == r["phi"]][0]
    for dx, dy in [(0, 0), (-0.03, 0), (-0.04, 0), (0.03, 0), (0.04, 0), (0, -0.03), (0, -0.04), (0, -0.05), (-0.03, -0.03), (-0.04, -0.04), (0.03, -0.03), (0.04, -0.04), (-0.03, -0.05), (0.03, -0.05)]:
        tr = np.array([SNAP[0] + dx, SNAP[1] + dy, 0.008])
        for k, (th, ps_, ph) in enumerate(R_or):
            Rr = orient("right", th, ps_, ph); rp = K.transform(Rr, tr - Rr @ sup_loc2); qa = ik("right", rp, k, 3, margin=0.05)
            if qa is None: continue
            rk = hlinks("right", sup_press, rp); RP = np.concatenate(list(rk.values())); rarm = PC._arm_points("right", qa)
            hh, la, ra, aa = pair_clear(LP, Lt, larm, RP, rarm)
            fl_ok = float(LP[:, 2].min()) >= -0.012 and float(exempt_pts(rk, supp_exempt)[:, 2].min()) >= 0.005
            cands.append(dict(beta=r["beta"], phi=r["phi"], dx=dx, dy=dy, right_or=(th, ps_, ph), hh=round(hh, 4), hand_arm_L=round(la, 4), hand_arm_R=round(ra, 4), arm_arm=round(aa, 4),
                              left_arm_margin=r["arm_margin"], left_arm_margin_pressed=pressed["arm_margin"], right_arm_margin=round(K.arm_joint_margin(qa), 3),
                              left_palm=r["palm"], right_palm=rp[:3, 3].tolist(), thumb_pose=r["q"], left_q=r["qa"], right_q=qa.tolist(), floor_ok_support_exempt=bool(fl_ok),
                              hull_min_z_left=round(float(LP[:, 2].min()), 4)))
n_c = len(cands); ok15 = [c for c in cands if min(c["hh"], c["hand_arm_L"], c["hand_arm_R"], c["arm_arm"]) >= 0.015]
ok5 = [c for c in cands if min(c["hh"], c["hand_arm_L"], c["hand_arm_R"], c["arm_arm"]) >= 0.005]
print(f"PRESS candidates {n_c}: clear>=15mm {len(ok15)}, clear>=5mm {len(ok5)}, floor-ok {sum(c['floor_ok_support_exempt'] for c in cands)}, arm margin>=0.15 both {sum(1 for c in cands if min(c['left_arm_margin'], c['right_arm_margin'])>=0.15)}", flush=True)
key = lambda c: -(min(c['left_arm_margin'], c['right_arm_margin'], 0.15) * 0.3 + min(c["hh"], c["hand_arm_L"], c["hand_arm_R"], c["arm_arm"]) + 0.05 * min(c["left_arm_margin"], c["right_arm_margin"]))
pbest = sorted(cands, key=key)[:5]
for c in pbest: print("PRESSBEST", {k: v for k, v in c.items() if k not in ("thumb_pose", "left_q", "right_q")}, flush=True)
json.dump(dict(
    pinch_pose=dict(side_neutral_joint_values=pose_dict, vector_in_HAND_JOINTS_order=vec(q_pinch), pad_gap_mm=round(gap * 1000, 2), pad_normal_dot=round(float(face), 3), pad_toward=round(float(toward), 3),
                    hull_vertex_gap_distal_mm=round(vgap * 1000, 2), soft_limit_margin_rad=round(margin_h("left", q_pinch), 3), pinch_mid_in_wrist=mid_w.tolist(), applies_to="left hand, mirror joints identical for right (vendor mirror)"),
    support_pose=dict(side_neutral_joint_values={j: round(v, 5) for j, v in q_sup.items()}, index_joint_margins=sup_margin, pad_in_wrist=sup_loc.tolist()),
    sweep=dict(summary=dict(pairs=tot_n, full=tot_f, per_cell=res), best5=[dict(clearance_min=b[0], arm_margin_min=b[1], x=b[2], support_offset=[b[3], b[4]], left_orient_tilt_roll_yaw=b[5], right_orient_tilt_roll_yaw=b[6], left_arm_q=b[7], right_arm_q=b[8], left_palm_xyz=b[9], right_palm_xyz=b[10], clearances_hh_la_ra_aa=b[11]) for b in best]),
    press=dict(snap_L1=SNAP.tolist(), candidates=n_c, clear15=len(ok15), clear5=len(ok5), best5=pbest)), open(out / "placket645.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
print("WROTE", out / "placket645.json", flush=True)
