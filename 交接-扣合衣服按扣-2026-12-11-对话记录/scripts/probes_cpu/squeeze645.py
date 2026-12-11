"""Issue 645 probe A step 5 (CPU, single thread): squeeze-press (lifted stack squeezed between left thumb/index, right hand holds lower placket)."""
import collections, itertools, json, math, sys, time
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
# ======================================================================= squeeze-press
here = Path(__file__).resolve().parent
t0 = time.time()
TJ = ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip", "index_finger_mcp_flex", "index_finger_mcp_abd", "index_finger_pip", "index_finger_dip"]
def derive_pinch(side, gap_mm, base, seed=0):
    def build(x): q = dict(base); q.update({j: v for j, v in zip(TJ, x)}); return q
    def cost(x, ret=False):
        q = build(x); p = pads(side, q); gv = p["index_finger"][0] - p["thumb"][0]; gap = np.linalg.norm(gv)
        face = np.dot(p["thumb"][1], p["index_finger"][1]); toward = np.dot(gv / max(gap, 1e-9), p["thumb"][1])
        rest = sum((v - home_q[j]) ** 2 for j, v in zip(TJ, x))
        c = 4e4 * (gap - gap_mm * 1e-3) ** 2 + 3.0 * max(0.0, face + 0.8) ** 2 + 3.0 * max(0.0, 0.5 - toward) ** 2 + 0.05 * rest
        return (c, gap, face, toward) if ret else c
    r = differential_evolution(cost, [sl(side, j) for j in TJ], seed=seed, maxiter=80, popsize=16, tol=1e-9, polish=False)
    q = clipq(side, build(r.x)); c, gap, face, toward = cost(np.array([q[j] for j in TJ]), True)
    cp = hands[side].collision_points(q)
    tp = [v for k, v in cp.items() if "thumb" in k][-1]; ip = [v for k, v in cp.items() if "index" in k][-1]
    pw = pads(side, q); mid = to_w(side, 0.5 * (pw["thumb"][0] + pw["index_finger"][0])); axis = to_w(side, pw["index_finger"][0]) - to_w(side, pw["thumb"][0])
    return dict(q=q, gap_mm=round(gap * 1000, 2), normal_dot=round(float(face), 3), toward=round(float(toward), 3), hull_vertex_gap_mm=round(float(cKDTree(ip).query(tp)[0].min()) * 1000, 2),
                soft_limit_margin_rad=round(margin_h(side, q), 3), mid_wrist=mid, axis_wrist=axis / np.linalg.norm(axis), cost=round(c, 4))
def middle_support(q, curl_from_index=True):
    q = dict(q)
    for s_ in ("mcp_flex", "pip", "dip"): q["middle_finger_" + s_] = q["index_finger_" + s_]
    q["middle_finger_mcp_abd"] = 0.0; return clipq("left", q)

base_L = tuck(dict(home_q), ["ring_finger", "pinky", "middle_finger"])
base_R = tuck(dict(home_q), ["middle_finger", "ring_finger", "pinky"])
poseL = {g: derive_pinch("left", g, base_L) for g in (8, 4)}
poseR = derive_pinch("right", 5, base_R)
for g, p in poseL.items(): print(f"LEFT squeeze {g}mm: gap {p['gap_mm']} dot {p['normal_dot']} toward {p['toward']} hullgap {p['hull_vertex_gap_mm']} margin {p['soft_limit_margin_rad']}  {time.time()-t0:.0f}s", flush=True)
print(f"RIGHT hold 5mm: gap {poseR['gap_mm']} dot {poseR['normal_dot']} toward {poseR['toward']} hullgap {poseR['hull_vertex_gap_mm']} margin {poseR['soft_limit_margin_rad']}  {time.time()-t0:.0f}s", flush=True)

def make_or(side, pose, tilt, phi, droll):
    """Palm orientation: fingers along f (tilt from straight down, yaw phi); roll chosen so the thumb->index pad axis points as far down as possible, plus droll."""
    a = math.radians(tilt); f = np.array([math.sin(a), 0, -math.cos(a)])
    R0 = np.column_stack([np.cross([0, 1.0, 0], -f), [0, 1.0, 0], -f]); Rz = K.axis_angle([0, 0, 1], math.radians(phi))
    Tw = K.inv(Tmw[side])[:3, :3]; ax = Tw @ pose["axis_wrist"]
    best = min(range(0, 360, 5), key=lambda r: (Rz @ K.axis_angle(f, math.radians(r)) @ R0 @ ax)[2])
    R = Rz @ K.axis_angle(f, math.radians(best + droll)) @ R0
    ang = math.degrees(math.acos(float(np.clip(-(R @ ax)[2], -1, 1))))
    return R, ang
OR_L = [(t, p, d) for t in (0, 15, 30, 45) for p in (-30, 0, 30) for d in (-30, 0, 30)]
OR_R = [(t, p, d) for t in (0, 30, 45, 60) for p in (-30, 0, 30) for d in (-30, 0, 30)]
OFFS = [(0, -.03), (0, -.04), (0, -.05), (0, .04), (-.04, 0), (.04, 0)]      # right grip point relative to snap, 3-5 cm along the placket (axis unknown: both sweeps)
XS = (0.34, 0.40, 0.46); ZS = (0.035, 0.045, 0.06); YT = 0.02; MARGIN = 0.15; CLR = 0.015; FLOOR = 0.005; AXIS_MAX = 45.0
is_dist = lambda k: ("thumb_distal" in k or "index_finger_distal" in k or ("tip_sensor" in k and ("thumb" in k or "index" in k)))
zmin = lambda P: float(P[:, 2].min())
def pts(lk, pred, inv=False): return np.concatenate([v for k, v in lk.items() if bool(pred(k)) != inv])

Rc = {}
def right_cands(x, z, dx, dy):
    key = (x, z, dx, dy)
    if key in Rc: return Rc[key]
    tgt = np.array([x + dx, YT + dy, z - 0.004]); o = []; nfail = 0
    for k, (t, p, d) in enumerate(OR_R):
        R, ang = make_or("right", poseR, t, p, d); palm = K.transform(R, tgt - R @ poseR["mid_wrist"]); qa = ik("right", palm, k, 2, MARGIN)
        if qa is None: nfail += 1; continue
        lk = hlinks("right", poseR["q"], palm); P = np.concatenate(list(lk.values()))
        o.append(dict(or_=(t, p, d), axis_deg=ang, palm=palm, qa=qa, P=P, arm=PC._arm_points("right", qa), zfl=zmin(pts(lk, is_dist, True)), zall=zmin(P), margin=float(K.arm_joint_margin(qa))))
    Rc[key] = (o, nfail); return Rc[key]

def left_cands(x, z, g):
    tgt = np.array([x, YT, z]); o = []; st = dict(variants=0, ik_ok=0, ik_fail_015=0, ik_ok_005=0, floor_fail=0, axis_fail=0)
    for k, (t, p, d) in enumerate(OR_L):
        R, ang = make_or("left", poseL[g], t, p, d); palm = K.transform(R, tgt - R @ poseL[g]["mid_wrist"]); qa = ik("left", palm, k, 3, MARGIN)
        for mid_var in ("middle_tucked", "middle_support"):
            st["variants"] += 1
            if qa is None:
                st["ik_fail_015"] += 1
                if mid_var == "middle_tucked" and ik("left", palm, k, 2, 0.05) is not None: st["ik_ok_005"] += 1
                continue
            q = poseL[g]["q"] if mid_var == "middle_tucked" else middle_support(poseL[g]["q"])
            lk = hlinks("left", q, palm); P = np.concatenate(list(lk.values())); zfl = zmin(pts(lk, is_dist, True))
            st["ik_ok"] += 1; st["floor_fail"] += zfl < FLOOR; st["axis_fail"] += ang > AXIS_MAX
            o.append(dict(or_=(t, p, d), mid=mid_var, axis_deg=ang, palm=palm, qa=qa, P=P, Pt=cKDTree(P), arm=PC._arm_points("left", qa), zfl=zfl, zall=zmin(P), margin=float(K.arm_joint_margin(qa))))
    return o, st

cells = []; pool = []
for g in (8, 4):
    for z in ZS:
        for x in XS:
            Lc, st = left_cands(x, z, g); Lok = [c for c in Lc if c["zfl"] >= FLOOR]
            cnt = dict(pairs=0, hh=0, la=0, ra=0, aa_fail=0, aa_n=0, full=0, full_axis_le45=0, R_floor_fail=0, R_ik_ok=0, R_total=0)
            for (dx, dy) in OFFS:
                Rl, nf = right_cands(x, z, dx, dy); cnt["R_ik_ok"] += len(Rl); cnt["R_total"] += len(OR_R)
                Rok = [r for r in Rl if r["zfl"] >= FLOOR]; cnt["R_floor_fail"] += len(Rl) - len(Rok)
                for l in Lok:
                    for r in Rok:
                        cnt["pairs"] += 1
                        hh = float(l["Pt"].query(r["P"])[0].min()); la = PC._point_capsule_clearance(l["P"], r["arm"]); ra = PC._point_capsule_clearance(r["P"], l["arm"])
                        cnt["hh"] += hh < CLR; cnt["la"] += la < CLR; cnt["ra"] += ra < CLR
                        if min(hh, la, ra) < CLR: continue
                        aa = min(float(seg_seg_dist_np(l["arm"][i], l["arm"][j], r["arm"][k], r["arm"][m]) - ri - rj) for i, j, ri in PC.ARM_CAPS for k, m, rj in PC.ARM_CAPS)
                        cnt["aa_n"] += 1; cnt["aa_fail"] += aa < CLR
                        if aa < CLR: continue
                        cnt["full"] += 1; ax_ok = l["axis_deg"] <= AXIS_MAX and r["axis_deg"] <= AXIS_MAX; cnt["full_axis_le45"] += ax_ok
                        pool.append(dict(g=g, x=x, z=z, off=[dx, dy], clr=min(hh, la, ra, aa), am=min(l["margin"], r["margin"]), l=l, r=r, cl=[hh, la, ra, aa], ax_ok=ax_ok))
            cell = dict(gap_mm=g, x=x, stack_z=z, **st, left_alone_ok=len(Lok), left_alone_ok_axis_le45=sum(c["axis_deg"] <= AXIS_MAX for c in Lok), pairs=cnt,
                        full_frac_of_ik_ok_pairs=round(cnt["full"] / max(cnt["pairs"], 1), 4), full_frac_of_all_enumerated=round(cnt["full"] / max(st["variants"] * cnt["R_total"] / len(OR_L) / 2 * len(OR_L) * 2 / 1, 1) , 5))
            cells.append(cell)
            print(f"g={g} z={z} x={x}: L var {st['variants']} IKok {st['ik_ok']} (+{st['ik_ok_005']}@0.05) floor_fail {st['floor_fail']} leftalone {len(Lok)} axis<=45 {cell['left_alone_ok_axis_le45']} | R ik {cnt['R_ik_ok']}/{cnt['R_total']} Rfloor_fail {cnt['R_floor_fail']} | pairs {cnt['pairs']} hh {cnt['hh']} la {cnt['la']} ra {cnt['ra']} aa {cnt['aa_fail']}/{cnt['aa_n']} FULL {cnt['full']} (axis ok {cnt['full_axis_le45']})  {time.time()-t0:.0f}s", flush=True)

def tot(cs):
    t = collections.Counter()
    for c in cs:
        for k in ("variants", "ik_ok", "ik_fail_015", "ik_ok_005", "floor_fail", "axis_fail"): t[k] += c[k]
        t["left_alone_ok"] += c["left_alone_ok"]; t["left_alone_ok_axis_le45"] += c["left_alone_ok_axis_le45"]
        for k, v in c["pairs"].items(): t["pairs_" + k] += v
    t = dict(t); t["full_frac_of_ik_ok_pairs"] = round(t["pairs_full"] / max(t["pairs_pairs"], 1), 4); t["full_axis_frac_of_ik_ok_pairs"] = round(t["pairs_full_axis_le45"] / max(t["pairs_pairs"], 1), 4); return t
rank = lambda c: -(min(c["clr"], 0.06) + 0.1 * min(c["am"], 0.5))
def pack(c):
    l, r = c["l"], c["r"]
    return dict(gap_mm=c["g"], x=c["x"], stack_z=c["z"], right_grip_offset=c["off"], clearance_min_m=round(c["clr"], 4), clearances_m=dict(zip(("hand_hand", "left_hand_right_arm", "right_hand_left_arm", "arm_arm"), [round(v, 4) for v in c["cl"]])),
                arm_margin_min_rad=round(c["am"], 3), axis_ok_le45=bool(c["ax_ok"]),
                left=dict(tilt_phi_droll=l["or_"], middle=l["mid"], axis_deg_from_down=round(l["axis_deg"], 1), arm_q=l["qa"].tolist(), arm_margin=round(l["margin"], 3), palm_xyz=l["palm"][:3, 3].round(4).tolist(), hull_min_z_excl_distal=round(l["zfl"], 4), hull_min_z_all=round(l["zall"], 4)),
                right=dict(tilt_phi_droll=r["or_"], axis_deg_from_down=round(r["axis_deg"], 1), arm_q=r["qa"].tolist(), arm_margin=round(r["margin"], 3), palm_xyz=r["palm"][:3, 3].round(4).tolist(), hull_min_z_excl_distal=round(r["zfl"], 4), hull_min_z_all=round(r["zall"], 4)))
summ = {}
for key, sel in (("gap8", lambda c: c["g"] == 8), ("gap4", lambda c: c["g"] == 4), ("all", lambda c: True)):
    sub = [c for c in pool if sel(c)]; cs = [c for c in cells if sel(c) if True] if key != "all" else cells
    cs = [c for c in cells if (key == "all" or c["gap_mm"] == int(key[3:]))]
    summ[key] = dict(totals=tot(cs), best5=[pack(c) for c in sorted(sub, key=rank)[:5]], best5_axis_ok=[pack(c) for c in sorted([c for c in sub if c["ax_ok"]], key=rank)[:5]])
poses = {f"left_squeeze_{g}mm": dict(joints={j: round(v, 5) for j, v in p["q"].items()}, pad_gap_mm=p["gap_mm"], normal_dot=p["normal_dot"], toward=p["toward"], hull_vertex_gap_mm=p["hull_vertex_gap_mm"], soft_limit_margin_rad=p["soft_limit_margin_rad"],
                                       pinch_mid_wrist=p["mid_wrist"].tolist(), thumb_to_index_axis_wrist=p["axis_wrist"].tolist()) for g, p in poseL.items()}
poses["right_hold_5mm"] = dict(joints={j: round(v, 5) for j, v in poseR["q"].items()}, pad_gap_mm=poseR["gap_mm"], normal_dot=poseR["normal_dot"], toward=poseR["toward"], hull_vertex_gap_mm=poseR["hull_vertex_gap_mm"], soft_limit_margin_rad=poseR["soft_limit_margin_rad"],
                               pinch_mid_wrist=poseR["mid_wrist"].tolist(), thumb_to_index_axis_wrist=poseR["axis_wrist"].tolist())
json.dump(dict(config=dict(margin=MARGIN, clearance=CLR, floor=FLOOR, axis_max_deg=AXIS_MAX, xs=XS, stack_z=ZS, left_orientations=len(OR_L), right_orientations=len(OR_R), right_grip_offsets=OFFS, snap_y=YT, right_grip_z="stack_z-0.004",
                            exemptions="table check ignores thumb/index distal+tip links on both hands (left on stack, right on cloth); hand-hand/hand-arm/arm-arm clearances have no exemption",
                            note="axis_deg = angle of thumb->index pad axis from straight down; 'full' uses only the 3 requested checks, 'full_axis_le45' also needs both pad axes within 45 deg of vertical (thumb above, index below)"),
               poses=poses, cells=cells, summary=summ), open(here / "squeeze.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o) if isinstance(o, np.floating) else str(o))
for k, v in summ.items(): print("TOTAL", k, v["totals"])
print("WROTE", here / "squeeze.json", f"{time.time()-t0:.0f}s")
