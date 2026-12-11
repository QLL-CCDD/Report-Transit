"""Issue 645 probe A step 4 (CPU, single thread): alternative press layouts (a) fingers-down, (b) pinch-and-press."""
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
# ======================================================================= issue 645 step 4: alternative press layouts
here = Path(__file__).resolve().parent
pinch_json = json.load(open(here / "placket_pinch_and_sweep.json"))
q_pinch = {j: float(v) for j, v in pinch_json["pinch_pose"]["side_neutral_joint_values"].items()}
q_pinch = clipq("left", q_pinch)
pp = pads("left", q_pinch); mid_w = to_w("left", 0.5 * (pp["thumb"][0] + pp["index_finger"][0]))
q_sup = tuck(dict(home_q), ["middle_finger", "ring_finger", "pinky"]); q_sup["index_finger_pip"] = 0.3; q_sup = clipq("right", q_sup)
sup_loc = to_w("right", pads("right", q_sup)["index_finger"][0])
TILTS = (15, 30, 45)
L_or = list(itertools.product(TILTS, (0, 30, 60, 90), (-30, 0, 30)))
R_or = list(itertools.product((0, 30, 45, 60), (0, 45, 90), (-30, 0, 30)))
OFFS = [(0, dy) for dy in (-.05, -.04, -.03, .03, .04)] + [(dx, -.05) for dx in (-.04, -.03, .03, .04)]
XS = (0.34, 0.40, 0.46); YT = 0.02
DEPTH_A = (0.020, 0.015); DEPTH_B = (0.020, 0.015)
MARGIN = 0.15; CLR = 0.015; FLOOR = 0.005
rng = np.random.default_rng(3); t0 = time.time()
is_thumb = lambda k: "thumb" in k
is_pinching = lambda k: ("thumb_distal" in k or "index_finger_distal" in k or ("tip_sensor" in k and ("thumb" in k or "index" in k)))
def zmin(pts): return float(pts[:, 2].min())
def ptsof(lk, pred, inv=False): return np.concatenate([v for k, v in lk.items() if bool(pred(k)) != inv])

# ---- right support candidates (cached per x, offset): same index-only support as the lifted-pinch sweep
Rcache = {}
def right_cands(x, dx, dy):
    key = (x, dx, dy)
    if key in Rcache: return Rcache[key]
    tr = np.array([x + dx, -0.02 + dy, 0.008]); out_ = []; nfail = 0
    for k, (th, ps_, ph) in enumerate(R_or):
        R = orient("right", th, ps_, ph); palm = K.transform(R, tr - R @ sup_loc); qa = ik("right", palm, k, 3, MARGIN)
        if qa is None: nfail += 1; continue
        lk = hlinks("right", q_sup, palm); P = np.concatenate(list(lk.values()))
        out_.append(dict(or_=(th, ps_, ph), palm=palm, qa=qa, P=P, arm=PC._arm_points("right", qa), zfl=zmin(exempt_pts(lk, supp_exempt)), margin=float(K.arm_joint_margin(qa))))
    Rcache[key] = (out_, nfail); return Rcache[key]

# ---- (a) fingers-down pointing poses
CURLS = [(0.15, 0.3, 0.15), (0.5, 0.5, 0.3), (0.8, 0.7, 0.4), (1.1, 0.9, 0.5)]            # index (mcp_flex, pip, dip)
thumb_samples = []
for _ in range(150):
    q = dict(home_q)
    for j in ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip"]: q[j] = rng.uniform(*sl("left", j))
    thumb_samples.append({j: q[j] for j in ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip"]})
def pointing_q(curl, with_mid, thumb):
    q = tuck(dict(home_q), ["ring_finger", "pinky"] + ([] if with_mid else ["middle_finger"]))
    q["index_finger_mcp_flex"], q["index_finger_pip"], q["index_finger_dip"] = curl; q["index_finger_mcp_abd"] = 0.0
    if with_mid:
        q["middle_finger_mcp_flex"], q["middle_finger_pip"], q["middle_finger_dip"] = curl; q["middle_finger_mcp_abd"] = 0.0
    q.update(thumb); return clipq("left", q)
is_pointing_a = lambda with_mid: (lambda k: ("index_finger" in k or (with_mid and "middle_finger" in k)) and ("distal" in k or "tip_sensor" in k))

def left_cands_a(x, z):
    out_ = []; stat = dict(variants=0, ik_fail_015=0, ik_ok_005=0, ik_ok=0, floor_fail=0, pad_angles=[])
    tgt = np.array([x, YT, z])
    for k, (th, ps_, ph) in enumerate(L_or):
        R = orient("left", th, ps_, ph)
        for ci, curl in enumerate(CURLS):
            for with_mid in (False, True):
                # pick the thumb sample that keeps the non-pointing links highest above the pad contact point
                best = None
                for ts in thumb_samples[::3]:
                    q = pointing_q(curl, with_mid, ts); pad = pads("left", q)["index_finger"][0]
                    palm = K.transform(R, tgt - R @ to_w("left", pad)); lk = hlinks("left", q, palm)
                    sc = zmin(ptsof(lk, is_pointing_a(with_mid), inv=True))
                    if best is None or sc > best[0]: best = (sc, q, palm, lk)
                sc, q, palm, lk = best; stat["variants"] += 1
                qa = ik("left", palm, k, 4, MARGIN)
                if qa is None:
                    stat["ik_fail_015"] += 1
                    if ik("left", palm, k, 2, 0.05) is not None: stat["ik_ok_005"] += 1
                    continue
                stat["ik_ok"] += 1; P = np.concatenate(list(lk.values()))
                pn = pads("left", q)["index_finger"][1]; nw = (palm[:3, :3] @ (K.inv(Tmw["left"])[:3, :3] @ pn))
                ang = math.degrees(math.acos(float(np.clip(-nw[2], -1, 1))))        # pad normal vs straight down
                stat['pad_angles'].append(round(ang, 1)); zall = zmin(P); znp = zmin(ptsof(lk, is_pointing_a(with_mid), inv=True))
                if zall < FLOOR: stat["floor_fail"] += 1
                out_.append(dict(or_=(th, ps_, ph), curl=curl, set="index+middle" if with_mid else "index", depth_z=z, palm=palm, qa=qa, P=P, Pt=cKDTree(P), arm=PC._arm_points("left", qa),
                                 margin=float(K.arm_joint_margin(qa)), zall=zall, znon=znp, pad_normal_deg_from_down=round(ang, 1), q={j: round(v, 4) for j, v in q.items()}))
    return out_, stat

# ---- (b) pinch-and-press
def left_cands_b(x, z):
    out_ = []; stat = dict(variants=0, ik_fail_015=0, ik_ok_005=0, ik_ok=0, floor_fail=0, offender_links={})
    tgt = np.array([x, YT, z]); lk0 = None
    for k, (th, ps_, ph) in enumerate(L_or):
        R = orient("left", th, ps_, ph); palm = K.transform(R, tgt - R @ mid_w); stat["variants"] += 1
        qa = ik("left", palm, k, 4, MARGIN)
        if qa is None:
            stat["ik_fail_015"] += 1
            if ik("left", palm, k, 2, 0.05) is not None: stat["ik_ok_005"] += 1
            continue
        stat["ik_ok"] += 1; lk = hlinks("left", q_pinch, palm); P = np.concatenate(list(lk.values()))
        znon = zmin(ptsof(lk, is_pinching, inv=True)); zpin = zmin(ptsof(lk, is_pinching))
        if znon < FLOOR:
            stat["floor_fail"] += 1; off = min((k_ for k_ in lk if not is_pinching(k_)), key=lambda k_: zmin(lk[k_])); stat['offender_links'][off] = stat['offender_links'].get(off, 0) + 1
        out_.append(dict(or_=(th, ps_, ph), set="thumb+index pinch", depth_z=z, palm=palm, qa=qa, P=P, Pt=cKDTree(P), arm=PC._arm_points("left", qa),
                         margin=float(K.arm_joint_margin(qa)), zall=zmin(P), znon=znon, zpin=zpin))
    return out_, stat

def evaluate(name, gen, depths, floor_key):
    """floor_key: hull z used for the table check ('zall' strict for (a); 'znon' non-pinching for (b))."""
    R_all = {}; summary = []; pool = []
    for x in XS:
        for z in depths:
            Lc, st = gen(x, z); st = dict(st)
            Lok = [c for c in Lc if c[floor_key] >= FLOOR]
            if 'pad_angles' in st: pa = st.pop('pad_angles'); st['pad_angle_deg_min_med_max_of_IKok'] = [min(pa), float(np.median(pa)), max(pa)] if pa else None; st['n_pad_le_60'] = sum(a <= 60 for a in pa); st['n_pad_le_90'] = sum(a <= 90 for a in pa)
            cell = dict(x=x, depth_z=z, **st, left_alone_pass=len(Lok), left_alone_pass_strict_all_hull=sum(c["zall"] >= FLOOR for c in Lc))
            if name == "a_fingers_down": cell["left_alone_pass_pad_normal<=60deg"] = sum(c["pad_normal_deg_from_down"] <= 60 for c in Lok)
            cnt = dict(pairs=0, hh=0, la=0, ra=0, aa_among_survivors=0, aa_n=0, clear_all=0, full=0); n_R_ok = n_R_all = 0
            for (dx, dy) in OFFS:
                Rc, nf = right_cands(x, dx, dy); n_R_all += len(R_or); n_R_ok += len(Rc)
                Rok = [r for r in Rc if r["zfl"] >= FLOOR]; cnt["R_floor_fail"] = cnt.get("R_floor_fail", 0) + len(Rc) - len(Rok)
                for l in Lok:
                    for r in Rok:
                        cnt["pairs"] += 1
                        hh = float(l["Pt"].query(r["P"])[0].min()); la = PC._point_capsule_clearance(l["P"], r["arm"]); ra = PC._point_capsule_clearance(r["P"], l["arm"])
                        cnt["hh"] += hh < CLR; cnt["la"] += la < CLR; cnt["ra"] += ra < CLR
                        if min(hh, la, ra) < CLR: continue
                        aa = min(float(seg_seg_dist_np(l["arm"][i], l["arm"][j], r["arm"][k], r["arm"][m]) - ri - rj) for i, j, ri in PC.ARM_CAPS for k, m, rj in PC.ARM_CAPS)
                        cnt["aa_n"] += 1; cnt["aa_among_survivors"] += aa < CLR
                        if aa < CLR: continue
                        cnt["clear_all"] += 1; cnt["full"] += 1
                        pool.append(dict(x=x, depth_z=z, support_offset=[dx, dy], clr=min(hh, la, ra, aa), arm_margin=min(l["margin"], r["margin"]), left=l, right=r, clearances=dict(hand_hand=hh, left_hand_right_arm=la, right_hand_left_arm=ra, arm_arm=aa)))
            cell.update(right_cands_ik_ok=n_R_ok, right_cands_total=n_R_all, pairs=cnt)
            cell["full_frac_of_ik_ok_pairs"] = round(cnt["full"] / max(cnt["pairs"], 1), 4)
            cell["full_frac_of_all_enumerated"] = round(cnt["full"] / max(st["variants"] * n_R_all, 1), 5)
            summary.append(cell)
            print(f"[{name}] x={x} z={z}: L variants {st['variants']} IKok {st['ik_ok']} (ok@0.05 only +{st['ik_ok_005']}) leftalone {len(Lok)} | R ok {n_R_ok}/{n_R_all} | pairs {cnt['pairs']} hh_fail {cnt['hh']} la_fail {cnt['la']} ra_fail {cnt['ra']} aa_fail {cnt['aa_among_survivors']}/{cnt['aa_n']} FULL {cnt['full']}  {time.time()-t0:.0f}s", flush=True)
    return summary, pool

def pack(c, key_extra=()):
    l, r = c["left"], c["right"]
    d = dict(x=c["x"], depth_z=c["depth_z"], support_offset=c["support_offset"], clearance_min_m=round(c["clr"], 4), arm_margin_min_rad=round(c["arm_margin"], 3),
             clearances_m={k: round(v, 4) for k, v in c["clearances"].items()}, left=dict(or_tilt_psi_phi=l["or_"], hand_set=l["set"], arm_q=l["qa"].tolist(), arm_margin=round(l["margin"], 3), palm_xyz=l["palm"][:3, 3].round(4).tolist(),
             hull_min_z_all=round(l["zall"], 4), hull_min_z_nonpointing_or_nonpinching=round(l["znon"], 4)),
             right=dict(or_tilt_psi_phi=r["or_"], arm_q=r["qa"].tolist(), arm_margin=round(r["margin"], 3), palm_xyz=r["palm"][:3, 3].round(4).tolist(), support_hull_min_z_excl_fingertip=round(r["zfl"], 4)))
    for k in key_extra: d["left"][k] = l[k] if not isinstance(l[k], float) else round(l[k], 4)
    return d
rank = lambda c: -(min(c["clr"], 0.06) + 0.1 * min(c["arm_margin"], 0.5))
res = {}
sumA, poolA = evaluate("a_fingers_down", left_cands_a, DEPTH_A, "zall")
sumB, poolB = evaluate("b_pinch_and_press", left_cands_b, DEPTH_B, "znon")
sumB0, poolB0 = evaluate("b_ref_lifted_0.045", left_cands_b, (0.045,), "znon")
def tot(summary):
    t = dict(variants=0, ik_ok=0, left_alone=0, pairs=0, hh_fail=0, la_fail=0, ra_fail=0, aa_fail=0, aa_n=0, full=0, ik_fail_015=0, ik_ok_only_005=0, floor_fail=0, enumerated=0)
    for c in summary:
        t["variants"] += c["variants"]; t["ik_ok"] += c["ik_ok"]; t["left_alone"] += c["left_alone_pass"]; t["pairs"] += c["pairs"]["pairs"]; t["hh_fail"] += c["pairs"]["hh"]; t["la_fail"] += c["pairs"]["la"]
        t["ra_fail"] += c["pairs"]["ra"]; t["aa_fail"] += c["pairs"]["aa_among_survivors"]; t["aa_n"] += c["pairs"]["aa_n"]; t["full"] += c["pairs"]["full"]
        t["ik_fail_015"] += c["ik_fail_015"]; t["ik_ok_only_005"] += c["ik_ok_005"]; t["floor_fail"] += c["floor_fail"]; t["enumerated"] += c["variants"] * c["right_cands_total"]
    t["full_frac_of_ik_ok_pairs"] = round(t["full"] / max(t["pairs"], 1), 4); t["full_frac_of_all_enumerated"] = round(t["full"] / max(t["enumerated"], 1), 5); return t
def bests(pool, extra=()):
    allb = [pack(c, extra) for c in sorted(pool, key=rank)[:5]]
    per = {}
    for x in XS:
        for z in sorted({c["depth_z"] for c in pool}):
            sub = sorted([c for c in pool if c["x"] == x and c["depth_z"] == z], key=rank)[:2]
            if sub: per[f"x={x},z={z}"] = [pack(c, extra) for c in sub]
    return allb, per
def left_alone_best(Lfn_name):  # best arm-margin left-only poses are inside the summary; not stored separately
    return None
bA, perA = bests(poolA, ("curl", "pad_normal_deg_from_down", "q")); bB, perB = bests(poolB); bB0, perB0 = bests(poolB0)
# pad-normal-gated count for (a)
pad_ok = sum(1 for c in poolA if c["left"]["pad_normal_deg_from_down"] <= 60)
json.dump(dict(
    config=dict(margin_rad=MARGIN, clearance_m=CLR, floor_m=FLOOR, xs=XS, target_y=YT, left_tilts=TILTS, n_left_orient=len(L_or), n_right_orient=len(R_or), support_offsets=OFFS, curls_index_mcp_pip_dip=CURLS,
                note="pairs = IK-ok(margin>=0.15, both arms) x floor-ok left x floor-ok right support (excl. support fingertip); hh/la/ra/aa fail counts are independent for hh/la/ra, aa counted only among pairs passing hh/la/ra"),
    a_fingers_down=dict(totals=tot(sumA), full_with_pad_normal_le_60deg=pad_ok, per_cell=sumA, best5=bA, best2_per_cell=perA),
    b_pinch_and_press=dict(totals=tot(sumB), per_cell=sumB, best5=bB, best2_per_cell=perB, reference_lift_045=dict(totals=tot(sumB0), per_cell=sumB0, best5=bB0)),
), open(here / "press_alt.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o) if isinstance(o, (np.floating,)) else str(o))
print("TOTAL a", tot(sumA)); print("TOTAL b", tot(sumB)); print("TOTAL b0.045", tot(sumB0)); print("a full w/ pad normal<=60deg:", pad_ok)
print("WROTE", here / "press_alt.json", f"{time.time()-t0:.0f}s")
