import os, re, time, math, tempfile
from pathlib import Path
import numpy as np
import trimesh
import uipc

ASSETS = Path("/root/autodl-tmp/qll/uipc_drawstring/assets/drawstring_bag")
OUT_DIR = Path("/root/autodl-tmp/qll/uipc_drawstring/runs/smoke_v6")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_drawstring_usda(path: Path):
    txt = path.read_text(encoding="utf-8")
    out = {}
    cur = None
    for line in txt.splitlines():
        m = re.match(r'\s*(?:def\s+\w+|over)\s+"([^"]+)"', line)
        if m and m.group(1) in ("shell", "cord_a", "cord_b"):
            cur = m.group(1)
            out.setdefault(cur, {})
        if cur is None:
            continue
        for key in ("points", "faceVertexIndices", "tetVertexIndices"):
            if re.search(rf"\b{re.escape(key)}\s*=\s*\[", line):
                nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line.split("=", 1)[1])
                if key == "points":
                    out[cur][key] = np.array([float(x) for x in nums], dtype=np.float64).reshape(-1, 3)
                elif key == "tetVertexIndices":
                    out[cur][key] = np.array([int(x) for x in nums], dtype=np.int32).reshape(-1, 4)
                else:
                    out[cur][key] = np.array([int(x) for x in nums], dtype=np.int32).reshape(-1, 3)
    return out


def rotate_bag_upright(pts: np.ndarray, z_offset: float = 0.016, scale: float = 1.05) -> np.ndarray:
    p = np.empty_like(pts)
    p[:, 0] = (pts[:, 2] - 0.1269) * scale
    p[:, 1] = pts[:, 1] * scale
    p[:, 2] = (0.1035 - pts[:, 0]) * scale + z_offset
    return p


def make_hollow_bin_mesh(r_in_bot=0.142, r_in_top=0.152, wall=0.009, floor_h=0.010, height=0.205, n_seg=32):
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    verts = [[0.0, 0.0, 0.0], [0.0, 0.0, floor_h]]
    rings = [
        (r_in_bot + wall, 0.0),
        (r_in_top + wall, height),
        (r_in_top, height),
        (r_in_bot, floor_h),
    ]
    ring_start = []
    for r, z in rings:
        ring_start.append(len(verts))
        for j in range(n_seg):
            verts.append([r * ca[j], r * sa[j], z])
    verts = np.array(verts, dtype=np.float64)
    faces = []
    s0, s1, s2, s3 = ring_start
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([0, s0 + jn, s0 + j])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([s0 + j, s0 + jn, s1 + jn])
        faces.append([s0 + j, s1 + jn, s1 + j])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([s1 + j, s1 + jn, s2 + jn])
        faces.append([s1 + j, s2 + jn, s2 + j])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([s2 + j, s2 + jn, s3 + jn])
        faces.append([s2 + j, s3 + jn, s3 + j])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([1, s3 + j, s3 + jn])
    faces = np.array(faces, dtype=np.int32)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    assert tm.is_watertight
    if tm.volume < 0:
        faces = faces[:, [0, 2, 1]]
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    return np.asarray(tm.vertices, dtype=np.float64), np.asarray(tm.faces, dtype=np.int32)


def make_box_mesh(hx, hy, hz):
    tm = trimesh.creation.box(extents=[2 * hx, 2 * hy, 2 * hz])
    return np.asarray(tm.vertices, dtype=np.float64), np.asarray(tm.faces, dtype=np.int32)


def make_cylinder_mesh(r, h, sections=20):
    tm = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    verts = np.asarray(tm.vertices, dtype=np.float64).copy()
    verts[:, 2] += 0.5 * h
    return verts, np.asarray(tm.faces, dtype=np.int32)


def main():
    uipc.Logger.set_level(uipc.Logger.Level.Warn)
    bag = parse_drawstring_usda(ASSETS / "drawstring_bag.usda")

    scale = 1.05
    z_bag = 0.016
    shell_v = rotate_bag_upright(bag["shell"]["points"], z_offset=z_bag, scale=scale)
    shell_f = bag["shell"]["faceVertexIndices"].astype(np.int32)
    cord_a_raw = bag["cord_a"]["points"] + np.array([-0.020260160756878087, 0.0, 0.0])
    cord_b_raw = bag["cord_b"]["points"] + np.array([-0.024445782229996715, 0.0, 0.0])
    cord_a_v = rotate_bag_upright(cord_a_raw, z_offset=z_bag, scale=scale)
    cord_a_t = bag["cord_a"]["tetVertexIndices"].astype(np.int32)
    cord_b_v = rotate_bag_upright(cord_b_raw, z_offset=z_bag, scale=scale)
    cord_b_t = bag["cord_b"]["tetVertexIndices"].astype(np.int32)

    # Identify exact pull-tab slice indices (highest Z vertices on cord_a and cord_b!)
    ca_centers0 = cord_a_v[0::7]
    cb_centers0 = cord_b_v[0::7]
    tab_a_slices = np.argsort(ca_centers0[:, 2])[-5:]  # top 5 slices of pull-tab A
    tab_b_slices = np.argsort(cb_centers0[:, 2])[-5:]  # top 5 slices of pull-tab B
    print("tab_a_slices:", sorted(tab_a_slices.tolist()), "init center:", ca_centers0[tab_a_slices].mean(0).round(4), flush=True)
    print("tab_b_slices:", sorted(tab_b_slices.tolist()), "init center:", cb_centers0[tab_b_slices].mean(0).round(4), flush=True)

    # Identify true bag mouth ring vertices (top 76 vertices of shell by initial Z)
    mouth_idx = np.argsort(shell_v[:, 2])[-76:]
    init_mouth_span = float(np.linalg.norm(shell_v[mouth_idx, :2].max(0) - shell_v[mouth_idx, :2].min(0)))

    dt = 1.0 / 30.0
    cfg = uipc.core.Scene.default_config()
    cfg["dt"] = dt
    cfg["gravity"] = [[0.0], [0.0], [-9.81]]
    cfg["contact"]["d_hat"] = 0.0009 * scale
    cfg["contact"]["friction"]["enable"] = 1
    cfg["sanity_check"]["enable"] = 1
    cfg["linear_system"]["solver"] = "fused_pcg"
    cfg["linear_system"]["tol_rate"] = 1.0e-6
    cfg["linear_system"]["check_interval"] = 50
    cfg["linear_system"]["fused_pcg"]["graph_enable"] = 1
    cfg["linear_system"]["fused_pcg"]["fused_preconditioner_enable"] = 1
    cfg["linear_system"]["abd_full_block_preconditioner"] = 0
    cfg["newton"]["max_iter"] = 8
    cfg["newton"]["semi_implicit"]["enable"] = 1
    cfg["newton"]["semi_implicit"]["beta_tol"] = 1.0e-2

    scene = uipc.core.Scene(cfg)
    abd = uipc.constitution.AffineBodyConstitution()
    snh = uipc.constitution.StableNeoHookean()
    shell_c = uipc.constitution.NeoHookeanShell()
    bend_c = uipc.constitution.DiscreteShellBending()
    soft_xform = uipc.constitution.SoftTransformConstraint()
    for c in (abd, snh, shell_c, bend_c, soft_xform):
        scene.constitution_tabular().insert(c)

    ctab = scene.contact_tabular()
    ctab.default_model(friction_rate=0.45, resistance=1.0e9, enable=True)
    el_default = ctab.default_element()
    el_shell = ctab.create("shell")
    el_cord = ctab.create("cord")
    el_grip = ctab.create("gripper")

    # Realistic friction: low plastic-on-plastic inside hem channel (0.12), high rubber-on-cord (2.0)
    ctab.insert(el_shell, el_cord, friction_rate=0.12, resistance=1.0e9, enable=True)
    ctab.insert(el_shell, el_shell, friction_rate=0.35, resistance=1.0e9, enable=True)
    ctab.insert(el_shell, el_default, friction_rate=0.40, resistance=1.0e9, enable=True)
    ctab.insert(el_cord, el_cord, friction_rate=0.20, resistance=1.0e9, enable=True)
    ctab.insert(el_cord, el_default, friction_rate=0.35, resistance=1.0e9, enable=True)
    ctab.insert(el_grip, el_cord, friction_rate=2.00, resistance=1.0e9, enable=True)
    ctab.insert(el_grip, el_shell, friction_rate=0.50, resistance=1.0e9, enable=True)
    ctab.insert(el_grip, el_default, friction_rate=0.30, resistance=1.0e9, enable=False)
    ctab.insert(el_grip, el_grip, friction_rate=0.0, resistance=1.0e9, enable=False)

    objs = scene.objects()
    objs.create("ground").geometries().create(uipc.geometry.ground(-0.002, np.array([0.0, 0.0, 1.0])))

    # Static hollow trash bin (height=0.200m so bag mouth starts right above rim!)
    bin_v, bin_f = make_hollow_bin_mesh(r_in_bot=0.142, r_in_top=0.152, wall=0.009, floor_h=0.010, height=0.200, n_seg=32)
    bin_m = uipc.geometry.trimesh(bin_v, bin_f)
    uipc.geometry.label_surface(bin_m)
    abd.apply_to(bin_m, kappa=1.0e8, mass_density=1000.0)
    uipc.view(bin_m.instances().find(uipc.builtin.is_fixed))[:] = 1
    el_default.apply_to(bin_m)
    objs.create("trash_bin").geometries().create(bin_m)

    # Cloth bag shell
    sh_m = uipc.geometry.trimesh(shell_v, shell_f)
    uipc.geometry.label_surface(sh_m)
    lame_2d = uipc.constitution.ElasticModuli2D.lame(21428.57, 5357.14)
    shell_c.apply_to(sh_m, moduli=lame_2d, mass_density=1237.4, thickness=0.0012 * scale)
    bend_c.apply_to(sh_m, bending_stiffness=0.05)
    el_shell.apply_to(sh_m)
    uipc.view(sh_m.meta().find("self_collision"))[0] = 1
    uipc.geometry.mesh_partition(sh_m, 16)
    objs.create("bag_shell").geometries().create(sh_m)

    # Dual 3D volumetric tet cords
    lame_3d = uipc.constitution.ElasticModuli.youngs_poisson(4.0e6 * (scale ** 2), 0.45)
    for cname, cv, ct in [("cord_a", cord_a_v, cord_a_t), ("cord_b", cord_b_v, cord_b_t)]:
        cm = uipc.geometry.tetmesh(cv, ct)
        uipc.geometry.label_surface(cm)
        snh.apply_to(cm, moduli=lame_3d, mass_density=1649.8)
        el_cord.apply_to(cm)
        uipc.view(cm.meta().find("self_collision"))[0] = 1
        uipc.geometry.mesh_partition(cm, 16)
        objs.create(cname).geometries().create(cm)

    # Two rigid bottles/cups inside the bag
    cup_v, cup_f = make_cylinder_mesh(r=0.036, h=0.105, sections=20)
    cup_vol = float(trimesh.Trimesh(cup_v, cup_f).volume)
    cup_density = 0.045 / cup_vol
    cup_init_pos = [np.array([-0.040, 0.022, 0.065]), np.array([0.042, -0.024, 0.065])]
    for bi, pos0 in enumerate(cup_init_pos):
        bm = uipc.geometry.trimesh(cup_v, cup_f)
        uipc.geometry.label_surface(bm)
        abd.apply_to(bm, kappa=1.0e8, mass_density=cup_density)
        el_default.apply_to(bm)
        T = np.eye(4)
        T[:3, 3] = pos0
        uipc.view(bm.transforms())[0] = T
        objs.create(f"trash_{bi}").geometries().create(bm)

    # Four kinematic parallel-jaw gripper finger pads (close along X around Y-Z pull-tabs!)
    pad_hx, pad_hy, pad_hz = 0.005, 0.022, 0.016
    pad_v, pad_f = make_box_mesh(pad_hx, pad_hy, pad_hz)
    pad_vol = 8 * pad_hx * pad_hy * pad_hz

    L_home = np.array([0.0, +0.125, 0.34])
    R_home = np.array([0.0, -0.125, 0.34])
    open_gap = 0.056

    kin_targets = {}
    animator = scene.animator()

    def make_cb(name):
        def _cb(info):
            geom = info.geo_slots()[0].geometry()
            uipc.view(geom.instances().find(uipc.builtin.is_constrained))[0] = 1
            uipc.view(geom.instances().find(uipc.builtin.aim_transform))[:] = kin_targets[name]
        return _cb

    for jname, jpos in [
        ("L_jaw_neg", L_home + np.array([-(0.5 * open_gap + pad_hx), 0.0, 0.0])),
        ("L_jaw_pos", L_home + np.array([+(0.5 * open_gap + pad_hx), 0.0, 0.0])),
        ("R_jaw_neg", R_home + np.array([-(0.5 * open_gap + pad_hx), 0.0, 0.0])),
        ("R_jaw_pos", R_home + np.array([+(0.5 * open_gap + pad_hx), 0.0, 0.0])),
    ]:
        jm = uipc.geometry.trimesh(pad_v, pad_f)
        uipc.geometry.label_surface(jm)
        abd.apply_to(jm, kappa=1.0e8, mass_density=0.5 / pad_vol)
        soft_xform.apply_to(jm, strength_ratio=[1000.0, 1000.0])
        el_grip.apply_to(jm)
        T = np.eye(4)
        T[:3, 3] = jpos
        uipc.view(jm.transforms())[0] = T
        kin_targets[jname] = T.copy()
        jobj = objs.create(jname)
        jobj.geometries().create(jm)
        animator.insert(jobj, make_cb(jname))

    ws_tmp = tempfile.mkdtemp(prefix="uipc_smoke6_")
    t_init0 = time.perf_counter()
    engine = uipc.core.Engine("cuda", ws_tmp)
    world = uipc.core.World(engine)
    world.init(scene)
    print(f"World initialized on CUDA in {time.perf_counter()-t_init0:.2f}s!", flush=True)

    abd_feat = world.features().find(uipc.core.AffineBodyStateAccessorFeature)
    abd_geom = abd_feat.create_geometry()
    abd_geom.instances().create(uipc.builtin.transform, np.eye(4, dtype=np.float64))
    fem_feat = world.features().find(uipc.core.FiniteElementStateAccessorFeature)
    fem_geom = fem_feat.create_geometry()
    fem_geom.vertices().create(uipc.builtin.position, np.zeros(3, dtype=np.float64))

    def set_grippers(L_pos, L_gap, R_pos, R_gap):
        for sign, nm in [(-1.0, "L_jaw_neg"), (+1.0, "L_jaw_pos")]:
            T = np.eye(4)
            T[:3, 3] = L_pos + np.array([sign * (0.5 * L_gap + pad_hx), 0.0, 0.0])
            kin_targets[nm] = T
        for sign, nm in [(-1.0, "R_jaw_neg"), (+1.0, "R_jaw_pos")]:
            T = np.eye(4)
            T[:3, 3] = R_pos + np.array([sign * (0.5 * R_gap + pad_hx), 0.0, 0.0])
            kin_targets[nm] = T

    def lerp(a, b, u):
        u = max(0.0, min(1.0, u))
        s = u * u * (3.0 - 2.0 * u)
        return a + (b - a) * s

    # Grab immediately BEFORE bag collapses completely, OR track live cord_a/cord_b pull-tabs!
    # Step 0..20: let bottles settle while jaws track live cord_a & cord_b pull-tab centroids!
    N_STEPS = 270
    rec_fem, rec_abd, step_ms = [], [], []
    L_grasp = None
    R_grasp = None
    pinch_gap = 0.0020  # 2.0 mm gap -> tightly pinches 2.0mm diam tet cord + 0.945mm d_hat barrier!

    for step in range(N_STEPS):
        if step == 0:
            Lp, Rp, Lg, Rg, phase = L_home, R_home, open_gap, open_gap, "settle"
        else:
            # Live pull-tab positions from previous frame!
            ca_live = rec_fem[-1][1201:1642][0::7]
            cb_live = rec_fem[-1][1642:2083][0::7]
            tab_a_pos = ca_live[tab_a_slices].mean(axis=0).astype(np.float64)
            tab_b_pos = cb_live[tab_b_slices].mean(axis=0).astype(np.float64)

            if step < 25:
                # Smoothly descend to LIVE pull-tabs while open!
                u = step / 24.0
                Lp = lerp(L_home, tab_a_pos, u)
                Rp = lerp(R_home, tab_b_pos, u)
                Lg = Rg = open_gap
                phase = "approach"
                L_grasp = tab_a_pos.copy()
                R_grasp = tab_b_pos.copy()
            elif step < 45:
                # Track live pull-tabs while closing jaws onto the 3D tet cords!
                u = (step - 25) / 20.0
                L_grasp = 0.7 * L_grasp + 0.3 * tab_a_pos
                R_grasp = 0.7 * R_grasp + 0.3 * tab_b_pos
                Lp, Rp = L_grasp, R_grasp
                Lg = Rg = lerp(open_gap, pinch_gap, u)
                phase = "grasp"
            elif step < 95:
                # CINCH: pull cord_a (+Y) and cord_b (-Y) strongly outward (+-0.13m) & up (+0.18m)!
                u = (step - 45) / 50.0
                L_cinch = np.array([0.0, L_grasp[1] + 0.14, 0.32])
                R_cinch = np.array([0.0, R_grasp[1] - 0.14, 0.32])
                Lp = lerp(L_grasp, L_cinch, u)
                Rp = lerp(R_grasp, R_cinch, u)
                Lg = Rg = pinch_gap
                phase = "cinch"
            elif step < 145:
                # LIFT cleanly out of 20 cm bin!
                u = (step - 95) / 50.0
                L_cinch = np.array([0.0, L_grasp[1] + 0.14, 0.32])
                R_cinch = np.array([0.0, R_grasp[1] - 0.14, 0.32])
                L_lift = np.array([0.0, +0.20, 0.56])
                R_lift = np.array([0.0, -0.20, 0.56])
                Lp = lerp(L_cinch, L_lift, u)
                Rp = lerp(R_cinch, R_lift, u)
                Lg = Rg = pinch_gap
                phase = "lift"
            elif step < 195:
                # CARRY horizontally to target zone X = +0.36 m!
                u = (step - 145) / 50.0
                Lp = lerp(np.array([0.0, +0.20, 0.56]), np.array([0.36, +0.20, 0.56]), u)
                Rp = lerp(np.array([0.0, -0.20, 0.56]), np.array([0.36, -0.20, 0.56]), u)
                Lg = Rg = pinch_gap
                phase = "carry"
            elif step < 235:
                # LOWER gently onto table at X = +0.36 m!
                u = (step - 195) / 40.0
                Lp = lerp(np.array([0.36, +0.20, 0.56]), np.array([0.36, +0.18, 0.25]), u)
                Rp = lerp(np.array([0.36, -0.20, 0.56]), np.array([0.36, -0.18, 0.25]), u)
                Lg = Rg = pinch_gap
                phase = "place"
            else:
                # OPEN JAWS & RELEASE!
                u = (step - 235) / 15.0
                dz_ret = 0.08 * min(1.0, max(0.0, (step - 245) / 20.0))
                Lp = np.array([0.36, +0.18, 0.25 + dz_ret])
                Rp = np.array([0.36, -0.18, 0.25 + dz_ret])
                Lg = Rg = lerp(pinch_gap, 0.060, u)
                phase = "release"

        set_grippers(Lp, Lg, Rp, Rg)
        t0 = time.perf_counter()
        world.advance()
        world.retrieve()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        step_ms.append(dt_ms)

        fem_feat.copy_to(fem_geom)
        abd_feat.copy_to(abd_geom)
        fpos = np.array(fem_geom.vertices().find(uipc.builtin.position).view()).reshape(-1, 3).astype(np.float32)
        atrf = np.array(abd_geom.instances().find(uipc.builtin.transform).view()).reshape(-1, 4, 4).astype(np.float32)
        rec_fem.append(fpos)
        rec_abd.append(atrf)

        if step in (0, 24, 44, 94, 144, 194, 234, 269) or step % 30 == 0:
            sh = fpos[:1201]
            ca = fpos[1201:1642][0::7][tab_a_slices].mean(0)
            cb = fpos[1642:2083][0::7][tab_b_slices].mean(0)
            t0p = atrf[1, :3, 3]
            t1p = atrf[2, :3, 3]
            m_span = float(np.linalg.norm(sh[mouth_idx, :2].max(0) - sh[mouth_idx, :2].min(0)))
            print(
                f"step={step:3d} [{phase:8s}] {dt_ms:5.1f}ms | bag_z=[{sh[:,2].min():.3f},{sh[:,2].max():.3f}] "
                f"bag_x={sh[:,0].mean():+.3f} mouth={m_span*1000:5.1f}mm ({m_span/init_mouth_span*100:4.1f}%) | "
                f"tabA_z={ca[2]:.3f} tabB_z={cb[2]:.3f} | "
                f"cup0=({t0p[0]:+.2f},{t0p[1]:+.2f},{t0p[2]:.2f}) cup1=({t1p[0]:+.2f},{t1p[1]:+.2f},{t1p[2]:.2f})",
                flush=True,
            )

    arr_ms = np.array(step_ms)
    print(f"=== TIMING SUMMARY ({N_STEPS} steps) ===", flush=True)
    print(
        f"  mean={arr_ms.mean():.1f} ms/step ({1000.0/arr_ms.mean():.1f} FPS) | "
        f"median={np.median(arr_ms):.1f} ms | p95={np.percentile(arr_ms,95):.1f} ms | "
        f"max={arr_ms.max():.1f} ms | total={arr_ms.sum()/1000:.2f}s",
        flush=True,
    )

    np.savez_compressed(
        OUT_DIR / "smoke_v6_traj.npz",
        fem_pos=np.stack(rec_fem, axis=0),
        abd_xform=np.stack(rec_abd, axis=0),
        shell_f=shell_f,
        cord_a_t=cord_a_t,
        cord_b_t=cord_b_t,
        bin_v=bin_v.astype(np.float32),
        bin_f=bin_f,
        cup_v=cup_v.astype(np.float32),
        cup_f=cup_f,
        pad_v=pad_v.astype(np.float32),
        pad_f=pad_f,
        step_ms=arr_ms,
    )

    # Render a 2x3 3D diagnostic storyboard PNG directly!
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(16, 9.5), dpi=130)
    key_steps = [
        (24, "Approach (t=0.8s)"),
        (44, "Grasp Cords (t=1.5s)"),
        (94, "Cinch Mouth (t=3.1s)"),
        (144, "Lift Out of Bin (t=4.8s)"),
        (194, "Carry to Pad (t=6.5s)"),
        (269, "Placed & Released (t=9.0s)"),
    ]
    for idx, (st, title) in enumerate(key_steps, 1):
        ax = fig.add_subplot(2, 3, idx, projection="3d")
        fp = rec_fem[st]
        af = rec_abd[st]
        sh = fp[:1201]
        ca = fp[1201:1642]
        cb = fp[1642:2083]
        # Bin wireframe
        ax.scatter(bin_v[:, 0], bin_v[:, 1], bin_v[:, 2], s=3, c="#64748b", alpha=0.35)
        # Bag shell
        tris = sh[shell_f[::2]]
        poly = Poly3DCollection(tris, facecolor="#60a5fa", edgecolor="#2563eb", linewidth=0.15, alpha=0.55)
        ax.add_collection3d(poly)
        # Cords
        ax.scatter(ca[0::7, 0], ca[0::7, 1], ca[0::7, 2], s=14, c="#f97316", label="cord_a")
        ax.scatter(cb[0::7, 0], cb[0::7, 1], cb[0::7, 2], s=14, c="#ef4444", label="cord_b")
        # Cups (ABD rows 1, 2)
        for bi, col in [(1, "#facc15"), (2, "#22c55e")]:
            T = af[bi]
            cv_w = cup_v @ T[:3, :3].T + T[:3, 3]
            cpoly = Poly3DCollection(cv_w[cup_f], facecolor=col, edgecolor="#334155", linewidth=0.2, alpha=0.9)
            ax.add_collection3d(cpoly)
        # Gripper jaws (ABD rows 3, 4, 5, 6)
        for ji in range(3, 7):
            T = af[ji]
            jv_w = pad_v @ T[:3, :3].T + T[:3, 3]
            jpoly = Poly3DCollection(jv_w[pad_f], facecolor="#334155", edgecolor="#0f172a", linewidth=0.2, alpha=0.85)
            ax.add_collection3d(jpoly)
        ax.set_xlim(-0.22, 0.55)
        ax.set_ylim(-0.35, 0.35)
        ax.set_zlim(0.0, 0.65)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.view_init(elev=22, azim=-55)
    plt.tight_layout()
    out_png = OUT_DIR / "smoke_v6_storyboard.png"
    fig.savefig(out_png)
    print("Saved storyboard:", out_png, flush=True)


if __name__ == "__main__":
    main()
