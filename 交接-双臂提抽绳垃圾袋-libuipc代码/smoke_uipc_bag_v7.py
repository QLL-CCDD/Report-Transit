import os, re, time, math, tempfile
from pathlib import Path
import numpy as np
import trimesh
import uipc

ASSETS = Path("/root/autodl-tmp/qll/uipc_drawstring/assets/drawstring_bag")
OUT_DIR = Path("/root/autodl-tmp/qll/uipc_drawstring/runs/smoke_v7")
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


def make_hollow_bin_mesh(r_in_bot=0.130, r_in_top=0.140, wall=0.009, floor_h=0.010, height=0.185, n_seg=32):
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


def find_contiguous_apex_slices(cord_centers: np.ndarray, sign_y: float, half_win: int = 2) -> np.ndarray:
    """Find the continuous pull-tab apex slice (highest Z on the +Y or -Y cutout side) and neighbors."""
    n = len(cord_centers)
    # Score combines high Z and outward |Y| on the target side
    score = cord_centers[:, 2] + 0.35 * sign_y * cord_centers[:, 1]
    apex = int(np.argmax(score))
    return np.array([(apex + k) % n for k in range(-half_win, half_win + 1)], dtype=np.int32)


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

    ca_centers0 = cord_a_v[0::7]
    cb_centers0 = cord_b_v[0::7]
    tab_a_slices = find_contiguous_apex_slices(ca_centers0, +1.0, half_win=2)
    tab_b_slices = find_contiguous_apex_slices(cb_centers0, -1.0, half_win=2)
    print("tab_a_slices:", tab_a_slices.tolist(), "init:", ca_centers0[tab_a_slices].mean(0).round(4), flush=True)
    print("tab_b_slices:", tab_b_slices.tolist(), "init:", cb_centers0[tab_b_slices].mean(0).round(4), flush=True)

    # Scene setup (GenieSim exact parameters)
    cfg = uipc.Scene.default_config()
    cfg["dt"] = 1.0 / 30.0
    cfg["gravity"] = [[0.0], [0.0], [-9.81]]
    cfg["contact"]["enable"] = 1
    cfg["contact"]["d_hat"] = 0.0009 * scale
    cfg["contact"]["friction"]["enable"] = 1
    cfg["newton"]["max_iter"] = 8
    cfg["newton"]["semi_implicit"]["enable"] = 1
    cfg["newton"]["semi_implicit"]["beta_tol"] = 1.0e-3
    cfg["linear_system"]["solver"] = "fused_pcg"
    cfg["linear_system"]["tol_rate"] = 1.0e-5
    cfg["linear_system"]["check_interval"] = 50
    cfg["linear_system"]["graph_enable"] = 1
    cfg["linear_system"]["fused_preconditioner_enable"] = 1
    cfg["linear_system"]["abd_full_block_preconditioner"] = 0
    cfg["sanity_check"]["enable"] = 1
    cfg["sanity_check"]["mode"] = "normal"

    scene = uipc.Scene(cfg)
    ct = scene.contact_tabular()
    ct.default_model(0.35, 1.0e9)
    el_shell = ct.create("shell")
    el_cord = ct.create("cord")
    el_bin = ct.create("bin")
    el_trash = ct.create("trash")
    el_grip = ct.create("gripper")

    # Realistic pairwise friction: low sliding friction inside hem channel, high rubber grip on cords!
    ct.insert(el_shell, el_cord, friction_rate=0.10, resistance=1.0e9)
    ct.insert(el_grip, el_cord, friction_rate=2.5, resistance=1.0e9)
    ct.insert(el_grip, el_shell, friction_rate=0.8, resistance=1.0e9)
    ct.insert(el_grip, el_grip, friction_rate=0.0, resistance=1.0e9, enable=False)
    ct.insert(el_grip, el_bin, friction_rate=0.1, resistance=1.0e9, enable=False)
    ct.insert(el_shell, el_bin, friction_rate=0.25, resistance=1.0e9)
    ct.insert(el_trash, el_shell, friction_rate=0.45, resistance=1.0e9)
    ct.insert(el_trash, el_trash, friction_rate=0.40, resistance=1.0e9)

    # Ground plane slightly below bin bottom (z = -0.002)
    ground_obj = scene.objects().create("ground")
    ground_geom = uipc.geometry.ground(height=-0.002, N=[0.0, 0.0, 1.0])
    ct.default_element().apply_to(ground_geom)
    ground_obj.geometries().create(ground_geom)

    abd = uipc.constitution.AffineBodyConstitution()
    soft_xform = uipc.constitution.SoftTransformConstraint()

    # Static hollow bin (height=0.185m, inner top radius=0.140m)
    bin_v, bin_f = make_hollow_bin_mesh(r_in_bot=0.130, r_in_top=0.140, wall=0.009, floor_h=0.010, height=0.185)
    bin_obj = scene.objects().create("trash_bin")
    bin_sc = uipc.geometry.trimesh(bin_v, bin_f)
    uipc.geometry.label_surface(bin_sc)
    abd.apply_to(bin_sc, kappa=1.0e8)
    el_bin.apply_to(bin_sc)
    uipc.view(bin_sc.instances().find(uipc.builtin.is_fixed))[:] = 1
    bin_obj.geometries().create(bin_sc)

    # Bag shell (GenieSim NeoHookeanShell + DiscreteShellBending)
    shell_c = uipc.constitution.NeoHookeanShell()
    bend_c = uipc.constitution.DiscreteShellBending()
    shell_obj = scene.objects().create("bag_shell")
    shell_sc = uipc.geometry.trimesh(shell_v, shell_f)
    uipc.geometry.label_surface(shell_sc)
    shell_sc.meta().create(uipc.builtin.self_collision, 1)
    shell_c.apply_to(
        shell_sc,
        uipc.constitution.ElasticModuli2D.lame(21428.57, 5357.14),
        mass_density=1237.4,
        thickness=0.0012 * scale,
    )
    bend_c.apply_to(shell_sc, bending_stiffness=0.05)
    uipc.geometry.mesh_partition(shell_sc, 16)
    el_shell.apply_to(shell_sc)
    shell_obj.geometries().create(shell_sc)

    # Dual 3D volumetric tet cords (GenieSim StableNeoHookean; slightly stiffer 8e6 for crisp cinch/lift)
    snh = uipc.constitution.StableNeoHookean()
    E_cord = 8.0e6 * (scale ** 2)
    for cname, cv, ctets in [("cord_a", cord_a_v, cord_a_t), ("cord_b", cord_b_v, cord_b_t)]:
        cobj = scene.objects().create(cname)
        csc = uipc.geometry.tetmesh(cv, ctets)
        uipc.geometry.label_surface(csc)
        uipc.geometry.label_triangle_orient(csc)
        csc.meta().create(uipc.builtin.self_collision, 1)
        snh.apply_to(
            csc,
            uipc.constitution.ElasticModuli.youngs_poisson(E_cord, 0.45),
            mass_density=1649.8,
        )
        uipc.geometry.mesh_partition(csc, 16)
        el_cord.apply_to(csc)
        cobj.geometries().create(csc)

    # 2 dynamic rigid trash cups inside bag (45 g each)
    cup_v, cup_f = make_cylinder_mesh(0.032, 0.085, sections=20)
    cup_vol = math.pi * (0.032 ** 2) * 0.085
    cup_density = 0.045 / cup_vol
    for idx, pos in enumerate([(-0.038, +0.018, 0.068), (+0.038, -0.018, 0.068)]):
        tobj = scene.objects().create(f"trash_{idx}")
        tsc = uipc.geometry.trimesh(cup_v, cup_f)
        uipc.geometry.label_surface(tsc)
        abd.apply_to(tsc, kappa=1.0e8, mass_density=cup_density)
        el_trash.apply_to(tsc)
        xform = np.eye(4, dtype=np.float64)
        xform[:3, 3] = pos
        uipc.view(tsc.instances().find(uipc.builtin.transform))[0] = xform
        tobj.geometries().create(tsc)

    # 4 kinematic PiPER X-sized rubber finger pads (left +/-X jaws on cord_a, right +/-X jaws on cord_b)
    # Pad dimensions: 10mm thick (X) x 30mm wide (Y) x 30mm tall (Z)
    pad_hx, pad_hy, pad_hz = 0.005, 0.015, 0.015
    pad_v, pad_f = make_box_mesh(pad_hx, pad_hy, pad_hz)
    L_home = np.array([0.0, +0.13, 0.30], dtype=np.float64)
    R_home = np.array([0.0, -0.13, 0.30], dtype=np.float64)
    open_gap = 0.044

    jaw_targets = {}
    jaw_specs = [
        ("jaw_L_neg", L_home + np.array([-(pad_hx + open_gap * 0.5), 0.0, 0.0])),
        ("jaw_L_pos", L_home + np.array([+(pad_hx + open_gap * 0.5), 0.0, 0.0])),
        ("jaw_R_neg", R_home + np.array([-(pad_hx + open_gap * 0.5), 0.0, 0.0])),
        ("jaw_R_pos", R_home + np.array([+(pad_hx + open_gap * 0.5), 0.0, 0.0])),
    ]
    for jname, jpos in jaw_specs:
        jobj = scene.objects().create(jname)
        jsc = uipc.geometry.trimesh(pad_v, pad_f)
        uipc.geometry.label_surface(jsc)
        abd.apply_to(jsc, kappa=1.0e8, mass_density=2000.0)
        soft_xform.apply_to(jsc, strength_ratio=[1500.0, 1500.0])
        el_grip.apply_to(jsc)
        xform = np.eye(4, dtype=np.float64)
        xform[:3, 3] = jpos
        uipc.view(jsc.instances().find(uipc.builtin.transform))[0] = xform
        jobj.geometries().create(jsc)
        jaw_targets[jname] = xform.copy()

        def make_cb(name):
            def _cb(info):
                for gslot in info.geo_slots():
                    g = gslot.geometry()
                    uipc.view(g.instances().find(uipc.builtin.is_constrained))[:] = 1
                    uipc.view(g.instances().find(uipc.builtin.aim_transform))[0] = jaw_targets[name]
            return _cb

        scene.animator().insert(jobj, make_cb(jname))

    def set_grippers(L_pos, L_gap, R_pos, R_gap):
        for name, pos, sgn, gap in [
            ("jaw_L_neg", L_pos, -1.0, L_gap),
            ("jaw_L_pos", L_pos, +1.0, L_gap),
            ("jaw_R_neg", R_pos, -1.0, R_gap),
            ("jaw_R_pos", R_pos, +1.0, R_gap),
        ]:
            xf = np.eye(4, dtype=np.float64)
            xf[:3, 3] = pos + np.array([sgn * (pad_hx + 0.5 * gap), 0.0, 0.0])
            jaw_targets[name] = xf

    def lerp(a, b, u):
        u = min(1.0, max(0.0, float(u)))
        return (1.0 - u) * a + u * b

    tmp_ws = tempfile.mkdtemp(prefix="uipc_smoke_v7_")
    t_init = time.perf_counter()
    engine = uipc.Engine("cuda", tmp_ws)
    world = uipc.World(engine)
    world.init(scene)
    print(f"World initialized on CUDA in {time.perf_counter() - t_init:.2f}s!", flush=True)

    abd_feat = world.features().find(uipc.core.AffineBodyStateAccessorFeature)
    fem_feat = world.features().find(uipc.core.FiniteElementStateAccessorFeature)
    abd_geom = abd_feat.create_geometry()
    abd_geom.instances().create(uipc.builtin.transform, np.eye(4, dtype=np.float64))
    fem_geom = fem_feat.create_geometry()
    fem_geom.vertices().create(uipc.builtin.position, np.zeros(3, dtype=np.float64))

    mouth_idx = np.where(shell_v[:, 2] > (shell_v[:, 2].max() - 0.030))[0]
    init_mouth_span = float(np.linalg.norm(shell_v[mouth_idx, :2].max(0) - shell_v[mouth_idx, :2].min(0)))

    N_STEPS = 280
    rec_fem, rec_abd, step_ms = [], [], []
    L_grasp = None
    R_grasp = None
    L_cinch = None
    R_cinch = None
    pinch_gap = 0.0010  # 1.0 mm gap -> firm elastic pinch on 2.0mm diam tet cord!

    for step in range(N_STEPS):
        if step == 0:
            Lp, Rp, Lg, Rg, phase = L_home, R_home, open_gap, open_gap, "settle"
        else:
            ca_live = rec_fem[-1][1201:1642][0::7]
            cb_live = rec_fem[-1][1642:2083][0::7]
            tab_a_pos = ca_live[tab_a_slices].mean(axis=0).astype(np.float64)
            tab_b_pos = cb_live[tab_b_slices].mean(axis=0).astype(np.float64)

            if step < 18:
                # Let bag & cups settle inside bin while jaws hover cleanly above!
                Lp = np.array([tab_a_pos[0], tab_a_pos[1], 0.28])
                Rp = np.array([tab_b_pos[0], tab_b_pos[1], 0.28])
                Lg = Rg = open_gap
                phase = "settle"
            elif step < 36:
                # Descend vertically straight onto LIVE settled pull-tabs!
                u = (step - 18) / 17.0
                L_hover = np.array([tab_a_pos[0], tab_a_pos[1], tab_a_pos[2] + 0.14])
                R_hover = np.array([tab_b_pos[0], tab_b_pos[1], tab_b_pos[2] + 0.14])
                Lp = lerp(L_hover, tab_a_pos, u)
                Rp = lerp(R_hover, tab_b_pos, u)
                Lg = Rg = open_gap
                phase = "descend"
                L_grasp = tab_a_pos.copy()
                R_grasp = tab_b_pos.copy()
            elif step < 56:
                # Close jaws onto BOTH 3D tet cords while tracking live cord centroids!
                u = (step - 36) / 19.0
                L_grasp = 0.6 * L_grasp + 0.4 * tab_a_pos
                R_grasp = 0.6 * R_grasp + 0.4 * tab_b_pos
                Lp, Rp = L_grasp, R_grasp
                Lg = Rg = lerp(open_gap, pinch_gap, u)
                phase = "grasp"
            elif step < 110:
                # CINCH: pull BOTH cords symmetrically outward (+-0.16m) & upward to z=0.30m!
                u = (step - 56) / 53.0
                if L_cinch is None:
                    L_cinch = np.array([0.0, L_grasp[1] + 0.16, 0.30])
                    R_cinch = np.array([0.0, R_grasp[1] - 0.16, 0.30])
                Lp = lerp(L_grasp, L_cinch, u)
                Rp = lerp(R_grasp, R_cinch, u)
                Lg = Rg = pinch_gap
                phase = "cinch"
            elif step < 165:
                # LIFT cleanly UP and OVER 18.5cm bin rim while keeping outward tension!
                u = (step - 110) / 54.0
                L_lift = np.array([0.0, +0.20, 0.56])
                R_lift = np.array([0.0, -0.20, 0.56])
                Lp = lerp(L_cinch, L_lift, u)
                Rp = lerp(R_cinch, R_lift, u)
                Lg = Rg = pinch_gap
                phase = "lift"
            elif step < 215:
                # CARRY horizontally to target drop zone X = +0.36 m!
                u = (step - 165) / 49.0
                Lp = lerp(np.array([0.0, +0.20, 0.56]), np.array([0.36, +0.20, 0.56]), u)
                Rp = lerp(np.array([0.0, -0.20, 0.56]), np.array([0.36, -0.20, 0.56]), u)
                Lg = Rg = pinch_gap
                phase = "carry"
            elif step < 252:
                # LOWER gently onto table at X = +0.36 m!
                u = (step - 215) / 36.0
                Lp = lerp(np.array([0.36, +0.20, 0.56]), np.array([0.36, +0.16, 0.24]), u)
                Rp = lerp(np.array([0.36, -0.20, 0.56]), np.array([0.36, -0.16, 0.24]), u)
                Lg = Rg = pinch_gap
                phase = "place"
            else:
                # OPEN JAWS & RETRACT UP!
                u = (step - 252) / 12.0
                dz_ret = 0.08 * min(1.0, max(0.0, (step - 260) / 18.0))
                Lp = np.array([0.36, +0.16, 0.24 + dz_ret])
                Rp = np.array([0.36, -0.16, 0.24 + dz_ret])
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

        if step in (0, 17, 35, 55, 109, 164, 214, 251, 279) or step % 30 == 0:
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
        OUT_DIR / "smoke_v7_traj.npz",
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

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(16, 9.5), dpi=130)
    key_steps = [
        (35, "Descend to Live Cords (t=1.2s)"),
        (55, "Both Cords Pinched (t=1.8s)"),
        (109, "Bimanual Cinch (t=3.6s)"),
        (164, "Lift Over Bin Rim (t=5.5s)"),
        (214, "Carry to Target Zone (t=7.1s)"),
        (279, "Placed & Released (t=9.3s)"),
    ]
    for idx, (st, title) in enumerate(key_steps, 1):
        ax = fig.add_subplot(2, 3, idx, projection="3d")
        fp = rec_fem[st]
        af = rec_abd[st]
        sh = fp[:1201]
        ca = fp[1201:1642]
        cb = fp[1642:2083]
        ax.scatter(bin_v[:, 0], bin_v[:, 1], bin_v[:, 2], s=3, c="#64748b", alpha=0.35)
        tris = sh[shell_f[::2]]
        poly = Poly3DCollection(tris, facecolor="#60a5fa", edgecolor="#2563eb", linewidth=0.15, alpha=0.55)
        ax.add_collection3d(poly)
        ax.scatter(ca[0::7, 0], ca[0::7, 1], ca[0::7, 2], s=14, c="#f97316")
        ax.scatter(cb[0::7, 0], cb[0::7, 1], cb[0::7, 2], s=14, c="#ef4444")
        for ci, col in [(1, "#eab308"), (2, "#14b8a6")]:
            R, t = af[ci, :3, :3], af[ci, :3, 3]
            cv = cup_v @ R.T + t
            ax.add_collection3d(Poly3DCollection(cv[cup_f], facecolor=col, edgecolor="#1e293b", linewidth=0.1, alpha=0.9))
        for ji in range(3, 7):
            R, t = af[ji, :3, :3], af[ji, :3, 3]
            jv = pad_v @ R.T + t
            ax.add_collection3d(Poly3DCollection(jv[pad_f], facecolor="#334155", edgecolor="#0f172a", linewidth=0.2, alpha=0.9))
        ax.set_xlim(-0.22, 0.52)
        ax.set_ylim(-0.32, 0.32)
        ax.set_zlim(0.0, 0.62)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.view_init(elev=22, azim=-55)
    plt.tight_layout()
    sb_path = OUT_DIR / "smoke_v7_storyboard.png"
    plt.savefig(sb_path, dpi=130)
    print(f"Saved storyboard: {sb_path}", flush=True)


if __name__ == "__main__":
    main()
