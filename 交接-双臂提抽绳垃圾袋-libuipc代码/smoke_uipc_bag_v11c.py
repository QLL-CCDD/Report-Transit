import os, re, time, math, tempfile
from pathlib import Path
import numpy as np
import trimesh
import uipc

ASSETS = Path("/root/autodl-tmp/qll/uipc_drawstring/assets/drawstring_bag")
OUT_DIR = Path("/root/autodl-tmp/qll/uipc_drawstring/runs/smoke_v11c")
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


def make_hollow_bin_mesh(r_in_bot=0.130, r_in_top=0.140, wall=0.009, floor_h=0.010, height=0.180, n_seg=32):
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


def ear_hook_frame(ring_pts: np.ndarray, apex_pt: np.ndarray, ref_approach: np.ndarray):
    """Compute PiPER X hook-and-pinch grasp frame for a 26mm drawstring ear ring!

    - z_ax (approach): ring plane normal (+X roughly) so inner finger inserts straight through the 26mm hole!
    - x_ax (closing): radial vector from hole center toward apex (so -x_ax finger is INSIDE hole, +x_ax finger is OUTSIDE apex!)
    - y_ax: orthogonal slim axis completing right-handed frame.
    """
    c_hole = ring_pts.mean(axis=0)
    X = ring_pts - c_hole
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    z_ax = vh[-1]
    if np.dot(z_ax, ref_approach) < 0:
        z_ax = -z_ax
    z_ax /= np.linalg.norm(z_ax)
    x_raw = apex_pt - c_hole
    x_raw = x_raw - np.dot(x_raw, z_ax) * z_ax
    if np.linalg.norm(x_raw) < 1e-6:
        x_raw = np.array([0.0, 0.0, 1.0])
    x_ax = x_raw / np.linalg.norm(x_raw)
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= np.linalg.norm(y_ax)
    x_ax = np.cross(y_ax, z_ax)
    R = np.column_stack([x_ax, y_ax, z_ax])
    return c_hole, apex_pt.copy(), R


def main():
    uipc.Logger.set_level(uipc.Logger.Level.Warn)
    bag = parse_drawstring_usda(ASSETS / "drawstring_bag.usda")

    scale = 0.92
    z_bag = 0.015
    shell_v = rotate_bag_upright(bag["shell"]["points"], z_offset=z_bag, scale=scale)
    shell_f = bag["shell"]["faceVertexIndices"].astype(np.int32)
    cord_a_raw = bag["cord_a"]["points"] + np.array([-0.020260160756878087, 0.0, 0.0])
    cord_b_raw = bag["cord_b"]["points"] + np.array([-0.024445782229996715, 0.0, 0.0])
    cord_a_v = rotate_bag_upright(cord_a_raw, z_offset=z_bag, scale=scale)
    cord_a_t = bag["cord_a"]["tetVertexIndices"].astype(np.int32)
    cord_b_v = rotate_bag_upright(cord_b_raw, z_offset=z_bag, scale=scale)
    cord_b_t = bag["cord_b"]["tetVertexIndices"].astype(np.int32)

    # Full 26mm circular ear ring slices [4, 5, 6, 7, 8, 9], apex = slice 7/8
    ring_slices = np.array([4, 5, 6, 7, 8, 9], dtype=np.int32)
    apex_slices = np.array([7, 8], dtype=np.int32)

    cfg = uipc.Scene.default_config()
    cfg["dt"] = 1.0 / 30.0
    cfg["gravity"] = [[0.0], [0.0], [-9.81]]
    cfg["contact"]["enable"] = 1
    cfg["contact"]["d_hat"] = 0.0009 * scale
    cfg["contact"]["eps_velocity"] = 0.003
    cfg["contact"]["friction"]["enable"] = 1
    cfg["newton"]["max_iter"] = 8
    cfg["newton"]["semi_implicit"]["enable"] = 1
    cfg["newton"]["semi_implicit"]["beta_tol"] = 1.0e-3
    cfg["linear_system"]["solver"] = "fused_pcg"
    cfg["linear_system"]["tol_rate"] = 1.0e-5
    cfg["linear_system"]["check_interval"] = 50
    cfg["linear_system"]["fused_pcg"]["graph_enable"] = 1
    cfg["linear_system"]["fused_pcg"]["fused_preconditioner_enable"] = 1
    cfg["linear_system"]["abd_full_block_preconditioner"] = 0
    cfg["sanity_check"]["enable"] = 1
    cfg["sanity_check"]["mode"] = "normal"

    scene = uipc.Scene(cfg)
    abd = uipc.constitution.AffineBodyConstitution()
    snh = uipc.constitution.StableNeoHookean()
    shell_c = uipc.constitution.NeoHookeanShell()
    bend_c = uipc.constitution.DiscreteShellBending()
    soft_xform = uipc.constitution.SoftTransformConstraint()
    for c in (abd, snh, shell_c, bend_c, soft_xform):
        scene.constitution_tabular().insert(c)

    ct = scene.contact_tabular()
    ct.default_model(0.35, 1.0e9)
    el_shell = ct.create("shell")
    el_cord = ct.create("cord")
    el_bin = ct.create("bin")
    el_trash = ct.create("trash")
    el_grip = ct.create("gripper")

    ct.insert(el_shell, el_cord, friction_rate=0.06, resistance=1.0e9)
    ct.insert(el_grip, el_cord, friction_rate=2.0, resistance=1.0e9)
    ct.insert(el_grip, el_shell, friction_rate=0.2, resistance=1.0e9)
    ct.insert(el_grip, el_grip, friction_rate=0.0, resistance=1.0e9, enable=False)
    ct.insert(el_grip, el_bin, friction_rate=0.1, resistance=1.0e9, enable=False)
    ct.insert(el_shell, el_bin, friction_rate=0.25, resistance=1.0e9)
    ct.insert(el_trash, el_shell, friction_rate=0.45, resistance=1.0e9)
    ct.insert(el_trash, el_trash, friction_rate=0.40, resistance=1.0e9)

    ground_obj = scene.objects().create("ground")
    ground_geom = uipc.geometry.ground(height=-0.002, N=[0.0, 0.0, 1.0])
    ct.default_element().apply_to(ground_geom)
    ground_obj.geometries().create(ground_geom)

    bin_v, bin_f = make_hollow_bin_mesh(r_in_bot=0.114, r_in_top=0.124, wall=0.008, floor_h=0.009, height=0.155)
    bin_obj = scene.objects().create("trash_bin")
    bin_sc = uipc.geometry.trimesh(bin_v, bin_f)
    uipc.geometry.label_surface(bin_sc)
    abd.apply_to(bin_sc, kappa=1.0e8)
    el_bin.apply_to(bin_sc)
    uipc.view(bin_sc.instances().find(uipc.builtin.is_fixed))[:] = 1
    bin_obj.geometries().create(bin_sc)

    shell_obj = scene.objects().create("bag_shell")
    shell_sc = uipc.geometry.trimesh(shell_v, shell_f)
    uipc.geometry.label_surface(shell_sc)
    shell_c.apply_to(
        shell_sc,
        uipc.constitution.ElasticModuli2D.lame(21428.57, 5357.14),
        mass_density=1237.4,
        thickness=0.0012 * scale,
    )
    bend_c.apply_to(shell_sc, bending_stiffness=0.05)
    el_shell.apply_to(shell_sc)
    uipc.view(shell_sc.meta().find("self_collision"))[0] = 1
    uipc.geometry.mesh_partition(shell_sc, 16)
    shell_obj.geometries().create(shell_sc)

    E_cord = 1.5e7 * (scale ** 2)
    for cname, cv, ctets in [("cord_a", cord_a_v, cord_a_t), ("cord_b", cord_b_v, cord_b_t)]:
        cobj = scene.objects().create(cname)
        csc = uipc.geometry.tetmesh(cv, ctets)
        uipc.geometry.label_surface(csc)
        uipc.geometry.label_triangle_orient(csc)
        snh.apply_to(
            csc,
            uipc.constitution.ElasticModuli.youngs_poisson(E_cord, 0.45),
            mass_density=1649.8,
        )
        el_cord.apply_to(csc)
        uipc.view(csc.meta().find("self_collision"))[0] = 1
        uipc.geometry.mesh_partition(csc, 16)
        cobj.geometries().create(csc)

    # 2 dynamic rigid trash cups inside bag (40 g each)
    cup_v, cup_f = make_cylinder_mesh(0.028, 0.075, sections=20)
    cup_vol = math.pi * (0.028 ** 2) * 0.075
    cup_density = 0.040 / cup_vol
    for idx, pos in enumerate([(-0.032, +0.015, 0.062), (+0.032, -0.015, 0.062)]):
        tobj = scene.objects().create(f"trash_{idx}")
        tsc = uipc.geometry.trimesh(cup_v, cup_f)
        uipc.geometry.label_surface(tsc)
        abd.apply_to(tsc, kappa=1.0e8, mass_density=cup_density)
        el_trash.apply_to(tsc)
        xform = np.eye(4, dtype=np.float64)
        xform[:3, 3] = pos
        uipc.view(tsc.instances().find(uipc.builtin.transform))[0] = xform
        tobj.geometries().create(tsc)

    # Slim PiPER X fingers (6mm thick along closing X, 8mm slim along Y, 36mm long along approach Z!)
    # Slim 6x8mm fingertip inserts effortlessly through the 26mm drawstring ear hole!
    pad_hx, pad_hy, pad_hz = 0.003, 0.004, 0.018
    pad_v, pad_f = make_box_mesh(pad_hx, pad_hy, pad_hz)
    pad_vol = 8.0 * pad_hx * pad_hy * pad_hz
    pad_density = 1.0 / pad_vol

    ca0 = cord_a_v[0::7]
    cb0 = cord_b_v[0::7]
    L_hole0, L_apex0, RL0 = ear_hook_frame(ca0[ring_slices], ca0[apex_slices].mean(0), np.array([1.0, 0.0, 0.0]))
    R_hole0, R_apex0, RR0 = ear_hook_frame(cb0[ring_slices], cb0[apex_slices].mean(0), np.array([1.0, 0.0, 0.0]))

    # Pre-grasp standoff 35mm behind (-X) the ear rings so fingers enter cleanly along +X!
    open_gap = 0.022  # inner finger (-x) sits right at hole center (11mm + 3mm = 14mm below apex!), outer finger (+x) outside apex!
    L_stand0 = L_apex0 - RL0[:, 2] * 0.045
    R_stand0 = R_apex0 - RR0[:, 2] * 0.045

    jaw_targets = {}
    jaw_specs = [
        ("jaw_L_in", L_stand0, RL0, -1.0),   # passes THROUGH the 26mm ear hole!
        ("jaw_L_out", L_stand0, RL0, +1.0),  # stays OUTSIDE the apex!
        ("jaw_R_in", R_stand0, RR0, -1.0),
        ("jaw_R_out", R_stand0, RR0, +1.0),
    ]
    for jname, jpos, jrot, sgn in jaw_specs:
        jobj = scene.objects().create(jname)
        jsc = uipc.geometry.trimesh(pad_v, pad_f)
        uipc.geometry.label_surface(jsc)
        abd.apply_to(jsc, kappa=1.0e8, mass_density=pad_density)
        soft_xform.apply_to(jsc, strength_ratio=[2000.0, 2000.0])
        el_grip.apply_to(jsc)
        xform = np.eye(4, dtype=np.float64)
        xform[:3, :3] = jrot
        xform[:3, 3] = jpos + jrot[:, 0] * (sgn * (pad_hx + open_gap * 0.5))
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

    def set_grippers(L_pos, L_rot, L_gap, R_pos, R_rot, R_gap):
        for name, pos, rot, sgn, gap in [
            ("jaw_L_in", L_pos, L_rot, -1.0, L_gap),
            ("jaw_L_out", L_pos, L_rot, +1.0, L_gap),
            ("jaw_R_in", R_pos, R_rot, -1.0, R_gap),
            ("jaw_R_out", R_pos, R_rot, +1.0, R_gap),
        ]:
            xf = np.eye(4, dtype=np.float64)
            xf[:3, :3] = rot
            xf[:3, 3] = pos + rot[:, 0] * (sgn * (pad_hx + 0.5 * gap))
            jaw_targets[name] = xf

    def lerp(a, b, u):
        u = min(1.0, max(0.0, float(u)))
        s = u * u * (3.0 - 2.0 * u)
        return (1.0 - s) * a + s * b

    tmp_ws = tempfile.mkdtemp(prefix="uipc_smoke_v11_")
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

    N_STEPS = 270
    rec_fem, rec_abd, step_ms = [], [], []
    L_grasp, R_grasp = L_apex0.copy(), R_apex0.copy()
    RL_grasp, RR_grasp = RL0.copy(), RR0.copy()
    L_up = R_up = L_cinch = R_cinch = None
    pinch_gap = 0.0022  # 2.2mm pinch + inner finger hooked inside 26mm loop = 100% form-closure + friction!

    for step in range(N_STEPS):
        if step == 0:
            Lp, RL, Lg = L_stand0, RL0, open_gap
            Rp, RR, Rg = R_stand0, RR0, open_gap
            phase = "insert"
        else:
            ca_live = rec_fem[-1][1201:1642][0::7].astype(np.float64)
            cb_live = rec_fem[-1][1642:2083][0::7].astype(np.float64)
            L_hole, L_apex, RL_live = ear_hook_frame(ca_live[ring_slices], ca_live[apex_slices].mean(0), RL_grasp[:, 2])
            R_hole, R_apex, RR_live = ear_hook_frame(cb_live[ring_slices], cb_live[apex_slices].mean(0), RR_grasp[:, 2])

            if step < 12:
                # Slide forward along ring normal (+X) so inner finger threads straight through the 26mm ear hole!
                u = step / 11.0
                # Target center = apex shifted slightly toward hole so inner finger hits dead-center of 26mm hole!
                L_tgt = L_apex + RL_live[:, 2] * 0.004
                R_tgt = R_apex + RR_live[:, 2] * 0.004
                Lp = lerp(L_apex - RL_live[:, 2] * 0.045, L_tgt, u)
                Rp = lerp(R_apex - RR_live[:, 2] * 0.045, R_tgt, u)
                RL, RR = RL_live, RR_live
                Lg = Rg = open_gap
                L_grasp, R_grasp = L_tgt.copy(), R_tgt.copy()
                RL_grasp, RR_grasp = RL_live.copy(), RR_live.copy()
                phase = "insert"
            elif step < 26:
                # Close jaws around BOTH hooked ear apexes!
                u = (step - 12) / 13.0
                L_grasp = L_apex + RL_live[:, 2] * 0.004
                R_grasp = R_apex + RR_live[:, 2] * 0.004
                RL_grasp, RR_grasp = RL_live.copy(), RR_live.copy()
                Lp, Rp = L_grasp, R_grasp
                RL, RR = RL_grasp, RR_grasp
                Lg = Rg = lerp(open_gap, pinch_gap, u)
                phase = "grasp"
            elif step < 56:
                # STAGE 3A (CLEAR RIM FIRST!): pull straight UP inside bin (y unchanged!) to z=0.30m so cords NEVER hit bin wall!
                u = (step - 26) / 29.0
                if L_cinch is None:
                    L_up = np.array([0.0, L_grasp[1], 0.28])
                    R_up = np.array([0.0, R_grasp[1], 0.28])
                    L_cinch = np.array([0.0, +0.24, 0.36])
                    R_cinch = np.array([0.0, -0.24, 0.36])
                Lp = lerp(L_grasp, L_up, u)
                Rp = lerp(R_grasp, R_up, u)
                RL, RR = RL_grasp, RR_grasp
                Lg = Rg = pinch_gap
                phase = "clear"
            elif step < 106:
                # STAGE 3B (TRUE BIMANUAL CINCH!): pull BOTH cords smoothly outward (+-0.24m) above rim to cinch mouth shut!
                u = (step - 56) / 49.0
                Lp = lerp(L_up, L_cinch, u)
                Rp = lerp(R_up, R_cinch, u)
                RL, RR = RL_grasp, RR_grasp
                Lg = Rg = pinch_gap
                phase = "cinch"
            elif step < 156:
                # STAGE 4 (LIFT OVER BIN!): lift cleanly to z=0.66m while keeping cinched mouth taut (y=+-0.14m minimizes V-drop)!
                u = (step - 106) / 49.0
                L_lift = np.array([0.0, +0.14, 0.66])
                R_lift = np.array([0.0, -0.14, 0.66])
                Lp = lerp(L_cinch, L_lift, u)
                Rp = lerp(R_cinch, R_lift, u)
                RL, RR = RL_grasp, RR_grasp
                Lg = Rg = pinch_gap
                phase = "lift"
            elif step < 206:
                # STAGE 5 (CARRY TO TARGET ZONE X=+0.34m!)
                u = (step - 156) / 49.0
                Lp = lerp(np.array([0.0, +0.14, 0.66]), np.array([0.34, +0.14, 0.66]), u)
                Rp = lerp(np.array([0.0, -0.14, 0.66]), np.array([0.34, -0.14, 0.66]), u)
                RL, RR = RL_grasp, RR_grasp
                Lg = Rg = pinch_gap
                phase = "carry"
            elif step < 240:
                # STAGE 6 (PLACE GENTLY ON TABLE AT X=+0.34m!)
                u = (step - 206) / 33.0
                Lp = lerp(np.array([0.34, +0.14, 0.66]), np.array([0.34, +0.12, 0.22]), u)
                Rp = lerp(np.array([0.34, -0.14, 0.66]), np.array([0.34, -0.12, 0.22]), u)
                RL, RR = RL_grasp, RR_grasp
                Lg = Rg = pinch_gap
                phase = "place"
            else:
                # STAGE 7 (OPEN JAWS & SLIDE BACKWARD ALONG -APPROACH OUT OF EAR LOOPS!)
                u_open = min(1.0, (step - 240) / 10.0)
                u_ret = min(1.0, max(0.0, (step - 248) / 20.0))
                Lp = np.array([0.34, +0.12, 0.22]) - RL_grasp[:, 2] * (0.09 * u_ret) + np.array([0.0, 0.0, 0.06 * u_ret])
                Rp = np.array([0.34, -0.12, 0.22]) - RR_grasp[:, 2] * (0.09 * u_ret) + np.array([0.0, 0.0, 0.06 * u_ret])
                RL, RR = RL_grasp, RR_grasp
                Lg = Rg = lerp(pinch_gap, 0.055, u_open)
                phase = "release"

        set_grippers(Lp, RL, Lg, Rp, RR, Rg)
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

        if step in (0, 11, 25, 85, 145, 199, 235, 269) or step % 30 == 0:
            sh = fpos[:1201]
            ca = fpos[1201:1642][0::7][apex_slices].mean(0)
            cb = fpos[1642:2083][0::7][apex_slices].mean(0)
            t0p = atrf[1, :3, 3]
            t1p = atrf[2, :3, 3]
            m_span = float(np.linalg.norm(sh[mouth_idx, :2].max(0) - sh[mouth_idx, :2].min(0)))
            print(
                f"step={step:3d} [{phase:7s}] {dt_ms:5.1f}ms | bag_z=[{sh[:,2].min():.3f},{sh[:,2].max():.3f}] "
                f"bag_x={sh[:,0].mean():+.3f} mouth={m_span*1000:5.1f}mm ({m_span/init_mouth_span*100:4.1f}%) | "
                f"tabZ=({ca[2]:.2f},{cb[2]:.2f}) | cup0=({t0p[0]:+.2f},{t0p[2]:.2f}) cup1=({t1p[0]:+.2f},{t1p[2]:.2f})",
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
        OUT_DIR / "smoke_v11c_traj.npz",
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
        (25, "Hook+Pinch Both Cords (t=0.8s)"),
        (55, "Lift Clear of Rim (t=1.8s)"),
        (105, "Bimanual True-Cord Cinch (t=3.5s)"),
        (155, "Lift Bag+Cups Over Bin (t=5.2s)"),
        (205, "Carry to Target Zone (t=6.8s)"),
        (269, "Placed & Released (t=9.0s)"),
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
        ax.set_xlim(-0.22, 0.56)
        ax.set_ylim(-0.34, 0.34)
        ax.set_zlim(0.0, 0.70)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.view_init(elev=22, azim=-55)
    plt.tight_layout()
    sb_path = OUT_DIR / "smoke_v11c_storyboard.png"
    plt.savefig(sb_path, dpi=130)
    print(f"Saved storyboard: {sb_path}", flush=True)


if __name__ == "__main__":
    main()
