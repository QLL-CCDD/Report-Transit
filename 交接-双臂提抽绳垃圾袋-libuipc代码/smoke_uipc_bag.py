import os, re, time, math, tempfile
from pathlib import Path
import numpy as np
import trimesh
import uipc

ASSETS = Path("/root/autodl-tmp/qll/uipc_drawstring/assets/drawstring_bag")
OUT_DIR = Path("/root/autodl-tmp/qll/uipc_drawstring/runs/smoke_v1")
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


def rotate_bag_upright(pts: np.ndarray, z_offset: float = 0.015, scale: float = 1.0) -> np.ndarray:
    """Proper rotation (+90 deg around Y): X_old(mouth=-0.1035, bot=+0.1035) -> Z_new(bot=0, mouth=+0.207)."""
    p = np.empty_like(pts)
    p[:, 0] = (pts[:, 2] - 0.1269) * scale
    p[:, 1] = pts[:, 1] * scale
    p[:, 2] = (0.1035 - pts[:, 0]) * scale + z_offset
    return p


def make_hollow_bin_mesh(r_in_bot=0.132, r_in_top=0.142, wall=0.009, floor_h=0.010, height=0.205, n_seg=32):
    """Watertight hollow tapered trash bin mesh with outward-facing normals (signed volume > 0)."""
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
    assert tm.is_watertight, "Bin mesh is not watertight!"
    if tm.volume < 0:
        faces = faces[:, [0, 2, 1]]
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    print(f"Bin mesh: V={len(verts)} F={len(faces)} watertight={tm.is_watertight} vol={tm.volume*1e6:.1f} cm3", flush=True)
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

    # Apply authored local xformOp:translate from drawstring_bag.usda!
    # cord_a: (-0.020260160756878087, 0, 0), cord_b: (-0.024445782229996715, 0, 0)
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

    ca_centers = cord_a_v[0::7]
    cb_centers = cord_b_v[0::7]
    ia = int(np.argmax(ca_centers[:, 2]))
    ib = int(np.argmax(cb_centers[:, 2]))
    apex_a = ca_centers[ia].copy()
    apex_b = cb_centers[ib].copy()
    print(f"Upright shell Z=[{shell_v[:,2].min():.4f}, {shell_v[:,2].max():.4f}], XY_max={np.abs(shell_v[:,:2]).max(0).round(4)}", flush=True)
    print(f"cord_a apex (slice {ia}): {apex_a.round(4)}", flush=True)
    print(f"cord_b apex (slice {ib}): {apex_b.round(4)}", flush=True)

    # Scene config matching Genie Sim drawstring_bag IPC config!
    dt = 1.0 / 30.0  # 30 Hz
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

    ctab.insert(el_shell, el_cord, friction_rate=0.15, resistance=1.0e9, enable=True)
    ctab.insert(el_shell, el_shell, friction_rate=0.35, resistance=1.0e9, enable=True)
    ctab.insert(el_shell, el_default, friction_rate=0.40, resistance=1.0e9, enable=True)
    ctab.insert(el_cord, el_cord, friction_rate=0.20, resistance=1.0e9, enable=True)
    ctab.insert(el_cord, el_default, friction_rate=0.35, resistance=1.0e9, enable=True)
    ctab.insert(el_grip, el_cord, friction_rate=1.80, resistance=1.0e9, enable=True)
    ctab.insert(el_grip, el_shell, friction_rate=0.80, resistance=1.0e9, enable=True)
    ctab.insert(el_grip, el_default, friction_rate=0.30, resistance=1.0e9, enable=False)
    ctab.insert(el_grip, el_grip, friction_rate=0.0, resistance=1.0e9, enable=False)

    objs = scene.objects()

    # 1. Ground plane (z=-0.002 so static trash_bin bottom at z=0 clears ground by 2 mm > d_hat)
    objs.create("ground").geometries().create(uipc.geometry.ground(-0.002, np.array([0.0, 0.0, 1.0])))

    # 2. Static hollow trash bin (scaled to cleanly enclose scale=1.05 upright bag)
    bin_v, bin_f = make_hollow_bin_mesh(r_in_bot=0.142, r_in_top=0.152, wall=0.009, floor_h=0.010, height=0.215, n_seg=32)
    bin_m = uipc.geometry.trimesh(bin_v, bin_f)
    uipc.geometry.label_surface(bin_m)
    abd.apply_to(bin_m, kappa=1.0e8, mass_density=1000.0)
    uipc.view(bin_m.instances().find(uipc.builtin.is_fixed))[:] = 1
    el_default.apply_to(bin_m)
    objs.create("trash_bin").geometries().create(bin_m)

    # 3. Cloth bag shell
    sh_m = uipc.geometry.trimesh(shell_v, shell_f)
    uipc.geometry.label_surface(sh_m)
    lame_2d = uipc.constitution.ElasticModuli2D.lame(21428.57, 5357.14)
    shell_c.apply_to(sh_m, moduli=lame_2d, mass_density=1237.4, thickness=0.0012 * scale)
    bend_c.apply_to(sh_m, bending_stiffness=0.05)
    el_shell.apply_to(sh_m)
    uipc.view(sh_m.meta().find("self_collision"))[0] = 1
    uipc.geometry.mesh_partition(sh_m, 16)
    objs.create("bag_shell").geometries().create(sh_m)

    # Check tet signed volumes (StableNeoHookean requires positive volume!)
    for cname, cv, ct in [("cord_a", cord_a_v, cord_a_t), ("cord_b", cord_b_v, cord_b_t)]:
        v0, v1, v2, v3 = cv[ct[:,0]], cv[ct[:,1]], cv[ct[:,2]], cv[ct[:,3]]
        vols = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0) / 6.0
        print(f"  {cname} tet vols: min={vols.min():.3e}, max={vols.max():.3e}, neg={(vols<=0).sum()}/{len(vols)}", flush=True)
        if vols.mean() < 0:
            ct[:, [2, 3]] = ct[:, [3, 2]]
            print(f"  -> flipped {cname} tet winding to positive!", flush=True)

    # 4. Dual 3D volumetric tet cords
    lame_3d = uipc.constitution.ElasticModuli.youngs_poisson(4.0e6 * (scale ** 2), 0.45)
    for cname, cv, ct in [("cord_a", cord_a_v, cord_a_t), ("cord_b", cord_b_v, cord_b_t)]:
        cm = uipc.geometry.tetmesh(cv, ct)
        uipc.geometry.label_surface(cm)
        snh.apply_to(cm, moduli=lame_3d, mass_density=1649.8)
        el_cord.apply_to(cm)
        uipc.view(cm.meta().find("self_collision"))[0] = 1
        uipc.geometry.mesh_partition(cm, 16)
        objs.create(cname).geometries().create(cm)

    # 5. Two rigid bottles/cups inside the bag
    cup_v, cup_f = make_cylinder_mesh(r=0.036, h=0.105, sections=20)
    cup_vol = float(trimesh.Trimesh(cup_v, cup_f).volume)
    cup_density = 0.045 / cup_vol  # 45 g each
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

    # 6. Four kinematic parallel-jaw gripper finger pads
    pad_hx, pad_hy, pad_hz = 0.005, 0.022, 0.018
    pad_v, pad_f = make_box_mesh(pad_hx, pad_hy, pad_hz)
    pad_vol = 8 * pad_hx * pad_hy * pad_hz

    # Start jaws cleanly ABOVE the pull-tabs (no Frame-0 intersection with bag_shell!)
    L_grasp = np.array([apex_a[0], apex_a[1], apex_a[2] - 0.004])
    R_grasp = np.array([apex_b[0], apex_b[1], apex_b[2] - 0.004])
    L_init = L_grasp + np.array([0.0, 0.0, 0.045])
    R_init = R_grasp + np.array([0.0, 0.0, 0.045])
    open_half_gap = 0.025
    pad_hx, pad_hy, pad_hz = 0.005, 0.020, 0.012
    pad_v, pad_f = make_box_mesh(pad_hx, pad_hy, pad_hz)
    pad_vol = 8 * pad_hx * pad_hy * pad_hz

    kin_targets = {}
    animator = scene.animator()

    def make_cb(name):
        def _cb(info):
            geom = info.geo_slots()[0].geometry()
            uipc.view(geom.instances().find(uipc.builtin.is_constrained))[0] = 1
            uipc.view(geom.instances().find(uipc.builtin.aim_transform))[:] = kin_targets[name]
        return _cb

    jaw_specs = [
        ("L_jaw_neg", L_init + np.array([-(open_half_gap + pad_hx), 0.0, 0.0])),
        ("L_jaw_pos", L_init + np.array([+(open_half_gap + pad_hx), 0.0, 0.0])),
        ("R_jaw_neg", R_init + np.array([-(open_half_gap + pad_hx), 0.0, 0.0])),
        ("R_jaw_pos", R_init + np.array([+(open_half_gap + pad_hx), 0.0, 0.0])),
    ]
    for jname, jpos in jaw_specs:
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

    ws_tmp = tempfile.mkdtemp(prefix="uipc_smoke_")
    t_init0 = time.perf_counter()
    engine = uipc.core.Engine("cuda", ws_tmp)
    world = uipc.core.World(engine)
    world.init(scene)
    t_init = time.perf_counter() - t_init0
    print(f"World initialized on CUDA in {t_init:.2f}s!", flush=True)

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

    N_STEPS = 240
    rec_fem = []
    rec_abd = []
    step_ms = []
    mouth_idx = np.argsort(shell_v[:, 2])[-80:]

    def lerp(a, b, u):
        u = max(0.0, min(1.0, u))
        s = u * u * (3.0 - 2.0 * u)
        return a + (b - a) * s

    for step in range(N_STEPS):
        if step < 15:
            # Settle gravity while lowering jaws to grasp position
            u = step / 14.0
            Lp = lerp(L_init, L_grasp, u)
            Rp = lerp(R_init, R_grasp, u)
            Lg = Rg = 0.050
            phase = "approach"
        elif step < 35:
            u = (step - 15) / 20.0
            Lp, Rp = L_grasp, R_grasp
            Lg = Rg = lerp(0.050, 0.0024, u)
            phase = "grasp"
        elif step < 75:
            u = (step - 35) / 40.0
            Lp = lerp(L_grasp, L_grasp + np.array([0.0, +0.085, +0.10]), u)
            Rp = lerp(R_grasp, R_grasp + np.array([0.0, -0.085, +0.10]), u)
            Lg = Rg = 0.0024
            phase = "cinch"
        elif step < 125:
            u = (step - 75) / 50.0
            Lp = lerp(L_grasp + np.array([0.0, +0.085, +0.10]), L_grasp + np.array([0.0, +0.065, +0.36]), u)
            Rp = lerp(R_grasp + np.array([0.0, -0.085, +0.10]), R_grasp + np.array([0.0, -0.065, +0.36]), u)
            Lg = Rg = 0.0024
            phase = "lift"
        elif step < 170:
            u = (step - 125) / 45.0
            Lp = lerp(L_grasp + np.array([0.0, +0.065, +0.36]), L_grasp + np.array([0.34, +0.065, +0.36]), u)
            Rp = lerp(R_grasp + np.array([0.0, -0.065, +0.36]), R_grasp + np.array([0.34, -0.065, +0.36]), u)
            Lg = Rg = 0.0024
            phase = "carry"
        elif step < 210:
            u = (step - 170) / 40.0
            Lp = lerp(L_grasp + np.array([0.34, +0.065, +0.36]), L_grasp + np.array([0.34, +0.065, +0.08]), u)
            Rp = lerp(R_grasp + np.array([0.34, -0.065, +0.36]), R_grasp + np.array([0.34, -0.065, +0.08]), u)
            Lg = Rg = 0.0024
            phase = "place"
        else:
            u = (step - 210) / 15.0
            dz_ret = 0.06 * min(1.0, max(0.0, (step - 220) / 20.0))
            Lp = L_grasp + np.array([0.34, +0.065, +0.08 + dz_ret])
            Rp = R_grasp + np.array([0.34, -0.065, +0.08 + dz_ret])
            Lg = Rg = lerp(0.0024, 0.055, u)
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

        if step in (0, 14, 34, 74, 124, 169, 209, 239) or step % 30 == 0:
            sh = fpos[:1201]
            t0p = atrf[1, :3, 3]
            t1p = atrf[2, :3, 3]
            m_pts = sh[mouth_idx]
            m_span = float(np.linalg.norm(m_pts[:, :2].max(0) - m_pts[:, :2].min(0)))
            print(
                f"step={step:3d} [{phase:7s}] {dt_ms:5.1f}ms | bag_z=[{sh[:,2].min():.3f},{sh[:,2].max():.3f}] "
                f"bag_x={sh[:,0].mean():+.3f} mouth_span={m_span*1000:5.1f}mm | "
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
        OUT_DIR / "smoke_v1_traj.npz",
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
    print("Saved trajectory to", OUT_DIR / "smoke_v1_traj.npz", flush=True)


if __name__ == "__main__":
    main()
