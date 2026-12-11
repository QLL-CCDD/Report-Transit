import re, time, tempfile
from pathlib import Path
import numpy as np
import uipc

ASSETS = Path("/root/autodl-tmp/qll/uipc_drawstring/assets/drawstring_bag")

def parse_usda(path, keys):
    txt = path.read_text(encoding="utf-8")
    out, cur = {}, None
    for line in txt.splitlines():
        m = re.match(r"\s*(?:def\s+\w+|over)\s+\"([^\"]+)\"", line)
        if m and m.group(1) in ("shell", "cord_a", "cord_b"):
            cur = m.group(1); out.setdefault(cur, {})
        if cur:
            for k in keys:
                if re.search(rf"\b{re.escape(k)}\s*=\s*\[", line):
                    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line.split("=", 1)[1])
                    if "oints" in k:
                        out[cur][k] = np.array([float(x) for x in nums], dtype=np.float64).reshape(-1, 3)
                    elif k == "tetVertexIndices":
                        out[cur][k] = np.array([int(x) for x in nums], dtype=np.int32).reshape(-1, 4)
                    else:
                        out[cur][k] = np.array([int(x) for x in nums], dtype=np.int32).reshape(-1, 3)
    return out

base = parse_usda(ASSETS / "drawstring_bag.usda", ("points", "faceVertexIndices", "tetVertexIndices"))
openm = parse_usda(ASSETS / "drawstring_bag_open_mouth.usda", ("geniesim:initialPoints",))

def run_test(mode, scale=1.05, sanity=1):
    print(f"\n=== TEST mode={mode} scale={scale} sanity={sanity} ===", flush=True)
    uipc.Logger.set_level(uipc.Logger.Level.Warn)
    cfg = uipc.core.Scene.default_config()
    cfg["dt"] = 1.0 / 30.0
    cfg["gravity"] = [[0.0], [0.0], [-9.81]]
    cfg["contact"]["d_hat"] = 0.0009 * scale
    cfg["contact"]["friction"]["enable"] = 1
    cfg["sanity_check"]["enable"] = sanity
    cfg["linear_system"]["solver"] = "fused_pcg"
    cfg["linear_system"]["tol_rate"] = 1.0e-6
    cfg["linear_system"]["check_interval"] = 50
    cfg["linear_system"]["fused_pcg"]["graph_enable"] = 1
    cfg["linear_system"]["fused_pcg"]["fused_preconditioner_enable"] = 1
    cfg["newton"]["max_iter"] = 5
    cfg["newton"]["semi_implicit"]["enable"] = 1
    cfg["newton"]["semi_implicit"]["beta_tol"] = 1.0e-4

    scene = uipc.core.Scene(cfg)
    snh = uipc.constitution.StableNeoHookean()
    shell_c = uipc.constitution.NeoHookeanShell()
    bend_c = uipc.constitution.DiscreteShellBending()
    for c in (snh, shell_c, bend_c):
        scene.constitution_tabular().insert(c)

    objs = scene.objects()
    objs.create("ground").geometries().create(uipc.geometry.ground(-0.05, np.array([0.0, 0.0, 1.0])))

    sh_rest = base["shell"]["points"] * scale
    sh_init = (openm["shell"]["geniesim:initialPoints"] if mode == "open" else base["shell"]["points"]) * scale
    sh_f = base["shell"]["faceVertexIndices"].astype(np.int32)

    sh_m = uipc.geometry.trimesh(sh_rest, sh_f)
    uipc.geometry.label_surface(sh_m)
    lame_2d = uipc.constitution.ElasticModuli2D.lame(21428.57, 5357.14)
    shell_c.apply_to(sh_m, moduli=lame_2d, mass_density=1237.4, thickness=0.0012 * scale)
    bend_c.apply_to(sh_m, bending_stiffness=0.05)
    uipc.view(sh_m.meta().find("self_collision"))[0] = 1
    uipc.geometry.mesh_partition(sh_m, 16)
    sh_obj = objs.create("shell")
    if mode == "open":
        sh_rest_m = sh_m.copy()
        uipc.view(sh_m.vertices().find(uipc.builtin.position)).reshape(-1, 3)[:] = sh_init
        sh_obj.geometries().create(sh_m, sh_rest_m)
    else:
        sh_obj.geometries().create(sh_m)

    lame_3d = uipc.constitution.ElasticModuli.youngs_poisson(4.0e6 * (scale ** 2), 0.45)
    for cname in ("cord_a", "cord_b"):
        cr = base[cname]["points"] * scale
        ci = (openm[cname]["geniesim:initialPoints"] if mode == "open" else base[cname]["points"]) * scale
        ct = base[cname]["tetVertexIndices"].astype(np.int32)
        cm = uipc.geometry.tetmesh(cr, ct)
        uipc.geometry.label_surface(cm)
        snh.apply_to(cm, moduli=lame_3d, mass_density=1649.8)
        uipc.view(cm.meta().find("self_collision"))[0] = 1
        uipc.geometry.mesh_partition(cm, 16)
        cobj = objs.create(cname)
        if mode == "open":
            cr_m = cm.copy()
            uipc.view(cm.vertices().find(uipc.builtin.position)).reshape(-1, 3)[:] = ci
            cobj.geometries().create(cm, cr_m)
        else:
            cobj.geometries().create(cm)

    ws = tempfile.mkdtemp(prefix="uipc_diag_")
    engine = uipc.core.Engine("cuda", ws)
    world = uipc.core.World(engine)
    world.init(scene)
    print("  init OK!", flush=True)
    for s in range(10):
        t0 = time.perf_counter()
        world.advance()
        world.retrieve()
        print(f"  step {s}: {(time.perf_counter()-t0)*1000:.1f} ms", flush=True)

for mode, sanity in [("open", 1), ("base", 0), ("open", 0)]:
    try:
        run_test(mode, scale=1.05, sanity=sanity)
    except Exception as e:
        print(f"  FAILED: {e}", flush=True)
