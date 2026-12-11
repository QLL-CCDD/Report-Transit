s=open("scripts/s10_render_vest.py").read()
a=s.index('snaps = {}'); b=s.index('# ---- arm / gripper')
s=s[:a]+'''snaps = {}
for side in ("L", "R"):
    for i in range(4):
        k = f"snap_{side}{i}"; p = X[named[k]] + origin; snaps[k] = [float(v) for v in p]
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/{k}_disc"); cyl.CreateRadiusAttr(0.0075); cyl.CreateHeightAttr(0.0030); cyl.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(cyl).SetTranslate(Gf.Vec3d(p[0], p[1], p[2] + 0.0024)); UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(metal)
'''+s[b:]
a=s.index('c = 0.5 * (X.min(0)'); b=s.index('name = [n for n in env.render_cams]')
s=s[:a]+'''c = 0.5 * (X.min(0) + X.max(0)); sn = np.mean([X[named[f"snap_L{i}"]] + X[named[f"snap_R{i}"]] for i in range(4)], axis=0) * 0.5
views = {"top": ((c[0] - 0.03, c[1] - 0.02, 1.15), (c[0], c[1], 0.0)),
         "placket_34": ((sn[0] - 0.34, sn[1] - 0.30, 0.30), (sn[0], sn[1], 0.01))}
'''+s[b:]
s=s.replace('vest_three_views.png','vest_top_placket.png')
open("scripts/s11_render_vest4.py","w").write(s)
