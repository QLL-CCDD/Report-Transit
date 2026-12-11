import os, sys, numpy as np
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pxr import Usd, UsdGeom
files = sys.argv[2:]; out = sys.argv[1]
fig = plt.figure(figsize=(6 * len(files) / 2, 12))
for i, f in enumerate(files):
    st = Usd.Stage.Open(f); mpu = UsdGeom.GetStageMetersPerUnit(st); P, F = [], []
    for prim in st.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim); pts = np.array(m.GetPointsAttr().Get(), float)
            cnt = np.array(m.GetFaceVertexCountsAttr().Get()); idx = np.array(m.GetFaceVertexIndicesAttr().Get())
            off = sum(len(x) for x in P); tris = []; k = 0
            for c in cnt:
                fv = idx[k:k + c]; k += c
                for j in range(1, c - 1): tris.append([fv[0], fv[j], fv[j + 1]])
            P.append(pts); F.append(np.array(tris) + off)
    V = np.concatenate(P) * mpu; T = np.concatenate(F); V = V - V.mean(0)
    Vp = V[:, [0, 2, 1]]  # plot X=x, Y=z(front), Z=y(up)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True); be = u[c == 1]
    bb = V.max(0) - V.min(0); name = os.path.basename(f).split("_FrontOpen_")[-1].replace("_obj.usd", "")
    name = name[: len(name) // 2] if name[: len(name) // 2] == name[len(name) // 2 + 1:] else name
    for row, (elev, azim) in enumerate([(5, 90), (30, 55)]):
        ax = fig.add_subplot(2, len(files), row * len(files) + i + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(Vp[T], facecolor=(0.75, 0.68, 0.55, 1), edgecolor=(0.3, 0.25, 0.2, 0.25), linewidths=0.1))
        for a, b in be: ax.plot(*zip(Vp[a], Vp[b]), color="red", lw=1.0)
        r = bb.max() / 2; ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r); ax.view_init(elev, azim); ax.set_axis_off()
        if row == 0: ax.set_title(f"{name}\n{len(V)} verts  {bb[0]:.2f}x{bb[1]:.2f} m", fontsize=10)
fig.savefig(out, dpi=80, bbox_inches="tight")
