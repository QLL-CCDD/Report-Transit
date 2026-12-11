import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pxr import Usd,UsdGeom
s=Usd.Stage.Open("/root/autodl-tmp/qll/issue645_garment_snap/garm_peek/TCNO_Top243/TCNO_Top243_obj.usd")
m=UsdGeom.Mesh(s.GetPrimAtPath("/World/mesh"))
p=np.array(m.GetPointsAttr().Get())*0.01
f=np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
from scipy.spatial import cKDTree
t=cKDTree(p); pr=t.query_pairs(1e-4); print("coincident pairs",len(pr))
pr=t.query_pairs(3e-3); print("pairs<3mm",len(pr))
sub={}
for c in m.GetPrim().GetChildren():
    g=UsdGeom.Subset(c); idx=np.array(g.GetIndicesAttr().Get()); sub[c.GetName()]=idx; print(c.GetName(),len(idx))
lab=np.zeros(len(f),int)
for k,(n,i) in enumerate(sub.items()): lab[i]=k+1
vl=np.zeros(len(p));
for k in (1,2): vl[f[lab==k].ravel()]=k
fig,ax=plt.subplots(1,3,figsize=(18,6))
for a,(i,j) in zip(ax,[(0,1),(0,2),(2,1)]):
    a.scatter(p[:,i],p[:,j],s=3,c=vl,cmap="coolwarm"); a.set_aspect("equal")
plt.savefig("sub.png",dpi=70)
print(open("/dev/null").read())
tc=np.array(m.GetPrimvar("st").Get()) if m.GetPrimvar("st") else None
print(None if tc is None else (tc.shape,tc.min(0),tc.max(0)))
