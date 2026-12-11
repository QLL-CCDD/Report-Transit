import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pxr import Usd,UsdGeom
s=Usd.Stage.Open("/root/autodl-tmp/qll/issue645_garment_snap/garm_peek/TCNO_Top243/TCNO_Top243_obj.usd")
m=UsdGeom.Mesh(s.GetPrimAtPath("/World/mesh"))
p=np.array(m.GetPointsAttr().Get())*0.01
f=np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
fig,ax=plt.subplots(1,3,figsize=(18,6))
for a,(i,j,t) in zip(ax,[(0,1,"x-y (front view along z)"),(0,2,"x-z (top view)"),(2,1,"z-y side")]):
    sc=a.scatter(p[:,i],p[:,j],c=p[:,3-i-j],s=3); a.set_aspect("equal"); a.set_title(t); plt.colorbar(sc,ax=a)
plt.savefig("peek.png",dpi=70)
