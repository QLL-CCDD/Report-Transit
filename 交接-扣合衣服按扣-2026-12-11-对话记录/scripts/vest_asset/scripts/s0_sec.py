import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pxr import Usd,UsdGeom
s=Usd.Stage.Open("/root/autodl-tmp/qll/issue645_garment_snap/garm_peek/TCNO_Top243/TCNO_Top243_obj.usd")
m=UsdGeom.Mesh(s.GetPrimAtPath("/World/mesh"))
p=np.array(m.GetPointsAttr().Get())*0.01
fig,ax=plt.subplots(2,3,figsize=(18,9))
for a,y in zip(ax.ravel(),[1.2,1.28,1.34,1.40,1.46,1.51]):
    k=abs(p[:,1]-y)<0.007; a.scatter(p[k,0],p[k,2],s=12); a.set_aspect("equal"); a.set_title("y=%.2f"%y); a.set_xlim(-.2,.2);a.set_ylim(-.15,.2)
plt.savefig("sec.png",dpi=60)
