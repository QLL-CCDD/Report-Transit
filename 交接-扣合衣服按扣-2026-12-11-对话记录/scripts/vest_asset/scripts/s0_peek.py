import numpy as np
from pxr import Usd,UsdGeom
s=Usd.Stage.Open("/root/autodl-tmp/qll/issue645_garment_snap/garm_peek/TCNO_Top243/TCNO_Top243_obj.usd")
m=UsdGeom.Mesh(s.GetPrimAtPath("/World/mesh"))
p=np.array(m.GetPointsAttr().Get())*0.01
print(p.shape, p.min(0),p.max(0),p.mean(0))
print("xform",UsdGeom.Xformable(m).GetLocalTransformation())
print(UsdGeom.Xformable(s.GetPrimAtPath("/World")).GetLocalTransformation())
q=p-p.mean(0); u,sv,vt=np.linalg.svd(q,full_matrices=False); print(sv/np.sqrt(len(p)),vt)
for a in range(3): print(a,np.histogram(p[:,a],bins=12)[0])
n=np.array(m.GetNormalsAttr().Get()); print(len(n), m.GetNormalsInterpolation())
print(m.GetPrimvarsAPI().GetPrimvar("st") and "st")
