import numpy as np
from pxr import Usd,UsdGeom
from scipy.spatial import cKDTree
s=Usd.Stage.Open("/root/autodl-tmp/qll/issue645_garment_snap/garm_peek/TCNO_Top243/TCNO_Top243_obj.usd")
m=UsdGeom.Mesh(s.GetPrimAtPath("/World/mesh"))
p=np.array(m.GetPointsAttr().Get())*0.01
f=np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
pr=np.array(sorted(cKDTree(p).query_pairs(1e-4)))
q=p[pr[:,0]]; print(q.min(0),q.max(0)); print(np.round(q[:10],3))
# graph distance between pair members
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); w=np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1)
A=sp.coo_matrix((w,(e[:,0],e[:,1])),shape=(len(p),)*2).tocsr(); A=A.maximum(A.T)
d=dijkstra(A,indices=pr[:12,0]); print([round(d[i,pr[i,1]],3) for i in range(12)])
# edge lengths
print(np.percentile(w,[0,1,50,99,100]))
# front center strip x within 5mm: list verts at z>0.05
sel=np.where((abs(p[:,0])<0.006)&(p[:,2]>0.0))[0]; print(len(sel)); print(np.round(p[sel][np.argsort(p[sel][:,1])][:40],3))
