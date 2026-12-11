import numpy as np, sys, glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pxr import Usd,UsdGeom
from collections import defaultdict
fn=glob.glob("scan2/*TNNO_052_obj.usd")[0]; print(fn)
s=Usd.Stage.Open(fn); print(UsdGeom.GetStageUpAxis(s),UsdGeom.GetStageMetersPerUnit(s))
for pr in s.Traverse():
    if pr.IsA(UsdGeom.Mesh):
        m=UsdGeom.Mesh(pr); print(pr.GetPath(),len(m.GetPointsAttr().Get()),len(m.GetFaceVertexCountsAttr().Get()),[c.GetName() for c in pr.GetChildren()])
mm=[UsdGeom.Mesh(p) for p in s.Traverse() if p.IsA(UsdGeom.Mesh)][0]
mpu=UsdGeom.GetStageMetersPerUnit(s)
p=np.array(mm.GetPointsAttr().Get())*mpu; f=np.array(mm.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
print(p.min(0),p.max(0))
e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1)
u,c=np.unique(e,axis=0,return_counts=True); b=u[c==1]; print("bnd",len(b),"nm",(c>2).sum())
adj=defaultdict(list)
for a,bb in b: adj[a].append(bb); adj[bb].append(a)
print("maxdeg",max(len(v) for v in adj.values()))
seen=set(); loops=[]
for st in adj:
    if st in seen: continue
    comp=[];stack=[st]
    while stack:
        x=stack.pop()
        if x in seen: continue
        seen.add(x);comp.append(x);stack+=adj[x]
    loops.append(comp)
print([len(l) for l in loops])
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
A=sp.coo_matrix((np.ones(len(u)),(u[:,0],u[:,1])),shape=(len(p),)*2); print("components",connected_components(A,directed=False)[0])
from scipy.spatial import cKDTree
print("coincident",len(cKDTree(p).query_pairs(1e-4)))
fig,ax=plt.subplots(1,3,figsize=(18,7)); cols="rgbcmyk"
for a,(i,j) in zip(ax,[(0,1),(0,2),(2,1)]):
    a.scatter(p[:,i],p[:,j],s=1,c="0.8")
    for k,l in enumerate(loops): a.scatter(p[l,i],p[l,j],s=5,c=cols[k%7],label="%d:%d"%(k,len(l)))
    a.set_aspect("equal"); a.legend()
plt.savefig("t052.png",dpi=60)
for k,l in enumerate(loops): print(k,len(l),p[l].min(0).round(3),p[l].max(0).round(3))
