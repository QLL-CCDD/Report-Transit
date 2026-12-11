import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pxr import Usd,UsdGeom
from collections import defaultdict
s=Usd.Stage.Open("/root/autodl-tmp/qll/issue645_garment_snap/garm_peek/TCNO_Top243/TCNO_Top243_obj.usd")
m=UsdGeom.Mesh(s.GetPrimAtPath("/World/mesh"))
p=np.array(m.GetPointsAttr().Get())*0.01
f=np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1)
u,c=np.unique(e,axis=0,return_counts=True); b=u[c==1]
adj=defaultdict(list)
for a,bb in b: adj[a].append(bb); adj[bb].append(a)
seen=set(); loops=[]
for st in adj:
    if st in seen: continue
    comp=[];stack=[st]
    while stack:
        x=stack.pop()
        if x in seen: continue
        seen.add(x);comp.append(x);stack+=adj[x]
    loops.append(comp)
print("boundary comps",[len(l) for l in loops], "maxdeg",max(len(v) for v in adj.values()))
fig,ax=plt.subplots(1,3,figsize=(18,6))
cols="rgbcmyk"
for a,(i,j) in zip(ax,[(0,1),(0,2),(2,1)]):
    a.scatter(p[:,i],p[:,j],s=1,c="0.8")
    for k,l in enumerate(loops):
        a.scatter(p[l,i],p[l,j],s=6,c=cols[k%7],label=str(k)+":"+str(len(l)))
    a.set_aspect("equal"); a.legend()
plt.savefig("loops.png",dpi=70)
for k,l in enumerate(loops): print(k,len(l),p[l].min(0).round(3),p[l].max(0).round(3))
