import numpy as np, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from collections import defaultdict
d=np.load("reduced3d.npz"); Q=d["Q"]; T=d["T"]; XC=float(d["xc"]); n=len(Q)
e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1)
u,c=np.unique(e,axis=0,return_counts=True); b=u[c==1]
print("edges",len(u),"nonmanifold",int((c>2).sum()),"boundary",len(b))
adj=defaultdict(list)
for a,bb in b: adj[a].append(bb); adj[bb].append(a)
print("bnd maxdeg",max(len(v) for v in adj.values()))
seen=set(); loops=[]
for st in adj:
    if st in seen: continue
    comp=[];stack=[st]
    while stack:
        x=stack.pop()
        if x in seen: continue
        seen.add(x);comp.append(x);stack+=adj[x]
    loops.append(comp)
print("loops",[len(l) for l in loops])
L0=np.linalg.norm(Q[u[:,0]]-Q[u[:,1]],axis=1); print("edge mm p5/50/95",np.percentile(L0,[5,50,95])*1e3)
# slit gap in 3D
sl=[v for v in max(loops,key=len) if abs(Q[v,0]-XC)<0.04 and Q[v,2]>0.05]
L=[v for v in sl if Q[v,0]<XC]; R=[v for v in sl if Q[v,0]>=XC]
from scipy.spatial import cKDTree
dd,_=cKDTree(Q[R]).query(Q[L]); print("slit nL nR",len(L),len(R),"min/med gap mm",dd.min()*1e3,np.median(dd)*1e3)
# layer classification: per y-slice mid z
y=Q[:,1]; front=np.zeros(n,bool)
bins=np.floor((y-y.min())/0.01).astype(int)
for bi in np.unique(bins):
    k=bins==bi; z=Q[k,2]; front[k]=z>0.5*(z.max()+z.min())
# smooth classification via neighbours majority
for _ in range(3):
    A=np.zeros(n); cnt=np.zeros(n)
    for a,bb in u: A[a]+=front[bb]; A[bb]+=front[a]; cnt[a]+=1; cnt[bb]+=1
    front=(A/cnt>0.5)|(front&(A/cnt==0.5))
GAP=0.004
# robot-frame rotation: X=-y_g, Y=x_g (neck toward robot); asset coords relative: X_a=-(y-1.36)
Y0=1.36
pos=np.stack([-(Q[:,1]-Y0), Q[:,0]-XC, np.where(front,GAP,0.0)],1)
# init: per-slice ring perimeter based width scale
s_y=np.ones(n)
for bi in np.unique(bins):
    k=np.where(bins==bi)[0]
    if len(k)<12: continue
    pts=Q[k][:,[0,2]]; c0=pts.mean(0); ang=np.arctan2(pts[:,1]-c0[1],pts[:,0]-c0[0]); o=np.argsort(ang); r=pts[o]
    per=np.linalg.norm(np.diff(np.vstack([r,r[:1]]),axis=0),axis=1).sum()
    half=0.5*(pts[:,0].max()-pts[:,0].min())
    s_y[k]=np.clip(0.5*per/max(2*half,1e-3)*1.0,1.0,1.35)
print("scale range",s_y.min(),s_y.max())
pos[:,1]*=s_y
# init xy: plain projection, then PBD edge relax in xy with fixed z
P=pos.copy()
# extra initial spread: scale Y (cross-width) by arclength ratio estimate
for it in range(6000):
    D=P[u[:,1]]-P[u[:,0]]; l=np.linalg.norm(D,axis=1)+1e-12
    dz=P[u[:,1],2]-P[u[:,0],2]
    tgt=np.sqrt(np.maximum(L0**2-dz**2,1e-8))
    # xy only
    Dxy=D[:,:2]; lxy=np.linalg.norm(Dxy,axis=1)+1e-12
    corr=(0.5*(1-tgt/lxy))[:,None]*Dxy
    delta=np.zeros((n,2)); w=np.zeros(n)
    np.add.at(delta,u[:,0],corr); np.add.at(delta,u[:,1],-corr)
    np.add.at(w,u[:,0],1); np.add.at(w,u[:,1],1)
    P[:,:2]+=0.9*delta/w[:,None]
    if it%1000==0: print(it,"strain rms",float(np.sqrt(np.mean((lxy/tgt-1)**2))),flush=True)
D=P[u[:,1]]-P[u[:,0]]; lxy=np.linalg.norm(D[:,:2],axis=1); dz=D[:,2]; tgt=np.sqrt(np.maximum(L0**2-dz**2,1e-8))
print("final strain max",np.abs(lxy/tgt-1).max(),"rms",np.sqrt(np.mean((lxy/tgt-1)**2)))
print("bbox",P.min(0),P.max(0))
np.savez("flat0.npz",P=P,T=T,front=front,Q=Q,loops0=np.array(max(loops,key=len)))
fig,ax=plt.subplots(1,2,figsize=(16,8))
ax[0].scatter(Q[:,0],Q[:,1],s=3,c=front,cmap="coolwarm")
for a,(i,j) in zip([ax[1]],[(0,1)]):
    a.scatter(P[:,1],P[:,0],s=4,c=front,cmap="coolwarm")
    for l in loops: a.scatter(P[l,1],P[l,0],s=1,c="k")
    a.set_aspect("equal")
plt.savefig("flat0.png",dpi=55)
