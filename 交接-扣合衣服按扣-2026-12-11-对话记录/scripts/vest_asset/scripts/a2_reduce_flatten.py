import numpy as np, sys, json, hashlib, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from pxr import Usd,UsdGeom
SRC="scan2/Garment_Tops_NoCollar_noSleeve_FrontOpen_TNNO_052_TNNO_052_obj.usd"
TARGET=int(sys.argv[1]) if len(sys.argv)>1 else 1900
s=Usd.Stage.Open(SRC); mm=UsdGeom.Mesh(s.GetPrimAtPath("/World/mesh"))
P=np.array(mm.GetPointsAttr().Get(),float)*UsdGeom.GetStageMetersPerUnit(s)
F=np.array(mm.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
# slit centre x
XC=float(np.median(P[(P[:,2]>0.15)&(P[:,1]<1.4)][:,0])); print("slit centre x",XC)
front_centre=(np.abs(P[:,0]-XC)<0.04)&(P[:,2]>0.05)
side=np.where(front_centre,(P[:,0]>XC).astype(int)+1,0)

def fill_small_holes(T,maxlen=12):
    from collections import defaultdict
    for _ in range(5):
        dirs=defaultdict(int)
        for a,b,c in T:
            dirs[(a,b)]+=1; dirs[(b,c)]+=1; dirs[(c,a)]+=1
        bd=[(a,b) for (a,b) in dirs if (b,a) not in dirs]
        ee=defaultdict(list)
        for a,b in bd: ee[a].append(b)
        used=set(); new=[]
        for a0,b0 in bd:
            if (a0,b0) in used: continue
            loop=[a0]; cur=(a0,b0); ok=True
            while True:
                used.add(cur); a,b=cur
                if b==loop[0]: break
                loop.append(b)
                cands=[x for x in ee[b] if (b,x) not in used]
                if len(loop)>maxlen+1 or not cands: ok=False; break
                cur=(b,cands[0])
            if ok and 3<=len(loop)<=maxlen:
                r=loop[::-1]
                for i in range(1,len(r)-1): new.append([r[0],r[i],r[i+1]])
        if not new: break
        T=np.vstack([T,np.array(new)])
    return T
def cluster(voxel):
    k=np.floor(P/voxel).astype(np.int64)
    key=np.concatenate([k,side[:,None]],1)
    _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
    n=inv.max()+1; cnt=np.bincount(inv,minlength=n)
    Q=np.stack([np.bincount(inv,P[:,i],minlength=n)/cnt for i in range(3)],1)
    T=inv[F]
    T=T[(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2])]
    _,keep=np.unique(np.sort(T,1),axis=0,return_index=True); T=T[np.sort(keep)]
    # remove non-manifold edges: drop faces on edges with >2 faces (repeat)
    for _ in range(20):
        e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1)
        u,inv2,c=np.unique(e,axis=0,return_inverse=True,return_counts=True)
        bad=c[inv2.ravel()]>2
        badf=bad.reshape(3,-1) if False else bad.reshape(-1)
        nf=len(T); fb=np.zeros(nf,bool)
        for j in range(3): fb|=badf[j*nf:(j+1)*nf]
        if not fb.any(): break
        T=T[~fb]
    T=fill_small_holes(T)
    # keep largest component, compact
    A=sp.coo_matrix((np.ones(len(T)*3),(T[:,[0,1,2]].ravel(),T[:,[1,2,0]].ravel())),shape=(n,n))
    nc,lab=connected_components(A,directed=False)
    used=np.unique(T); 
    big=np.bincount(lab[used]).argmax(); T=T[lab[T[:,0]]==big]
    used,inv3=np.unique(T,return_inverse=True)
    return Q[used],inv3.reshape(T.shape)

from collections import defaultdict
def check(Q,T):
    e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1)
    u,c=np.unique(e,axis=0,return_counts=True); b=u[c==1]
    adj=defaultdict(list)
    for a,bb in b: adj[a].append(bb); adj[bb].append(a)
    deg=max(len(v) for v in adj.values())
    seen=set(); loops=[]
    for st in adj:
        if st in seen: continue
        comp=[];stack=[st]
        while stack:
            x=stack.pop()
            if x in seen: continue
            seen.add(x);comp.append(x);stack+=adj[x]
        loops.append(len(comp))
    # vertex-manifold: number of face-fans around each vertex must be 1
    return int((c>2).sum()),deg,sorted(loops,reverse=True)
res=[]
for v in np.linspace(0.0150,0.0230,81):
    Q,T=cluster(v); nm,deg,loops=check(Q,T)
    ok=(nm==0 and deg<=2 and len(loops)==3)
    res.append((v,len(Q),ok,loops)); 
    if ok and 1500<=len(Q)<=2200: print("OK",round(v,5),len(Q),len(T),loops,flush=True)
good=[r for r in res if r[2] and 1500<=r[1]<=2200]
print(len(good),"good")
v=min(good,key=lambda r:abs(r[1]-TARGET))[0]
Q,T=cluster(v); print("chosen voxel",v,len(Q),len(T),check(Q,T))
np.savez("reduced3d.npz",Q=Q,T=T,xc=XC)
