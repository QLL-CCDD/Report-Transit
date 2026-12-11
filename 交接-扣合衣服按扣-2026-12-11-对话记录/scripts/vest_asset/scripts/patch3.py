s=open("scripts/a2_reduce_flatten.py").read()
i=s.index("lo,hi=0.004,0.04")
s=s[:i]+'''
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
'''
open("scripts/a2_reduce_flatten.py","w").write(s)
