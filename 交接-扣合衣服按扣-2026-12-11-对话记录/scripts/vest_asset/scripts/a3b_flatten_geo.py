import numpy as np, json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from collections import defaultdict
d=np.load("reduced3d.npz"); Q=d["Q"]; T=d["T"]; XC=float(d["xc"]); n=len(Q)
e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1)
u,c=np.unique(e,axis=0,return_counts=True); b=u[c==1]
L0=np.linalg.norm(Q[u[:,0]]-Q[u[:,1]],axis=1)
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
big=max(loops,key=len)
slit=[v for v in big if abs(Q[v,0]-XC)<0.04 and Q[v,2]>0.05]
sL=np.array([v for v in slit if Q[v,0]>XC]); sR=np.array([v for v in slit if Q[v,0]<=XC])
print("slit verts L/R",len(sL),len(sR))
A=sp.coo_matrix((np.concatenate([L0,L0]),(np.concatenate([u[:,0],u[:,1]]),np.concatenate([u[:,1],u[:,0]]))),shape=(n,n)).tocsr()
dL=dijkstra(A,indices=sL,min_only=True); dR=dijkstra(A,indices=sR,min_only=True)
left=dL<dR
dd=np.where(left,dL,dR)
bins=np.floor((Q[:,1]-Q[:,1].min())/0.012).astype(int)
dmax=np.zeros(n)
for bi in np.unique(bins):
    for h in (True,False):
        k=(bins==bi)&(left==h)
        if k.sum(): dmax[k]=dd[k].max()
front=dd<0.5*dmax
sg=np.where(left,1.0,-1.0)
Yf=sg*np.where(front,dd,dmax-dd)
GAP=0.004; Y0=1.36
P=np.stack([-(Q[:,1]-Y0),Yf,np.where(front,GAP,0.0)],1)
P[:,1]+=np.where(front,sg*0.0125*np.clip(1-np.abs(P[:,1])/0.15,0,1),0.0)
np.savez("flat_init.npz",P=P.copy())
# PBD refine
for it in range(3000):
    D=P[u[:,1]]-P[u[:,0]]; dz=D[:,2]
    tgt=np.sqrt(np.maximum(L0**2-dz**2,1e-8)); Dxy=D[:,:2]; lxy=np.linalg.norm(Dxy,axis=1)+1e-12
    corr=(0.5*(1-tgt/lxy))[:,None]*Dxy
    delta=np.zeros((n,2)); w=np.zeros(n)
    np.add.at(delta,u[:,0],corr); np.add.at(delta,u[:,1],-corr); np.add.at(w,u[:,0],1); np.add.at(w,u[:,1],1)
    P[:,:2]+=0.8*delta/w[:,None]
    if it%500==0: print(it,float(np.sqrt(np.mean((lxy/tgt-1)**2))),flush=True)

nbr=[[] for _ in range(n)]
for x_,y_ in u: nbr[x_].append(y_); nbr[y_].append(x_)
fr_=front[T].sum(1); expect=np.where(fr_>=2,1,-1)
pure=(fr_==3)|(fr_==0)
def badfaces(P):
    a=P[T[:,0],:2];b=P[T[:,1],:2];c=P[T[:,2],:2]
    sa=0.5*((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
    return pure&(sa*expect<1e-6)
for rnd in range(0):
    bf=badfaces(P)
    if rnd%50==0: print("round",rnd,"bad pure faces",int(bf.sum()),flush=True)
    if bf.sum()==0: break
    vs=np.unique(T[bf])
    # also neighbours for stronger smoothing
    Pn=P.copy()
    for v in vs: Pn[v,:2]=0.5*P[v,:2]+0.5*P[nbr[v],:2].mean(0)
    P=Pn
    for it in range(15):
        D=P[u[:,1]]-P[u[:,0]]; dz=D[:,2]
        tgt=np.sqrt(np.maximum(L0**2-dz**2,1e-8)); Dxy=D[:,:2]; lxy=np.linalg.norm(Dxy,axis=1)+1e-12
        corr=(0.5*(1-tgt/lxy))[:,None]*Dxy
        delta=np.zeros((n,2)); w=np.zeros(n)
        np.add.at(delta,u[:,0],corr); np.add.at(delta,u[:,1],-corr); np.add.at(w,u[:,0],1); np.add.at(w,u[:,1],1)
        P[:,:2]+=0.5*delta/w[:,None]
print("final bad pure faces",int(badfaces(P).sum()))
D=P[u[:,1]]-P[u[:,0]]; lxy=np.linalg.norm(D[:,:2],axis=1); tgt=np.sqrt(np.maximum(L0**2-D[:,2]**2,1e-8))
print("strain max",np.abs(lxy/tgt-1).max(),"rms",np.sqrt(np.mean((lxy/tgt-1)**2)))
a=P[T[:,0],:2];b_=P[T[:,1],:2];c_=P[T[:,2],:2]
sa=0.5*((b_[:,0]-a[:,0])*(c_[:,1]-a[:,1])-(b_[:,1]-a[:,1])*(c_[:,0]-a[:,0]))
fr=front[T].sum(1)
for nm,k in (("front",fr==3),("back",fr==0),("mixed",(fr>0)&(fr<3))):
    print(nm,"pos",(sa[k]>0).sum(),"neg",(sa[k]<0).sum())
print("bbox",P.min(0),P.max(0))
np.savez("flat0.npz",P=P,T=T,front=front,Q=Q,loops0=np.array(big),sL=sL,sR=sR)
fig,ax=plt.subplots(1,2,figsize=(18,9))
for a_,sel,t in ((ax[0],front,"front"),(ax[1],~front,"back")):
    a_.scatter(P[sel,1],P[sel,0],s=4,c="b" if t=="front" else "r")
    for l in loops: a_.scatter(P[l,1],P[l,0],s=3,c="k")
    a_.scatter(P[sL,1],P[sL,0],s=10,c="g"); a_.scatter(P[sR,1],P[sR,0],s=10,c="m"); a_.set_aspect("equal"); a_.invert_yaxis(); a_.set_title(t)
plt.savefig("flat1.png",dpi=50)
