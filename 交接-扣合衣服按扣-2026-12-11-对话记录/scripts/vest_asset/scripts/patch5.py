t=open("scripts/a3b_flatten_geo.py").read()
i=t.index("D=P[u[:,1]]-P[u[:,0]]; lxy=np.linalg.norm(D[:,:2],axis=1); tgt=")
fix='''
nbr=[[] for _ in range(n)]
for x_,y_ in u: nbr[x_].append(y_); nbr[y_].append(x_)
fr_=front[T].sum(1); expect=np.where(fr_>=2,1,-1)
pure=(fr_==3)|(fr_==0)
def badfaces(P):
    a=P[T[:,0],:2];b=P[T[:,1],:2];c=P[T[:,2],:2]
    sa=0.5*((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
    return pure&(sa*expect<1e-6)
for rnd in range(300):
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
'''
t=t[:i]+fix+t[i:]
open("scripts/a3b_flatten_geo.py","w").write(t)
