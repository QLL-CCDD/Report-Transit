import numpy as np
d=np.load("flat0.npz"); T=d["T"];front=d["front"];Q=d["Q"]; P=np.load("flat_init.npz")["P"]
e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); u=np.unique(e,axis=0)
L0=np.linalg.norm(Q[u[:,0]]-Q[u[:,1]],axis=1)
D=P[u[:,1]]-P[u[:,0]]; l=np.linalg.norm(D[:,:2],axis=1); tgt=np.sqrt(np.maximum(L0**2-D[:,2]**2,1e-8))
r=l/tgt; print("strain pcts",np.percentile(r,[1,5,50,95,99]),"rms",np.sqrt(np.mean((r-1)**2)))
a=P[T[:,0],:2];b=P[T[:,1],:2];c=P[T[:,2],:2]
sa=0.5*((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
fr=front[T].sum(1); ex=np.where(fr>=2,1,-1); pure=(fr==3)|(fr==0)
print("pure bad",int((pure&(sa*ex<=0)).sum()),"of",int(pure.sum()),"mixed",int((~pure).sum()))
