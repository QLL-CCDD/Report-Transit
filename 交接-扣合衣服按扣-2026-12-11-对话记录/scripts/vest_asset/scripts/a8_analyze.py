import numpy as np, sys, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.spatial import cKDTree
D=np.load(sys.argv[1]+"/settled.npz"); key=sys.argv[2] if len(sys.argv)>2 else "final"
P0=D["P0"]; X=D[key]; T=D["T"]; n=len(X)
e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); u,c=np.unique(e,axis=0,return_counts=True)
L0=np.linalg.norm(P0[u[:,0]]-P0[u[:,1]],axis=1); L=np.linalg.norm(X[u[:,0]]-X[u[:,1]],axis=1); r=L/L0-1
print("strain pct1/50/99",np.percentile(r,[1,50,99]),"rms",np.sqrt((r**2).mean()),"max|",abs(r).max())
# layer by rest geometry: front if face rest normal z>0 ... use rest tube z vs slice mid
y=P0[:,0]; 
fn=np.cross(P0[T[:,1]]-P0[T[:,0]],P0[T[:,2]]-P0[T[:,0]])
cen=P0[T].mean(1); 
# rest-orientation: outward normal sign relative to tube axis centre -> use normal.z at rest (up=front)
nz0=fn[:,2]; nz=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]])[:,2]
big=np.abs(nz0)>0.5*np.linalg.norm(fn,axis=1)   # faces clearly facing up/down at rest (front/back panels)
inv=(nz*nz0<0)&big
print("faces with rest |nz| dominant",big.sum(),"inverted (normal z flipped vs rest)",inv.sum())
# flat-state orientation test: front faces should face +z, back -z
zc=X[T].mean(1)[:,2]
print("z range",X[:,2].min(),X[:,2].max(),"bbox",X.min(0),X.max(0),"size",X.max(0)-X.min(0))
nz_all=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]])[:,2]
print("faces up",(nz_all>0).sum(),"down",(nz_all<0).sum())
# z histogram
print("z hist",np.histogram(X[:,2],bins=12)[0],np.round(np.linspace(X[:,2].min(),X[:,2].max(),13),4))
fig,ax=plt.subplots(1,2,figsize=(16,8))
a=ax[0]; sc=a.scatter(X[:,1],X[:,0],s=5,c=X[:,2],cmap="viridis"); plt.colorbar(sc,ax=a); a.set_aspect("equal"); a.invert_yaxis()
a=ax[1]; a.scatter(X[:,1],X[:,2],s=3); 
plt.savefig(sys.argv[1]+"/"+key+".png",dpi=55)
