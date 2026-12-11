import numpy as np, sys, json
from scipy.spatial import cKDTree
D=np.load(sys.argv[1]+"/settled.npz"); X=D["final"]; P0=D["P0"]; T=D["T"]; Q=D["Q"]; XC=float(D["xc"])
F=np.load("flat0.npz"); sL=F["sL"]; sR=F["sR"]
e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); u=np.unique(e,axis=0)
r=np.linalg.norm(X[u[:,0]]-X[u[:,1]],axis=1)/np.linalg.norm(P0[u[:,0]]-P0[u[:,1]],axis=1)-1
print("(d) strain rms",np.sqrt((r**2).mean()),"max",abs(r).max())
# layer by rest-tube z (front = upper half per slice of P0 x)
front=np.zeros(len(X),bool); bins=np.floor((P0[:,0]-P0[:,0].min())/0.012).astype(int)
for b in np.unique(bins):
    k=bins==b; z=P0[k,2]; front[k]=z>0.5*(z.max()+z.min())
# snap row X=0 (y_g=1.36): placket region |X|<0.04? use +-4cm around slit and X within +-4cm
reg=(np.abs(X[:,0]-0.0)<0.06)&(np.abs(X[:,1])<0.04)
print("placket-region verts",reg.sum(),"front",(reg&front).sum())
fr=reg&front; bk=reg&~front
print("(a) front-layer z max/mean in region",X[fr,2].max() if fr.any() else None,X[fr,2].mean() if fr.any() else None,"back z max",X[bk,2].max() if bk.any() else None)
print("    front above back? mean dz",(X[fr,2].mean()-X[bk,2].mean()) if fr.any() and bk.any() else None)
# (b) slit
sel=lambda s:s[np.abs(X[s,0])<0.06]
a=sel(sL); b=sel(sR); print("slit verts in snap region L/R",len(a),len(b))
if len(a) and len(b):
    d,_=cKDTree(X[b,:2]).query(X[a,:2]); print("(b) gap mm min/med/max",d.min()*1e3,np.median(d)*1e3,d.max()*1e3)
    print("    L mean Y",X[a,1].mean(),"R mean Y",X[b,1].mean(),"L min Y",X[a,1].min(),"R max Y",X[b,1].max())
# whole slit
dd,_=cKDTree(X[sR,:2]).query(X[sL,:2]); print("whole slit gap mm min/med",dd.min()*1e3,np.median(dd)*1e3)
# inverted faces in region (rest orientation)
nz0=np.cross(P0[T[:,1]]-P0[T[:,0]],P0[T[:,2]]-P0[T[:,0]])[:,2]; nz=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]])[:,2]
cen=X[T].mean(1); inreg=(np.abs(cen[:,0])<0.08)&(np.abs(cen[:,1])<0.06)
big=np.abs(nz0)>0.5*np.linalg.norm(np.cross(P0[T[:,1]]-P0[T[:,0]],P0[T[:,2]]-P0[T[:,0]]),axis=1)
print("inverted total",int(((nz*nz0<0)&big).sum()),"in region",int(((nz*nz0<0)&big&inreg).sum()),"of",int((inreg&big).sum()))
print("global z max",X[:,2].max(),"p95",np.percentile(X[:,2],95),"size",X.max(0)-X.min(0))
