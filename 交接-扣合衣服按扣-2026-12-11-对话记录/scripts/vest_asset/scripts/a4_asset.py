import numpy as np, json, hashlib, os, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.spatial import cKDTree
d=np.load("flat0.npz"); P=d["P"].copy(); T=d["T"]; front=d["front"]; loop0=d["loops0"]; n=len(P)
XOFF=0.0
# signed area (xy) per face, expected sign: +front-up, - for back
a=P[T[:,0],:2];b=P[T[:,1],:2];c=P[T[:,2],:2]
sa=0.5*((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
fr=front[T].sum(1)
print("faces front/back/mixed",(fr==3).sum(),(fr==0).sum(),((fr>0)&(fr<3)).sum())
# orientation consistent check using original winding: normal sign of 3D original vs layer
# in flat frame, faces on same layer should have constant sign
for name,k in (("front",fr==3),("back",fr==0)):
    print(name,"pos",(sa[k]>1e-8).sum(),"neg",(sa[k]<-1e-8).sum(),"zero",(abs(sa[k])<=1e-8).sum())
# Edges
e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); u,c_=np.unique(e,axis=0,return_counts=True)
bnd=np.unique(u[c_==1])
# slit: boundary verts of the big loop, front layer, |Y|<0.04
Y=P[:,1]; X=P[:,0]
slL=d["sL"]; slR=d["sR"]; sl=np.concatenate([slL,slR])
print("slit boundary verts L/R",len(slL),len(slR))
dd,_=cKDTree(P[slR,:2]).query(P[slL,:2]); print("slit gap mm min/med/max",dd.min()*1e3,np.median(dd)*1e3,dd.max()*1e3)
print("slit L Y range",Y[slL].min(),Y[slL].max(),"R",Y[slR].min(),Y[slR].max())
# slit extent in X
print("slit X range",X[sl].min(),X[sl].max())
# snap height: 0.0 in asset frame corresponds to y_g=1.36
XS=0.0
sel_front=np.where(front)[0]
def strip(sl_side,sign):
    t=cKDTree(P[sl_side,:2])
    dist,_=t.query(P[:,:2])
    m=front&(np.sign(Y)==sign)&(dist<0.03)&(abs(X-XS)<0.08)
    return np.where(m)[0]
pL=strip(slL,1); pR=strip(slR,-1)
print("placket sizes",len(pL),len(pR))
def nearest(pt,cand=None):
    cand=sel_front if cand is None else cand
    dd=np.linalg.norm(P[cand,:2]-np.array(pt),axis=1); i=cand[dd.argmin()]; return int(i),float(dd.min())
# slit edge centres at X=XS
eL=P[slL][np.argmin(abs(X[slL]-XS))]; eR=P[slR][np.argmin(abs(X[slR]-XS))]
print("slit edge at snap X: L y",eL[1],"R y",eR[1])
named={}; moved={}
def add(name,pt,cand=None):
    i,dm=nearest(pt,cand); named[name]=i; moved[name]=round(dm,4)
add("snap_L",(XS,eL[1]+0.015),pL); add("snap_R",(XS,eR[1]-0.015),pR)
add("grip_L",(XS+0.03,eL[1]+0.045)); add("grip_R",(XS+0.03,eR[1]-0.045))
# frame points
fb=np.where(front)[0]
neck=fb[(X[fb]<X.min()+0.03)]
add("collar_L",(X.min()+0.01,Y.max()*0.6)); add("collar_R",(X.min()+0.01,Y.min()*0.6))
add("hem_L",(X.max()-0.01,Y.max()-0.02)); add("hem_R",(X.max()-0.01,Y.min()+0.02))
add("slit_top",(P[sl][:,0].min(),0.0)); add("slit_bottom",(P[sl][:,0].max(),0.0))
add("center",(XS+0.12,0.0)); 
add("side_L",(XS,Y.max()-0.02)); add("side_R",(XS,Y.min()+0.02))
print(named,moved)
frame_points=["collar_L","collar_R","hem_L","hem_R","slit_top","slit_bottom","center","side_L","side_R","snap_L","snap_R","grip_L","grip_R"]
os.makedirs(sys.argv[1],exist_ok=False)
out=sys.argv[1]
from pxr import Usd,UsdGeom,Vt
st=Usd.Stage.CreateNew(out+"/object.usda"); UsdGeom.SetStageUpAxis(st,UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st,1.0)
root=UsdGeom.Xform.Define(st,"/World"); st.SetDefaultPrim(root.GetPrim())
mesh=UsdGeom.Mesh.Define(st,"/World/mesh")
mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32))); mesh.CreateFaceVertexCountsAttr([3]*len(T)); mesh.CreateFaceVertexIndicesAttr(T.reshape(-1).tolist()); mesh.CreateSubdivisionSchemeAttr("none")
st.GetRootLayer().Save()
json.dump(named,open(out+"/named.json","w"),indent=1)
json.dump({"placket_L":[int(i) for i in pL],"placket_R":[int(i) for i in pR],"layer_front":[int(i) for i in np.where(front)[0]]},open(out+"/vertex_groups.json","w"))
json.dump({"frame_points":frame_points,"moved_m":moved,"slit_edge_L":[int(i) for i in slL],"slit_edge_R":[int(i) for i in slR]},open(out+"/aux.json","w"))
# plot
fig,ax=plt.subplots(1,1,figsize=(9,9))
ax.scatter(Y,X,s=3,c=front,cmap="coolwarm"); ax.scatter(Y[pL],X[pL],s=14,c="g"); ax.scatter(Y[pR],X[pR],s=14,c="m")
for k,i in named.items(): ax.annotate(k,(Y[i],X[i]),fontsize=8)
ax.set_aspect("equal"); ax.invert_yaxis(); plt.savefig("named.png",dpi=60)
