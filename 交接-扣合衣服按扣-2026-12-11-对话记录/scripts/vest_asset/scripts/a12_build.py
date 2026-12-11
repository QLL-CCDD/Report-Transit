import numpy as np, json, hashlib, sys, os
from pxr import Usd, UsdGeom, Vt, Sdf
from scipy.spatial import cKDTree
IN="/root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/a100_pull"; OUT=sys.argv[1]; VI=int(sys.argv[2])
D=np.load(IN+"/stage_s7a/settled.npz"); P0=D["P0"].astype(np.float64); T=D["T"].astype(np.int64)
X=np.load(IN+"/stage_s7a/aligned_%d.npy"%VI).astype(np.float64)
F=np.load(IN+"/flat0.npz"); sL=F["sL"]; sR=F["sR"]
front=np.zeros(len(P0),bool); bins=np.floor((P0[:,0]-P0[:,0].min())/0.012).astype(int)
for b in np.unique(bins):
    k=bins==b; z=P0[k,2]; front[k]=z>0.5*(z.max()+z.min())
print("front mean z - back mean z (settled):",X[front,2].mean()-X[~front,2].mean())
sideL=P0[:,1]>0   # rest side: +Y = left arm side
Xf=X.copy()
def nearest(pt,cand):
    d=np.linalg.norm(X[cand,:2]-np.array(pt),axis=1); i=cand[d.argmin()]; return int(i),float(d.min())
cL=np.where(front&sideL)[0]; cR=np.where(front&~sideL)[0]; cF=np.where(front)[0]
named={}; moved={}
def add(n,pt,c): i,d=nearest(pt,c); named[n]=i; moved[n]=round(d,4)
add("snap_L",(0.0,0.02),cL); add("snap_R",(0.0,-0.02),cR)
add("grip_L",(0.03,0.05),cL); add("grip_R",(0.03,-0.05),cR)
xmin,xmax=X[:,0].min(),X[:,0].max(); ymin,ymax=X[:,1].min(),X[:,1].max()
add("collar_L",(xmin+0.02,0.6*ymax),cL); add("collar_R",(xmin+0.02,0.6*ymin),cR)
add("hem_L",(xmax-0.02,0.8*ymax),cL); add("hem_R",(xmax-0.02,0.8*ymin),cR)
sl=np.concatenate([sL,sR])
add("slit_top",(X[sl,0].min(),0.0),cF); add("slit_bottom",(X[sl,0].max(),0.0),cF); add("center",(0.15,0.0),cF)
add("side_L",(0.0,0.9*ymax),cL); add("side_R",(0.0,0.9*ymin),cR)
frame=["collar_L","collar_R","hem_L","hem_R","slit_top","slit_bottom","center","side_L","side_R","snap_L","snap_R","grip_L","grip_R"]
# placket strips: front-layer verts within 4 cm (xy) of that side's slit-edge polyline, |X|<0.06
def strip(slE,cand):
    t=cKDTree(X[slE,:2]); d,_=t.query(X[cand,:2]); m=(d<0.04)&(np.abs(X[cand,0])<0.06); return [int(i) for i in cand[m]]
pL=strip(sl,cL); pR=strip(sl,cR)
print("placket sizes",len(pL),len(pR)); print(named,moved)
Xs=X.copy(); Xs[:,2]-=Xs[:,2].min()-0.0008
os.makedirs(OUT,exist_ok=False)
st=Usd.Stage.CreateNew(OUT+"/object.usda"); UsdGeom.SetStageUpAxis(st,UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st,1.0)
r=UsdGeom.Xform.Define(st,"/World"); st.SetDefaultPrim(r.GetPrim()); m=UsdGeom.Mesh.Define(st,"/World/mesh")
m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Xs.astype(np.float32))); m.CreateFaceVertexCountsAttr([3]*len(T)); m.CreateFaceVertexIndicesAttr(T.reshape(-1).tolist()); m.CreateSubdivisionSchemeAttr("none")
pa=UsdGeom.PrimvarsAPI(m.GetPrim())
for nm in ("a2r:rest_ref","a2r:pattern_rest"):
    pv=pa.CreatePrimvar(nm,Sdf.ValueTypeNames.Point3fArray,UsdGeom.Tokens.vertex); pv.Set(Vt.Vec3fArray.FromNumpy(P0.astype(np.float32)))
st.GetRootLayer().Save()
json.dump(named,open(OUT+"/named.json","w"),indent=1)
json.dump({"placket_L":pL,"placket_R":pR,"layer_front":[int(i) for i in np.where(front)[0]],"slit_edge_L":[int(i) for i in sL],"slit_edge_R":[int(i) for i in sR],
           "frame_points":frame,"note":"asset frame: slit along +X at Y~0, neck toward -X, snap row at X=0, +Y = left-arm side; front layer on top"},open(OUT+"/vertex_groups.json","w"))
SRC="/root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/scan2/Garment_Tops_NoCollar_noSleeve_FrontOpen_TNNO_052_TNNO_052_obj.usd"
prov={"source":"https://hf-mirror.com/datasets/wayrise/DexGarmentLab/resolve/main/Garment.zip","item":"Garment/Tops/NoCollar_noSleeve_FrontOpen/TNNO_052/TNNO_052_obj.usd",
 "source_sha256":hashlib.sha256(open(SRC,"rb").read()).hexdigest(),"license_tier":"C (non-commercial research; never publish to the public mirror Shiki42/a2r-e10-assets; local machine storage only)",
 "units":"source centimetres (metersPerUnit 0.01) -> metres; asset metersPerUnit 1, up Z",
 "steps":["slit-aware vertex clustering of the 3D vest (voxel 19.1 mm, side key |x-xc|<4 cm front so the slit cannot merge), small-hole fill, non-manifold removal: 3629 -> 1891 verts / 3583 tris, 3 boundary loops (outer 145 incl. both slit edges, 2 armholes)",
  "3D tube laid front-up (slit along +X, neck toward -X) as rest_ref and pattern_rest (primvars:a2r:rest_ref / a2r:pattern_rest, point3f[])",
  "offline staging with Warp XPBD (#1101 head fda9c6e91, sc_stack_stable, h_self 1 mm): random pose drop 10-20 cm (32 substeps), two probes spread hem then shoulder corners, 6 s production-numerics settle (8 substeps, 2 iters, hash 1); script cloth_v1/scripts/s7_vest_stage.py, variant v%d of 6"%VI,
  "rigid re-alignment of the settled state (yaw to put the slit on +X, translate slit midline to Y=0 and the snap row to X=0); points = settled flat state"],
 "counts":{"vertices":len(P0),"triangles":len(T)},"areal_density_kg_m2":0.18,"mass_kg":float(D["mass"]),"named_moved_m":moved,"object_usda_sha256":hashlib.sha256(open(OUT+"/object.usda","rb").read()).hexdigest()}
json.dump(prov,open(OUT+"/provenance.json","w"),indent=1)
