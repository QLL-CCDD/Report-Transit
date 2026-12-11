import io, os, sys, json, zipfile, urllib.request
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src=open("/root/autodl-tmp/qll/issue645_garment_snap/peek.py").read()
exec(src[src.index("class HttpFile"):src.index("zf = zipfile")])
URL="https://hf-mirror.com/datasets/wayrise/DexGarmentLab/resolve/main/Garment.zip"
zf=zipfile.ZipFile(io.BufferedReader(HttpFile(URL),buffer_size=1<<20))
names=[n for n in zf.namelist() if n.endswith("_obj.usd") and ("Collar_noSleeve_FrontOpen/" in n or "NoCollar_noSleeve_FrontOpen/" in n or "Hooded_noSleeve_FrontOpen/" in n) and "border" not in n]
print(len(names),flush=True)
from pxr import Usd,UsdGeom
os.makedirs("scan2",exist_ok=True)
sel=names
fig,axs=plt.subplots(4,6,figsize=(30,20)); axs=axs.ravel(); k=0
for n in sel:
    if k>=24: break
    pth="scan2/"+n.replace("/","_"); open(pth,"wb").write(zf.read(n))
    st=Usd.Stage.Open(pth); mpu=UsdGeom.GetStageMetersPerUnit(st)
    P=[];F=[];off=0
    for pr in st.Traverse():
        if pr.IsA(UsdGeom.Mesh):
            m=UsdGeom.Mesh(pr); pts=np.array(m.GetPointsAttr().Get(),float); idx=np.array(m.GetFaceVertexIndicesAttr().Get()); cnt=np.array(m.GetFaceVertexCountsAttr().Get())
            if set(cnt)!={3}: continue
            P.append(pts);F.append(idx.reshape(-1,3)+off);off+=len(pts)
    V=np.concatenate(P)*mpu;T=np.concatenate(F)
    e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1)
    u,c=np.unique(e,axis=0,return_counts=True); b=u[c==1]
    bb=V.max(0)-V.min(0); th=int(np.argmin(bb)); i,j=[a for a in range(3) if a!=th]
    a=axs[k]; a.scatter(V[:,i],V[:,j],s=0.3,c="0.8")
    mid=V[b].mean(1); a.scatter(mid[:,i],mid[:,j],s=1.5,c="r"); a.set_aspect("equal"); a.set_title("%s v%d b%d %s"%(n.split("/")[-2],len(V),len(b),bb.round(2)),fontsize=9); k+=1
    print(n,len(V),len(b),bb.round(3),flush=True)
plt.tight_layout(); plt.savefig("scan2.png",dpi=45)
