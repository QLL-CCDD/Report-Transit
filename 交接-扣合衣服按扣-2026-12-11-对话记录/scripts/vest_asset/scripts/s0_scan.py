import io, os, sys, json, zipfile, urllib.request, re
import numpy as np
sys.path.insert(0,"/root/autodl-tmp/qll/issue645_garment_snap")
src=open("/root/autodl-tmp/qll/issue645_garment_snap/peek.py").read()
exec(src[src.index("class HttpFile"):src.index("zf = zipfile")])
URL="https://hf-mirror.com/datasets/wayrise/DexGarmentLab/resolve/main/Garment.zip"
zf=zipfile.ZipFile(io.BufferedReader(HttpFile(URL),buffer_size=1<<20))
names=[n for n in zf.namelist() if n.endswith("_obj.usd") and "Tops/" in n]
cats={}
for n in names: cats.setdefault(n.split("/")[2],[]).append(n)
print({k:len(v) for k,v in cats.items()},flush=True)
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from pxr import Usd,UsdGeom
os.makedirs("scan",exist_ok=True)
out=[]
for cat in ["Collar_noSleeve_FrontOpen","NoCollar_noSleeve_FrontOpen"]:
    for n in cats.get(cat,[]):
        pth="scan/"+os.path.basename(n); open(pth,"wb").write(zf.read(n))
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
        A=sp.coo_matrix((np.ones(len(b)),(b[:,0],b[:,1])),shape=(len(V),)*2)
        nc,lab=connected_components(A,directed=False)
        sizes=sorted([int((lab[b[:,0]]==k).sum()) for k in range(nc) if (lab[b[:,0]]==k).any()],reverse=True)
        bb=(V.max(0)-V.min(0)).round(3).tolist()
        r=dict(id=os.path.basename(n)[:-8],cat=cat,verts=len(V),bbox=bb,bnd=int((c==1).sum()),loops=sizes,nonman=int((c>2).sum()))
        print(json.dumps(r),flush=True); out.append(r)
json.dump(out,open("scan.json","w"))
