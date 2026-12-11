import numpy as np, json, shutil, os
IN="/root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/a100_pull"; FD="/root/contact_rl/factory/bimanual_645_vest_r1/train/vest_r1.flat_v5"
D=np.load(IN+"/stage_s7a/settled.npz"); P0=D["P0"]; X=np.load(IN+"/stage_s7a/aligned_5.npy")
for f in ("named.json","vertex_groups.json"):
    if not os.path.exists(f"{FD}/{f}.pre4snap"): shutil.copy(f"{FD}/{f}",f"{FD}/{f}.pre4snap")
named=json.load(open(FD+"/named.json.pre4snap")); vg=json.load(open(FD+"/vertex_groups.json.pre4snap"))
front=np.zeros(len(P0),bool); front[vg["layer_front"]]=True; sideL=P0[:,1]>0
cL=np.where(front&sideL)[0]; cR=np.where(front&~sideL)[0]
rows=[-0.07,0.0,0.07,0.14]; FUNC=1; groups={}; moved={}
def nearest(pt,c):
    d=np.linalg.norm(X[c,:2]-np.array(pt),axis=1); return int(c[d.argmin()]),float(d.min())
for i,x in enumerate(rows):
    for side,c,y in (("L",cL,0.02),("R",cR,-0.02)):
        v,d=nearest((x,y),c); named[f"snap_{side}{i}"]=v; moved[f"snap_{side}{i}"]=round(d,4)
        dd=np.linalg.norm(X[c,:2]-X[v,:2],axis=1); sel=c[np.argsort(dd)[:max(3,int((dd<0.0125).sum()))]]
        groups[f"placket_{side}{i}"]=[int(k) for k in sel]
# aliases: functional pair = 2nd from the top (index 1, X=0, mid-chest)
named["snap_L"]=named[f"snap_L{FUNC}"]; named["snap_R"]=named[f"snap_R{FUNC}"]
assert named["snap_L"]==json.load(open(FD+"/named.json.pre4snap"))["snap_L"] and named["snap_R"]==json.load(open(FD+"/named.json.pre4snap"))["snap_R"], "alias differs from old snap_L/R"
vg.update(groups); vg["snap_rows_x_m"]=rows; vg["functional_snap_index"]=FUNC
vg["note2"]="4 snap pairs along the slit (index 0 = neck side); only index 1 (snap_L/snap_R aliases) is the functional pair, 0/2/3 are decorative; patches ~2.5 cm"
json.dump(named,open(FD+"/named.json","w"),indent=1); json.dump(vg,open(FD+"/vertex_groups.json","w"))
print({k:v for k,v in named.items() if k.startswith("snap")}); print({k:len(v) for k,v in groups.items()}); print(moved)
print({k:np.round(X[named[k]],3).tolist() for k in named if k.startswith("snap_L") or k.startswith("snap_R")})
