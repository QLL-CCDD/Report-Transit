t=open("scripts/a4_asset.py").read()
t=t.replace('sl=np.array([v for v in loop0 if front[v] and abs(Y[v])<0.04])\nslL=sl[Y[sl]>0]; slR=sl[Y[sl]<=0]','slL=d["sL"]; slR=d["sR"]; sl=np.concatenate([slL,slR])')
t=t.replace("Y[slL].min()","Y[slL].min()")
open("scripts/a4_asset.py","w").write(t)
