import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=np.load("flat0.npz"); P=d["P"];T=d["T"];front=d["front"];Q=d["Q"]
a=P[T[:,0],:2];b=P[T[:,1],:2];c=P[T[:,2],:2]
sa=0.5*((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
fr=front[T].sum(1); expect=np.where(fr>=2,1,-1)
bad=(sa*expect<0)
cen=P[T].mean(1)
fig,ax=plt.subplots(1,2,figsize=(16,8))
ax[0].scatter(cen[:,1],cen[:,0],s=2,c="0.8"); ax[0].scatter(cen[bad,1],cen[bad,0],s=8,c="r"); ax[0].set_aspect("equal"); ax[0].invert_yaxis()
cq=Q[T].mean(1); ax[1].scatter(cq[:,0],cq[:,1],s=2,c="0.8"); ax[1].scatter(cq[bad,0],cq[bad,1],s=8,c="r"); ax[1].set_aspect("equal")
plt.savefig("flips.png",dpi=50); print(bad.sum())
