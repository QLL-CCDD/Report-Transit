import numpy as np
d=np.load("flat0.npz"); P=d["P"];T=d["T"];front=d["front"];Q=d["Q"]
a=P[T[:,0],:2];b=P[T[:,1],:2];c=P[T[:,2],:2]
sa=0.5*((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
fr=front[T].sum(1); expect=np.where(fr>=2,1,-1); bad=np.where((sa*expect<0)&(np.abs(Q[T].mean(1)[:,1]-1.15)<0.06)&(np.abs(Q[T].mean(1)[:,0]+0.0)<0.06))[0]
print(len(bad))
for f in bad[:4]:
    print("face",f,"sa",sa[f],"front",front[T[f]])
    print(" Q",np.round(Q[T[f]],3).tolist()); print(" P",np.round(P[T[f]],3).tolist())
