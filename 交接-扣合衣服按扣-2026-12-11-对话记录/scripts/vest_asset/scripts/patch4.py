t=open("scripts/a3b_flatten_geo.py").read()
t=t.replace("np.savez(\"flat_init.npz\",P=P.copy())","P[:,1]+=np.where(front,sg*0.0125*np.clip(1-np.abs(P[:,1])/0.15,0,1),0.0)\nnp.savez(\"flat_init.npz\",P=P.copy())")
open("scripts/a3b_flatten_geo.py","w").write(t)
