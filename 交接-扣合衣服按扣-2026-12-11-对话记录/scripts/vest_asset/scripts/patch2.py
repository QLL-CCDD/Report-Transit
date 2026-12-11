t=open("scripts/a3_flatten.py").read()
t=t.replace("# init xy: plain projection, then PBD edge relax in xy with fixed z","""# init: per-slice ring perimeter based width scale
s_y=np.ones(n)
for bi in np.unique(bins):
    k=np.where(bins==bi)[0]
    if len(k)<12: continue
    pts=Q[k][:,[0,2]]; c0=pts.mean(0); ang=np.arctan2(pts[:,1]-c0[1],pts[:,0]-c0[0]); o=np.argsort(ang); r=pts[o]
    per=np.linalg.norm(np.diff(np.vstack([r,r[:1]]),axis=0),axis=1).sum()
    half=0.5*(pts[:,0].max()-pts[:,0].min())
    s_y[k]=np.clip(0.5*per/max(2*half,1e-3)*1.0,1.0,1.35)
print("scale range",s_y.min(),s_y.max())
pos[:,1]*=s_y
# init xy: plain projection, then PBD edge relax in xy with fixed z""")
open("scripts/a3_flatten.py","w").write(t)
