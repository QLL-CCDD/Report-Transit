s=open("scripts/a2_reduce_flatten.py").read()
fill='''
def fill_small_holes(T,maxlen=12):
    from collections import defaultdict
    for _ in range(5):
        dirs=defaultdict(int)
        for a,b,c in T:
            dirs[(a,b)]+=1; dirs[(b,c)]+=1; dirs[(c,a)]+=1
        bd=[(a,b) for (a,b) in dirs if (b,a) not in dirs]
        ee=defaultdict(list)
        for a,b in bd: ee[a].append(b)
        used=set(); new=[]
        for a0,b0 in bd:
            if (a0,b0) in used: continue
            loop=[a0]; cur=(a0,b0); ok=True
            while True:
                used.add(cur); a,b=cur
                if b==loop[0]: break
                loop.append(b)
                cands=[x for x in ee[b] if (b,x) not in used]
                if len(loop)>maxlen+1 or not cands: ok=False; break
                cur=(b,cands[0])
            if ok and 3<=len(loop)<=maxlen:
                r=loop[::-1]
                for i in range(1,len(r)-1): new.append([r[0],r[i],r[i+1]])
        if not new: break
        T=np.vstack([T,np.array(new)])
    return T
'''
s=s.replace("def cluster(voxel):",fill+"def cluster(voxel):")
s=s.replace("    # keep largest component, compact","    T=fill_small_holes(T)\n    # keep largest component, compact")
open("scripts/a2_reduce_flatten.py","w").write(s)
t=open("scripts/a3_flatten.py").read().replace("loops[0]","max(loops,key=len)")
open("scripts/a3_flatten.py","w").write(t)
