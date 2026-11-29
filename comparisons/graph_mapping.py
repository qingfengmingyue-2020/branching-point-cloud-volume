"""Original graph-to-point labeling helpers, extracted without algorithm changes."""
import numpy as np
from scipy.spatial import cKDTree

def branch_paths(G):
    terms=[n for n in G.nodes if G.degree(n)!=2]; used=set(); paths=[]
    for s in sorted(terms):
        for nb in G.neighbors(s):
            e=tuple(sorted((s,nb)))
            if e in used: continue
            p=[s,nb]; used.add(e); prev,cur=s,nb
            while cur not in terms:
                nxt=[x for x in G.neighbors(cur) if x!=prev]
                if not nxt: break
                nxt=nxt[0]; e2=tuple(sorted((cur,nxt)))
                if e2 in used: break
                used.add(e2); p.append(nxt); prev,cur=cur,nxt
            paths.append(p)
    for e in G.edges:
        if tuple(sorted(e)) not in used:
            paths.append([e[0],e[1]]); used.add(tuple(sorted(e)))
    return paths

def labels_from_graph(points, G, sample_step=0.01):
    pos={n:np.asarray(G.nodes[n]["pos"],dtype=float) for n in G.nodes}
    paths=branch_paths(G); samples=[]; sb=[]
    for bi,p in enumerate(paths):
        for a,b in zip(p[:-1],p[1:]):
            p0,p1=pos[a],pos[b]; L=np.linalg.norm(p1-p0); n=max(2,int(L/sample_step)+1)
            for t in np.linspace(0,1,n): samples.append(p0+(p1-p0)*t); sb.append(bi)
    if not samples: raise RuntimeError("empty graph")
    tree=cKDTree(np.asarray(samples)); _,idx=tree.query(points,k=1)
    labels=np.asarray(sb,dtype=np.int64)[idx]
    # merge <6 point branches into nearest other branch; deterministic
    changed=True
    while changed:
        changed=False; counts={int(l):int((labels==l).sum()) for l in np.unique(labels)}
        small=[l for l,c in counts.items() if c<6]
        if small and len(counts)>1:
            l=small[0]; mem=labels==l; others=[x for x in counts if x!=l]
            mask=np.isin(np.asarray(sb),others); sub=np.asarray(samples)[mask]; subb=np.asarray(sb)[mask]
            _,j=cKDTree(sub).query(points[mem]); labels[mem]=subb[j]; changed=True
    uniq=[int(x) for x in np.unique(labels)]; remap={o:i for i,o in enumerate(uniq)}
    labels=np.array([remap[int(x)] for x in labels],dtype=np.int64)
    return labels,paths,pos
