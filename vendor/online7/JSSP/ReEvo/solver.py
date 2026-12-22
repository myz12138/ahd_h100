"""Perturbation-guided JSSP search, job-major operation IDs."""
import time, random
import numpy as np

def initialize(p, machine):
    # Serial earliest insertion, most remaining work first.
    n,m=p.shape
    slots=[[] for _ in range(m)]
    ready=[0]*n
    work=p.sum(1).tolist()
    k=[0]*n
    for _ in range(n*m):
        j=max(range(n), key=work.__getitem__)
        h=k[j]; row=slots[machine[j,h]]; d=int(p[j,h]); start=ready[j]
        idx=0
        for a,b,_ in row:
            if start+d<=a: break
            start=max(start,b);idx+=1
        row.insert(idx,(start,start+d,j*m+h))
        ready[j]=start+d; work[j]-=d; k[j]+=1
    return [[x[2] for x in row] for row in slots]

def decode(rows,d,m):
    # Longest path in job and machine precedence DAG. None denotes a cycle.
    N=len(d)
    prev=[-1]*N; nxt=[-1]*N
    for row in rows:
        for a,b in zip(row,row[1:]): prev[b]=a;nxt[a]=b
    q=[u for u in range(0,N,m) if prev[u]<0]
    # A real operation may finish at time zero (OR-Library orb07).
    end=[None]*N; parent=[-1]*N
    for u in q:
        a=prev[u]; b=u-1 if u%m else -1
        if b>=0 and (a<0 or end[b]>end[a]): a=b
        parent[u]=a;end[u]=d[u]+(end[a] if a>=0 else 0)
        v=nxt[u]
        if v>=0 and (v%m==0 or end[v-1] is not None): q.append(v)
        v=u+1
        if v%m and (prev[v]<0 or end[prev[v]] is not None): q.append(v)
    if len(q)!=N: return None
    t=max(range(N),key=end.__getitem__)
    path=[];c=end[t]
    while t>=0: path.append(t);t=parent[t]
    return c,path[::-1],end

def edges(path,mac):
    # N5 boundary exchanges. Retain both sides for perturbation if needed elsewhere.
    i=0
    while i<len(path):
        j=i+1
        while j<len(path) and mac[path[j]]==mac[path[i]]: j+=1
        if j-i>=2:
            if i>0: yield path[i],path[i+1]
            if j<len(path) and (j-i>2 or i==0): yield path[j-2],path[j-1]
        i=j

def move(rows,d,m,mac,focus=None,used=()):
    c,path,_=decode(rows,d,m)
    choices=[]
    for a,b in edges(path,mac):
        if (b,a) in used: continue
        row=rows[mac[a]]; i=row.index(a)
        row[i],row[i+1]=b,a
        val=decode(rows,d,m)
        row[i],row[i+1]=a,b
        if val is None: continue
        if focus is None and val[0]>=c: continue
        priority=0 if focus is None else -int(a in focus)-int(b in focus)
        choices.append((priority,val[0],a,b,i))
    if not choices:return None
    _,_,a,b,i=min(choices)
    rows[mac[a]][i:i+2]=[b,a]
    return a,b

def solve(rec,fn,cfg):
    random.seed(cfg['seed']);np.random.seed(cfg['seed'])
    p=np.array(rec['p'],float); machine=np.array(rec['machine'],int)
    n,m=p.shape;mac=machine.flatten().tolist();d=p.astype(int).flatten().tolist()
    rows=[r[:] for r in rec['rows']]
    best=decode(rows,d,m)[0]; original=best; sol=[r[:] for r in rows]
    history=[]; it=0;first=None;calls=0
    start=time.monotonic()
    def retain():
        nonlocal best,sol
        c=decode(rows,d,m)[0]
        if c<best:
            best=c;sol=[r[:] for r in rows];history.append((it,c))
    while it<cfg['iterations'] and time.monotonic()-start<cfg['seconds']:
        while move(rows,d,m,mac): pass
        retain()
        if first is None:first=best
        if time.monotonic()-start>=cfg['seconds']:break
        seq=[[divmod(u,m) for u in r] for r in rows]
        guide,ops=fn(seq,p.copy(),machine.copy());calls+=1
        guide=np.asarray(guide,dtype=float);ops=np.asarray(ops)
        if guide.shape != p.shape or not np.all(np.isfinite(guide)) or guide.max() > 1e100:
            raise ValueError('invalid guide')
        if not np.all((guide > 0) | ((p == 0) & (guide == 0))):
            raise ValueError('invalid guide')
        if ops.ndim!=2 or ops.shape[1]!=2 or not 2<=len(ops)<=5 or ops.dtype.kind not in 'iu' or np.any(ops<0) or np.any(ops>=[n,m]):raise ValueError('invalid operations')
        focus={int(j)*m+int(k) for j,k in ops}
        if len(focus)!=len(ops):raise ValueError('duplicates')
        it+=1
        guided=guide.flatten().tolist();used=set()
        for _ in range(3):
            step=move(rows,guided,m,mac,focus,used)
            if not step:break
            used.add(step);retain()
        if it%50==0:rows=[r[:] for r in sol]
    return dict(status='OK',makespan=best,initial=original,descent=first,rows=sol,history=history,iterations=it,calls=calls,seconds=time.monotonic()-start)
