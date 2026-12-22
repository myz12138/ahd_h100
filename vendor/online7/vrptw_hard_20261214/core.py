import ast,os,json,hashlib,math,random,statistics,sys,time,signal,resource
from pathlib import Path
from types import SimpleNamespace
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(p,v):
 p.parent.mkdir(exist_ok=True,parents=True)
 q=p.with_suffix('.tmp');q.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False));q.replace(p)
def sha(b):return hashlib.sha256(b).hexdigest()
def quiet_transfer_pair(cpus, preferred):
 # Check both threads of each physical core before admitting work.
 def ticks():
  usage={}
  for line in Path('/proc/stat').read_text().splitlines():
   name,*fields=line.split()
   if name.startswith('cpu') and name[3:].isdigit():
    times=list(map(int,fields[:8]))
    usage[int(name[3:])]=sum(times[:3])+sum(times[5:])
  return usage
 while True:
  before=ticks()
  time.sleep(.12)
  after=ticks()
  quiet=[(cpu,sibling) for cpu,sibling in cpus
         if after[cpu]-before[cpu]<=1 and after[sibling]-before[sibling]<=1]
  if quiet:
   return preferred if preferred in quiet else quiet[0]

def instance(r):
 a=r['nodes']
 d=tuple(tuple(math.isqrt(100*((u[1]-v[1])**2+(u[2]-v[2])**2)) for v in a) for u in a)
 f=tuple(tuple(x/10 for x in row) for row in d)
 x,y,q,l,h,s=map(tuple,list(zip(*a))[1:])
 return SimpleNamespace(distance=f,travel_time=f,depot_id=0,customer_ids=tuple(range(1,len(a))),vehicle_capacity=r['capacity'],max_vehicle_count=r['fleet'],x=x,y=y,demand=q,ready_time=l,due_time=h,service_time=s),d
def cost(route,i,d):
 t=dist=q=0
 for u,v in zip(route,route[1:]):
  q+=i.demand[v];dist+=d[u][v]
  t=max(t+d[u][v],10*i.ready_time[v])
  if q>i.vehicle_capacity or t>10*i.due_time[v]:return None
  t+=10*i.service_time[v]
 return dist
def check(routes,i,d):
 if any(len(r)<3 or r[0]!=0 or r[-1]!=0 or 0 in r[1:-1] for r in routes):raise ValueError('route structure')
 if sorted(v for r in routes for v in r[1:-1])!=list(i.customer_ids):raise ValueError('coverage')
 vals=[cost(r,i,d) for r in routes]
 if None in vals or len(routes)>i.max_vehicle_count:return None
 return sum(vals)
def initial(i,d):
 # Sequential insertion. Try alternate seed orders only if needed.
 for rule in (lambda x:(i.due_time[x],x),lambda x:(-d[0][x],x),lambda x:(i.ready_time[x],x)):
  left=set(i.customer_ids);routes=[]
  while left:
   x=min(left,key=rule);left.remove(x);r=[0,x,0]
   while left:
    best=None
    for v in sorted(left):
     for j in range(1,len(r)):
      u,w=r[j-1:j+1]
      key=(d[u][v]+d[v][w]-d[u][w]-d[0][v],v,j)
      if best is not None and key>=best:continue
      if cost(r[:j]+[v]+r[j:],i,d)!=None:best=key
    if best is None:break
    _,v,j=best;left.remove(v);r.insert(j,v)
   routes.append(r)
  if check(routes,i,d)!=None:return routes
 raise ValueError('initialization failed')
def prepare():
 rows=[]
 for r in read(D.parent/'vrptw_mechanism_v2/grid12/instances.json'):
  if r['split']!='test':continue
  p=Path(r['path']);assert sha(p.read_bytes())==r['hash']
  data=[list(map(int,l.split())) for l in p.read_text().splitlines() if l.split() and l.split()[0].isdigit()]
  fleet,cap=data[0];nodes=data[1:]
  assert [v[0] for v in nodes]==list(range(1+r['n']))
  item=dict(key=r['key'],fleet=fleet,capacity=cap,nodes=nodes,sha256=r['hash'])
  i,d=instance(item);rs=initial(i,d)
  item.update(initial=rs,initial_distance=check(rs,i,d)/10)
  path=D/'inputs'/(r['key']+'.json')
  if path.exists():assert read(path)==item
  else:save(path,item)
  rows.append(r['key'])
 assert len(set(rows))==36
 save(D/'cases.json',rows)
def compile_pair(src):
 tree=ast.parse(src)
 sig={'_destroy':['routes','inst','destroy_num'],'_repair':['routes','removed','inst']}
 if len(tree.body)!=2 or not all(isinstance(n,ast.FunctionDef) for n in tree.body) or {n.name:[a.arg for a in n.args.args] for n in tree.body}!=sig:raise ValueError('operator signatures')
 for n in ast.walk(tree):
  if isinstance(n,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.ClassDef)) or isinstance(n,ast.Attribute) and n.attr.startswith('_') or isinstance(n,ast.Name) and n.id.startswith('__'):raise ValueError('restricted construct')
 import builtins
 names='abs all any bin bool bytes chr dict divmod enumerate filter float format frozenset hash hex int isinstance issubclass iter len list map max min next oct ord pow range repr reversed round set slice sorted str sum tuple type zip Exception KeyError TypeError IndexError ValueError ArithmeticError RuntimeError StopIteration OverflowError ZeroDivisionError'.split()
 env={'__builtins__':{k:getattr(builtins,k) for k in names},'math':math,'random':random,'statistics':statistics}
 exec(compile(tree,'candidate','exec'),env)
 return env['_destroy'],env['_repair']
def clean(rs):
 if not isinstance(rs,(list,tuple)) or any(not isinstance(r,(list,tuple)) or any(type(x)!=int for x in r) for r in rs):raise ValueError('expected lists of IDs')
 return [list(r) for r in rs]
def project(rs,gone):
 return [q for r in rs if len(q:=[x for x in r if x not in gone])>2]
def solve(r,src,*,round_limit=100,seconds=20.0):
 if round_limit<2 or seconds<=0:raise ValueError("invalid LNS budget")
 i,d=instance(r);provided,_=instance(r)
 random.seed(17);destroy,repair=compile_pair(src)
 cur=best=r['initial'];v=b=check(cur,i,d)
 assert b is not None and b/10==r['initial_distance']
 lim=min(len(i.customer_ids),40,max(8,round(len(i.customer_ids)*.2)))
 history=[];valid=0
 start=time.time_ns();wall=time.perf_counter();cpu=time.process_time()
 for step in range(round_limit):
  if time.perf_counter()-wall>=seconds:break
  partial,removed=destroy([q[:] for q in cur],provided,lim)
  removed=list(removed);gone=set(removed);part=clean(partial)
  if not 1<=len(removed)<=lim or len(gone)!=len(removed) or not gone.issubset(i.customer_ids) or not all(type(z)==int for z in removed) or part!=project(cur,gone):raise ValueError('destroy contract')
  if time.perf_counter()-wall>=seconds:break
  out=repair([q[:] for q in part],removed[:],provided)
  status='failed';score=None
  if out is not None:
   out=clean(out);score=check(out,i,d)
   if len(out)<len(part) or [ [x for x in q if x not in gone] for q in out[:len(part)]]!=part:raise ValueError('retained order')
   status='infeasible'
   if score!=None:
    valid+=1;status='rejected'
    if score<b:best,b=out,score
    if score<v or score<=(1.03-.024*step/(round_limit-1))*b:cur,v=out,score;status='accepted'
  history.append([status,None if score==None else score/10,b/10])
 elapsed=time.perf_counter()-wall;used=time.process_time()-cpu;end=time.time_ns()
 assert check(best,i,d)==b
 result=dict(start=start,end=end,wall=elapsed,cpu=used,ratio=used/elapsed,valid=valid,rounds=len(history),history=history)
 if not valid:return dict(result,status='ERROR',error='no feasible repair')
 return dict(result,status='OK',objective=b/10,routes=best)
if __name__=='__main__':
 os.sched_setaffinity(0,{int(os.environ.get('VRPTW_ISOLATED_EVAL_CPU','82'))})
 resource.setrlimit(resource.RLIMIT_AS,(768*1024**2,)*2)
 resource.setrlimit(resource.RLIMIT_CPU,(16,17))
 try:res=solve(*json.load(sys.stdin))
 except Exception as ex:res=dict(status='ERROR',error=type(ex).__name__+': '+str(ex)[:180])
 print(json.dumps(res))
