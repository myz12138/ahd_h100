from pathlib import Path
import hashlib,json,re,csv,random
BASE=Path(__file__).resolve().parent/'data'
def read_cases():
    refs={}
    for key,val in re.findall(r'^(\d+\.\d+-\d+)\s+(\S+)',(BASE/'mkcbres.txt').read_text(),re.M):
        refs.setdefault(key,[]).append(float(val))
    records={}
    for i in range(1,10):
        path=BASE/f'mknapcb{i}.txt'
        seq=iter(map(int,path.read_text().split()))
        assert next(seq)==30
        for j in range(30):
            n,m,_=next(seq),next(seq),next(seq)
            assert (n,m)==((100,250,500)[(i-1)%3],(5,10,30)[(i-1)//3])
            key=f'{m}.{n}-{j:02}'
            p=[next(seq) for _ in range(n)]
            w=[[next(seq) for _ in range(n)] for _ in range(m)]
            cap=[next(seq) for _ in range(m)]
            alpha=(j//10+1)/4
            assert all(abs(sum(v)*alpha-b)<=1.001 and max(v)<=b for v,b in zip(w,cap))
            cb,lp=refs[key]
            assert 0<cb<=lp and int(cb)==cb
            records[key]=dict(instance=key,n=n,m=m,alpha=alpha,prize=p,weights=w,capacity=cap,cb=int(cb),lp=lp,source=path.name,index=j)
        assert next(seq,None) is None
    assert set(records)==set(refs) and len(records)==270
    return records

def split():
    records=read_cases()
    selected={}
    rng=random.Random(2024)
    keys=list(records)
    for i in range(0,len(keys),10):
        for k,part in zip(rng.sample(keys[i:i+10],6),['train']*4+['validation','test']):
            selected[k]=dict(records[k],split=part)
    assert len(selected)==162
    return selected

def manifest():
    for k,r in split().items():
        yield dict(**{x:r[x] for x in ('instance','source','index','split','n','m','alpha','cb','lp')},
                   sha256=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest())
if __name__=='__main__':
    items=list(manifest())
    with (BASE/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
