"""Versioned topology plans, bounded expression cache and explicit executor adapters."""
from contextlib import closing
from dataclasses import dataclass,asdict
from collections import defaultdict,OrderedDict
from hashlib import sha256
import heapq,json,sqlite3
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from .tensor_a8 import _network,ContractionResult
from .matrix_engine import DEFAULT_MATRIX_ENGINE
from .quantum.circuit_ir import CircuitIR

def topology(c):
    return (c.n_qubits,tuple(tuple(i.qubits) for i in c.instructions if i.name!='barrier'))

def _digest(x):
    return sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class TensorPlan:
    signature:str
    steps:tuple
    peak:int
    work:int
    input_count:int
    peak_live_elements:int
    version:int=1

def _schedule(labels,max_elements,max_live_elements):
    nodes=dict(enumerate(labels));edges=defaultdict(set);heap=[];steps=[];work=0
    peak=max(2**len(x) for x in labels);live=sum(2**len(x) for x in labels);peak_live=live
    if peak>max_elements or live>max_live_elements:raise ResourceLimitExceeded("tensor plan inputs exceed limits")
    def enqueue(a,b):
        a,b=sorted((a,b));la,lb=nodes[a],nodes[b];s=set(la)&set(lb)
        if s:heapq.heappush(heap,(len(la)+len(lb)-2*len(s),len(la)+len(lb)-len(s),a,b))
    for a,ls in nodes.items():
        for l in ls:edges[l].add(a)
    for e in edges.values():
        if len(e)!=2:raise ValidationError("invalid topology")
        enqueue(*e)
    nxt=len(nodes)
    while heap:
        rank,flops,a,b=heapq.heappop(heap)
        if a not in nodes or b not in nodes:continue
        if rank>30 or 2**rank>max_elements or live+2**rank>max_live_elements:raise ResourceLimitExceeded("tensor plan intermediate exceeds limits")
        la,lb=nodes.pop(a),nodes.pop(b);s=sorted(set(la)&set(lb))
        out=tuple(l for l in la+lb if l not in s)
        peak=max(peak,2**rank);peak_live=max(peak_live,live+2**rank)
        live-=2**len(la)+2**len(lb);work+=2**flops
        steps.append((a,b,nxt if out else -1))
        for l in la:edges[l].discard(a)
        for l in lb:edges[l].discard(b)
        if not out:continue
        live+=2**rank;nodes[nxt]=out;neighbors=set()
        for l in out:neighbors.update(edges[l]);edges[l].add(nxt)
        for other in neighbors:enqueue(nxt,other)
        nxt+=1
    if nodes:raise ValidationError("incomplete tensor plan")
    return tuple(steps),peak,work,peak_live

def _labels(c):
    n,ops=topology(c);w=list(range(n));nxt=n;ls=[(q,) for q in w]
    for qs in ops:
        inputs=tuple(w[q] for q in qs);outputs=tuple(range(nxt,nxt+len(qs)));nxt+=len(qs)
        for q,v in zip(qs,outputs):w[q]=v
        ls.append(outputs+inputs)
    ls.extend((q,) for q in w);return ls

def plan(c,max_elements=1<<20,max_live_elements=1<<24):
    if 2*c.n_qubits+len(c.instructions)>20000:raise ResourceLimitExceeded("tensor count")
    ls=_labels(c);steps,peak,work,live=_schedule(ls,max_elements,max_live_elements)
    return TensorPlan(_digest(topology(c)),steps,peak,work,len(ls),live)

class PlanStore:
    """SQLite plan persistence by structural topology (never parameter values)."""
    def __init__(self,path,max_entries=128):
        if not 1<=max_entries<=10000:raise ValidationError("invalid cache limit")
        self.path=str(path);self.max_entries=max_entries;self.hits=self.misses=0
        with closing(sqlite3.connect(self.path)) as conn, conn:conn.execute('CREATE TABLE IF NOT EXISTS plans (key TEXT PRIMARY KEY, body TEXT NOT NULL, touched INTEGER NOT NULL)')
    def get(self,c,*,max_elements=1<<20,max_live_elements=1<<24):
        key=_digest(topology(c))
        with closing(sqlite3.connect(self.path)) as conn, conn:
            row=conn.execute('SELECT body FROM plans WHERE key=?',(key,)).fetchone()
            if row:
                try:
                    d=json.loads(row[0]);d['steps']=tuple(tuple(x) for x in d['steps']);p=TensorPlan(**d)
                    if p.version==1 and p.signature==key and p.peak<=max_elements and p.peak_live_elements<=max_live_elements:
                        self.hits+=1;conn.execute('UPDATE plans SET touched=(SELECT COALESCE(MAX(touched),0)+1 FROM plans) WHERE key=?',(key,));return p
                except (ValueError,TypeError,KeyError):pass
            self.misses+=1;p=plan(c,max_elements,max_live_elements)
            conn.execute('INSERT OR REPLACE INTO plans VALUES(?,?,(SELECT COALESCE(MAX(touched),0)+1 FROM plans))',(key,json.dumps(asdict(p))))
            conn.execute('DELETE FROM plans WHERE key IN (SELECT key FROM plans ORDER BY touched DESC LIMIT -1 OFFSET ?)',(self.max_entries,))
            return p

class ExpressionCache:
    """Bounded exact operand-byte and contraction-axis memoization."""
    def __init__(self,max_bytes=4<<20):
        if max_bytes<0:raise ValidationError("invalid cache budget")
        self.max_bytes=max_bytes;self.data=OrderedDict();self.bytes=self.hits=self.misses=0
    def contract(self,a,b,axes):
        a=np.ascontiguousarray(a);b=np.ascontiguousarray(b)
        key=(a.shape,b.shape,a.dtype.str,b.dtype.str,a.tobytes(),b.tobytes(),tuple(map(tuple,axes)))
        if key in self.data:
            self.hits+=1;self.data.move_to_end(key);return self.data[key][0]
        self.misses+=1;v=np.tensordot(a,b,axes);cost=a.nbytes+b.nbytes+v.nbytes+256
        if cost<=self.max_bytes:
            while self.bytes+cost>self.max_bytes:
                _,(_,n)=self.data.popitem(last=False);self.bytes-=n
            v=np.frombuffer(v.tobytes(),dtype=v.dtype).reshape(v.shape);self.data[key]=(v,cost);self.bytes+=cost
        return v

def execute(c,basis=0,*,contraction_plan=None,store=None,backend='cpu',max_elements=1<<20,max_live_elements=1<<24,cache=None):
    p=contraction_plan or (store.get(c,max_elements=max_elements,max_live_elements=max_live_elements) if store else plan(c,max_elements,max_live_elements))
    if p.signature!=_digest(topology(c)) or p.version!=1:raise ValidationError("plan topology mismatch")
    if p.peak>max_elements or p.peak_live_elements>max_live_elements:raise ResourceLimitExceeded("plan exceeds current bounds")
    if backend=='gpu':
        try:import cupy as xp
        except ImportError as e:raise FeatureNotAvailableError("CuPy/CUDA required") from e
        if cache:raise ValidationError("CPU expression cache unavailable on GPU")
    elif backend=='cpu':xp=np
    else:raise ValidationError("unknown tensor backend")
    from .planner_a31 import enter
    enter("tensors",c.n_qubits)
    net=_network(c,basis,max_elements,DEFAULT_MATRIX_ENGINE)
    nodes={i:(ls,xp.asarray(v)) for i,(ls,v) in enumerate(net)}
    if len(nodes)!=p.input_count:raise ValidationError("plan input count mismatch")
    scalar=1+0j;peak=max(v.size for _,v in nodes.values());work=0;live=sum(v.size for _,v in nodes.values())
    if live>max_live_elements:raise ResourceLimitExceeded("input live budget")
    for a,b,k in p.steps:
        if a==b or a not in nodes or b not in nodes or k in nodes:raise ValidationError("invalid plan step")
        la,va=nodes.pop(a);lb,vb=nodes.pop(b);s=sorted(set(la)&set(lb))
        ls=tuple(l for l in la+lb if l not in s);size=2**len(ls)
        if not s or (k==-1)!= (not ls) or k < -1:raise ValidationError("invalid plan edge")
        if size>max_elements or live+size>max_live_elements or len(ls)>30:raise ResourceLimitExceeded("step exceeds budget")
        axes=([la.index(l) for l in s],[lb.index(l) for l in s])
        v=cache.contract(va,vb,axes) if cache else xp.tensordot(va,vb,axes)
        work+=2**(len(ls)+len(s));peak=max(peak,v.size);live-=va.size+vb.size
        if ls:nodes[k]=(ls,v);live+=v.size
        else:scalar*=complex(v.item())
    if nodes:raise ValidationError("incomplete plan")
    return ContractionResult(scalar*np.exp(1j*c.global_phase),len(p.steps),peak,work)

def _worker(task):
    source,basis,p,limit=task
    return execute(CircuitIR.from_json(source),basis,contraction_plan=p,max_elements=limit).amplitude

def batch_amplitudes(c,bases,*,workers=2,executor=None,max_elements=1<<20):
    """Independent amplitude jobs through ProcessPoolExecutor or caller executor; not distributed single contraction."""
    bases=list(bases)
    if not 1<=workers<=32 or len(bases)>1024:raise ResourceLimitExceeded("batch budget")
    p=plan(c,max_elements);tasks=[(c.to_json(),b,p,max_elements) for b in bases]
    if executor is not None:return list(executor.map(_worker,tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:return list(pool.map(_worker,tasks))

def _slice_worker(task):
    source,basis,labels,assignment,limit,live_limit=task
    c=CircuitIR.from_json(source);net=_network(c,basis,limit,DEFAULT_MATRIX_ENGINE);fixed=dict(zip(labels,assignment));scalar=1+0j;nodes={}
    for ls,v in net:
        index=tuple(fixed[l] if l in fixed else slice(None) for l in ls)
        v=v[index];ls=tuple(l for l in ls if l not in fixed)
        if not ls:scalar*=complex(v)
        else:nodes[len(nodes)]=(ls,v)
    if not nodes:return scalar
    steps,_,_,_=_schedule([ls for ls,v in nodes.values()],limit,live_limit)
    for a,b,k in steps:
        la,va=nodes.pop(a);lb,vb=nodes.pop(b);s=sorted(set(la)&set(lb))
        ls=tuple(l for l in la+lb if l not in s)
        v=np.tensordot(va,vb,axes=([la.index(l) for l in s],[lb.index(l) for l in s]))
        if ls:nodes[k]=(ls,v)
        else:scalar*=complex(v)
    return scalar

def sliced_amplitude(c,basis=0,*,slice_labels=None,workers=2,executor=None,max_elements=1<<20,max_live_elements=1<<24):
    """Exact contraction by summing independent fixed-index slices, process or caller executor."""
    from itertools import product
    if 2*c.n_qubits+len(c.instructions)>20000:raise ResourceLimitExceeded("tensor count")
    ls=_labels(c)
    labels=tuple(slice_labels) if slice_labels is not None else tuple(sorted(set(l for x in ls for l in x))[:2])
    if len(labels)>12 or len(set(labels))!=len(labels) or any(not any(l in x for x in ls) for l in labels) or not 1<=workers<=32:raise ValidationError("invalid slice/workers limits")
    tasks=[(c.to_json(),basis,labels,a,max_elements,max_live_elements) for a in product((0,1),repeat=len(labels))]
    if executor is not None:values=list(executor.map(_slice_worker,tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:values=list(pool.map(_slice_worker,tasks))
    return {'amplitude':complex(sum(values)*np.exp(1j*c.global_phase)),'slices':len(tasks),'slice_labels':labels,'serialized_task_bytes':sum(len(x[0].encode()) for x in tasks),'workers':workers}
