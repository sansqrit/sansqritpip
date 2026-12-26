"""Exact double-layer tensor expectations, marginal probabilities and sampling.

No dense statevector expansion. Binary edge dimension 2, exact contraction,
no bond truncation. Local CPU with explicit operation and workspace limits.
"""
from collections import OrderedDict
import math,time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .compiler import _copy_validated
from .tensor_a8 import _network
from .tensor_a9 import _schedule
from .tensor_a15 import _search
from .matrix_engine import DEFAULT_MATRIX_ENGINE
from .quantum.observables import PauliSum

_PAULI={"I":np.eye(2,dtype=complex),"X":np.array([[0,1],[1,0]],complex),"Y":np.array([[0,-1j],[1j,0]],complex),"Z":np.diag([1.,-1.]).astype(complex)}

class TensorSession:
    """Build ket/bra once, attach exact one-wire operators, reuse shape plan.
    Sampling uses exact prefix conditional marginals without expanded state.
    Payload/live element counts are tracked separately from actual process RSS.
    """
    def __init__(self,circuit,*,max_elements=1<<18,max_live_elements=1<<21,max_work=50_000_000,max_tensors=2048,max_prefixes=4096,optimize=True):
        c=_copy_validated(circuit)
        if any(not i.is_gate and i.name!="barrier" or i.condition for i in c) or not c.is_bound():raise ValidationError("bound static circuit required")
        if any(type(x)!=int or x<1 for x in (max_elements,max_live_elements,max_work,max_tensors,max_prefixes)):raise ValidationError("positive tensor budgets")
        if max_elements>1<<24 or max_live_elements>1<<26 or max_tensors>20000 or max_prefixes>100000:raise ResourceLimitExceeded("tensor budget upper bounds")
        n=c.n_qubits
        if 3*n+2*len(c)>max_tensors or n>500 or len(c)>5000:raise ResourceLimitExceeded("double network tensor cap")
        from .planner_a31 import enter
        enter("tensors",n)
        # Preflight local gate tensor storage before allocating gate matrices.
        input_live=8*n
        for i in c:
            if i.name=="barrier":continue
            k=len(i.qubits)
            if k>10 or 4**k>max_elements:raise ResourceLimitExceeded("local gate tensor cap")
            input_live+=2*(4**k)
        if input_live>max_live_elements:raise ResourceLimitExceeded("tensor initial payload cap")
        net=_network(c,0,max_elements,DEFAULT_MATRIX_ENGINE)
        end=[ls[0] for ls,_ in net[-n:]];ket=net[:-n]
        offset=1+max(q for ls,_ in net for q in ls)
        bra=[(tuple(q+offset for q in ls),v.conj()) for ls,v in ket]
        self.base=ket+bra;self.output_edges=[(q+offset,q) for q in end]
        self.n=n;self.max_elements=max_elements;self.max_live_elements=max_live_elements;self.max_work=max_work
        self.max_prefixes=max_prefixes;self._prefix=OrderedDict();self._plan_hits=0;self._calls=0;self._total_work=0
        labels=[ls for ls,_ in self.base]+self.output_edges
        start=time.perf_counter();self.candidates=[]
        opts=[]
        try:opts.append(("baseline",_schedule(labels,max_elements,max_live_elements)))
        except ResourceLimitExceeded:pass
        if optimize and len(labels)<=96:
            for i,name in enumerate(("rank","flops","memory")):
                try:
                    r=_search(labels,name,i,max_elements,max_live_elements,250000);opts.append((name,r[:4]))
                except ResourceLimitExceeded:pass
        if not opts:raise ResourceLimitExceeded("all tensor planners refused")
        self.candidates=[{"name":name,"estimated_work":x[2],"peak_elements":x[1],"peak_live_elements":x[3]} for name,x in opts]
        self.selected,self.plan=min(opts,key=lambda z:(z[1][2],z[1][3],z[1][1]))
        self.planner_seconds=time.perf_counter()-start
        if self.plan[2]>self.max_work:raise ResourceLimitExceeded("contraction plan work cap")
    def _eval(self,operators):
        if len(operators)!=self.n:raise ValidationError("output operator count")
        if self._total_work+self.plan[2]>self.max_work:raise ResourceLimitExceeded("tensor session cumulative work cap")
        nodes={i:(ls,v) for i,(ls,v) in enumerate(self.base+list(zip(self.output_edges,operators)))}
        live=sum(v.size for _,v in nodes.values());peak_live=live;peak=max(v.size for _,v in nodes.values());work=0;value=1+0j
        start=time.perf_counter()
        for a,b,k in self.plan[0]:
            la,x=nodes.pop(a);lb,y=nodes.pop(b);shared=sorted(set(la)&set(lb));ls=tuple(q for q in la+lb if q not in shared)
            size=1<<len(ls)
            if size>self.max_elements or live+size>self.max_live_elements:raise ResourceLimitExceeded("tensor runtime workspace")
            z=np.tensordot(x,y,axes=([la.index(q) for q in shared],[lb.index(q) for q in shared]))
            actual=z.size;work+=size*(1<<len(shared));peak=max(peak,actual);peak_live=max(peak_live,live+actual)
            live-=x.size+y.size
            if ls:nodes[k]=(ls,z);live+=actual
            else:value*=complex(z.item())
        if nodes or work!=self.plan[2] or peak!=self.plan[1] or peak_live!=self.plan[3]:raise ValidationError("tensor execution differs from plan")
        self._total_work+=work;self._calls+=1;self._plan_hits+=1
        if abs(value.imag)>1e-8 or not np.isfinite(value):raise ValidationError("invalid Hermitian contraction result")
        return {"value":float(value.real),"work":work,"peak_elements":peak,"peak_live_elements":peak_live,"peak_live_payload_bytes":16*peak_live,"seconds":time.perf_counter()-start}
    def expectation(self,observable):
        if not isinstance(observable,PauliSum) or observable.n_qubits!=self.n or len(observable.terms)>256:raise ValidationError("matching bounded PauliSum required")
        rows=[];total=0.
        for word,coeff in observable.terms.items():
            if not math.isfinite(coeff):raise ValidationError("nonfinite coefficient")
            r=self._eval([_PAULI[p] for p in word[::-1]])
            rows.append({"word":word,**r});total+=coeff*r["value"]
        return {"value":total,"terms":rows}
    def marginal(self,assignments):
        if not isinstance(assignments,dict) or any(type(q)!=int or not 0<=q<self.n or type(v)!=int or v not in (0,1) for q,v in assignments.items()):raise ValidationError("invalid marginal assignment")
        ops=[_PAULI["I"]]*self.n
        for q,v in assignments.items():ops[q]=np.diag([float(v==0),float(v==1)]).astype(complex)
        r=self._eval(ops)
        if not -1e-8<=r["value"]<=1+1e-8:raise ValidationError("invalid marginal probability")
        r["value"]=float(np.clip(r["value"],0,1));return r
    def _prob(self,prefix):
        if prefix in self._prefix:
            self._prefix.move_to_end(prefix);return self._prefix[prefix]
        v=self.marginal({self.n-1-j:int(x) for j,x in enumerate(prefix)})["value"]
        if len(self._prefix)>=self.max_prefixes:self._prefix.popitem(last=False)
        self._prefix[prefix]=v;return v
    def sample(self,shots=1024,*,seed=0):
        if type(shots)!=int or not 1<=shots<=100000 or type(seed)!=int or seed<0 or shots*self.n>2_000_000:raise ValidationError("tensor sampling budget")
        rng=np.random.default_rng(seed);counts={}
        for _ in range(shots):
            prefix="";p=1.
            for q in range(self.n):
                p0=self._prob(prefix+"0")
                if p<=0 or p0>p+1e-8:raise ValidationError("conditional marginal invalid")
                p0=min(p,max(0.,p0));zero=rng.random()<p0/p
                prefix+= "0" if zero else "1";p=p0 if zero else p-p0
            counts[prefix]=counts.get(prefix,0)+1
        return {"counts":counts,"shots":shots,"seed":seed,"exact_representation":True,"cached_prefixes":len(self._prefix),"total_work":self._total_work}
    def report(self):
        return {"qubits":self.n,"selected":self.selected,"candidates":self.candidates,"planner_seconds":self.planner_seconds,
                "tensor_count":len(self.base)+self.n,"bond_dimensions":[2],"truncation_error":0.,"approximation":False,
                "peak_intermediate_rank":self.plan[1].bit_length()-1,"peak_elements":self.plan[1],"peak_live_elements":self.plan[3],
                "peak_live_payload_bytes":16*self.plan[3],"estimated_work_per_query":self.plan[2],"actual_total_work":self._total_work,
                "contractions":self._calls,"plan_reuses":max(0,self._plan_hits-1),"scope":"exact CPU binary-edge network; payload bytes exclude Python/BLAS overhead"}
