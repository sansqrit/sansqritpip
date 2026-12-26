"""Verified, bounded compiler candidates, visual input and structural proofs."""
from __future__ import annotations
from collections import Counter
import math,time,json
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from .compiler import _copy_validated,_blank,_append,compile_circuit,CompilerTarget
from .compiler_a10 import digest,semantic_check
from .compiler_a9 import zx_local,diagonal_fuse,block_resynthesis,permutation_circuit
from .compiler_a12 import optimize_linear
from .compiler_passes import validate_target
from .quantum.circuit_ir import CircuitIR,INSTRUCTION_SET
from .quantum.simulator import instruction_matrix

def metrics(c,*,durations=None,gate_errors=None):
    """Counts and explicit synthetic timing/success proxies, not measured fidelity."""
    c=_copy_validated(c);g=[i for i in c if i.is_gate]
    durations=dict(durations or {});gate_errors=dict(gate_errors or {})
    if any(not math.isfinite(v) or v<0 for v in durations.values()) or any(not math.isfinite(v) or not 0<=v<=1 for v in gate_errors.values()):raise ValidationError("bad cost model")
    return {"gates":len(g),"two_qubit":sum(len(i.qubits)==2 for i in g),"multi_qubit":sum(len(i.qubits)>=2 for i in g),"depth":c.depth(),"t_count":sum(i.name in ("T","Tdg") for i in g),"duration_sum":sum(durations.get(i.name,1.) for i in g),"independent_error_proxy":1-math.prod(1-gate_errors.get(i.name,0.) for i in g)}

def pareto(rows,objectives):
    if not rows or not objectives or len(set(objectives))!=len(objectives):raise ValidationError("nonempty objectives")
    for r in rows:
        if any(k not in r["metrics"] or not math.isfinite(r["metrics"][k]) for k in objectives):raise ValidationError("invalid metric")
    def dominates(a,b):
        return all(a["metrics"][k]<=b["metrics"][k] for k in objectives) and any(a["metrics"][k]<b["metrics"][k] for k in objectives)
    return [r for r in rows if not any(dominates(s,r) for s in rows)]

def ranked(rows,weights):
    if not weights or any(not math.isfinite(v) or v<0 for v in weights.values()) or not any(weights.values()):raise ValidationError("invalid cost weights")
    for r in rows:
        if any(k not in r["metrics"] for k in weights):raise ValidationError("unknown objective")
    return sorted(rows,key=lambda r:(sum(r["metrics"][k]*v for k,v in weights.items()),r["name"]))

def commuting_schedule(c,*,max_operations=256):
    """Conservative dependency DAG: disjoint gates or diagonal gates commute.
    Other shared-wire order preserved; no measurement or classical reordering.
    Greedy ready-gate list scheduling places longer critical paths first.
    """
    start=time.perf_counter();c=_copy_validated(c)
    if len(c)>max_operations or c.n_qubits>8:raise ResourceLimitExceeded("verified schedule bound")
    if not c.is_bound() or any(not i.is_gate or i.condition for i in c):raise FeatureNotAvailableError("bound gate-only circuit")
    ins=list(c);n=len(ins);w=[set(i.qubits) for i in ins]
    diagonal=[np.allclose(instruction_matrix(i),np.diag(np.diag(instruction_matrix(i))),atol=0,rtol=0) if len(i.qubits)<=4 else False for i in ins]
    parents=[set() for _ in ins];children=[set() for _ in ins]
    for j in range(n):
        for i in range(j):
            if w[i]&w[j] and not (diagonal[i] and diagonal[j]):
                parents[j].add(i);children[i].add(j)
    rank=[1]*n
    for i in reversed(range(n)):rank[i]=1+max((rank[j] for j in children[i]),default=0)
    ready={i for i in range(n) if not parents[i]};out=_blank(c);order=[];layers=[]
    while ready:
        claimed=set();current=[]
        for i in sorted(ready,key=lambda i:(-rank[i],i)):
            if not claimed&w[i]:current.append(i);claimed|=w[i]
        layers.append(current)
        for i in current:
            _append(out,ins[i]);order.append(i);ready.remove(i)
        for i in current:
            for j in children[i]:
                parents[j].remove(i)
                if not parents[j]:ready.add(j)
    if len(order)!=n or not semantic_check(c,out):raise ValidationError("schedule proof failed")
    return {"circuit":out,"order":order,"layers":layers,"before":metrics(c),"after":metrics(out),"verified":True,"seconds":time.perf_counter()-start}

def optimized_candidates(c,*,target=None,level=3,weights=None,durations=None,gate_errors=None):
    """Four levels with legal baseline always present. Accept only exact checked
    candidates and select by caller weighted cost; no unverified fidelity inference.
    """
    c=_copy_validated(c)
    if type(level)!=int or level not in range(4) or c.n_qubits>6 or len(c)>512:raise ResourceLimitExceeded("bounded optimizer level")
    if not c.is_bound():raise ValidationError("bind before verification")
    target=target or CompilerTarget()
    weights=weights or {"gates":1.,"depth":.1}
    start=time.perf_counter();base=compile_circuit(c,target=target,optimize=False,verify=True).circuit
    rows=[{"name":"legal-baseline","circuit":base,"metrics":metrics(base,durations=durations,gate_errors=gate_errors),"verified":True}]
    passes=[("adjacent",zx_local),("diagonal",diagonal_fuse),("linear",optimize_linear),("commuting",lambda x:commuting_schedule(x)["circuit"]),("block",block_resynthesis)]
    rejects=[]
    if any(not i.is_gate for i in c):passes=[]
    count=(0,1,3,5)[level]
    for name,f in passes[:count]:
        try:
            x=f(base.copy());x=compile_circuit(x,target=target,optimize=False,verify=True).circuit
            if not semantic_check(base,x):raise ValidationError("candidate differs")
            validate_target(x,target)
            rows.append({"name":name,"circuit":x,"metrics":metrics(x,durations=durations,gate_errors=gate_errors),"verified":True})
        except (ValidationError,ResourceLimitExceeded,FeatureNotAvailableError) as exc:rejects.append({"name":name,"reason":str(exc)})
    ordered=ranked(rows,weights)
    return {"selected":ordered[0],"candidates":rows,"frontier":pareto(rows,["gates","depth","multi_qubit"]),"rejections":rejects,"seconds":time.perf_counter()-start,"level":level,"weights":weights}

def permute_program(c,order):
    """Relabel all wires; return the forward permutation witness separately for
    input comparison. Classical indexes unchanged.
    """
    c=_copy_validated(c);order=tuple(order)
    if len(order)!=c.n_qubits or any(type(q)!=int for q in order) or set(order)!=set(range(c.n_qubits)):raise ValidationError("bad wire permutation")
    out=_blank(c)
    for i in c:out.append(i.name,[order[q] for q in i.qubits],i.params,clbits=i.clbits,condition=i.condition,matrix=i.matrix,label=i.label)
    return {"circuit":out,"input_permutation":permutation_circuit(order),"logical_to_physical":order,"classical_indexes_preserved":True}

def visual_program(doc,*,max_operations=2048):
    """Strict data-only circuit canvas schema; column order determines execution."""
    if not isinstance(doc,dict) or set(doc)!={"schema","qubits","clbits","operations"} or doc["schema"]!="sansqrit.canvas/1":raise ValidationError("canvas schema")
    n,m,ops=doc["qubits"],doc["clbits"],doc["operations"]
    if type(n)!=int or type(m)!=int or not 1<=n<=500 or not 0<=m<=500 or not isinstance(ops,list) or len(ops)>max_operations:raise ValidationError("canvas size")
    c=CircuitIR(n,m);seen=set();columns={}
    for row in ops:
        if not isinstance(row,dict) or not {"id","column","gate","wires"}<=set(row) or set(row)-{"id","column","gate","wires","params","clbits","condition"}:raise ValidationError("canvas operation")
        uid,col=row["id"],row["column"]
        if not isinstance(uid,str) or not uid or uid in seen or type(col)!=int or not 0<=col<max_operations:raise ValidationError("canvas identity/column")
        seen.add(uid)
        if not isinstance(row["wires"],list) or any(type(x)!=int or not 0<=x<n for x in row["wires"]):raise ValidationError("canvas wires")
        columns.setdefault(col,[]).append(row)
    for col in sorted(columns):
        wires=set();bits=set()
        for row in columns[col]:
            q=set(row["wires"]);b=set(row.get("clbits",[]));cond=row.get("condition");b|={cond[0]} if cond else set()
            if q&wires or b&bits:raise ValidationError("overlapping canvas operations")
            wires|=q;bits|=b
            c.append(row["gate"],row["wires"],row.get("params",[]),clbits=row.get("clbits",[]),condition=cond)
    return c

def proof_record(source,result,target=None):
    source=_copy_validated(source);result=_copy_validated(result)
    if source.n_qubits>6:raise ResourceLimitExceeded("bounded equality proof")
    if not semantic_check(source,result):raise ValidationError("not equivalent")
    if target is not None:validate_target(result,target)
    return {"schema":"sansqrit.exact-check/1","source":source.to_dict(),"result":result.to_dict(),"source_digest":digest(source),"result_digest":digest(result),"method":"bounded exact numerical unitary/instrument check"}

def verify_proof(record):
    if not isinstance(record,dict) or record.get("schema")!="sansqrit.exact-check/1":raise ValidationError("proof schema")
    a=CircuitIR.from_dict(record["source"]);b=CircuitIR.from_dict(record["result"])
    return digest(a)==record["source_digest"] and digest(b)==record["result_digest"] and a.n_qubits<=6 and semantic_check(a,b)

def givens_synthesis(unitary,*,max_qubits=3,max_operations=50000,tolerance=1e-9):
    """Numerical exact bounded QR two-level decomposition, Gray path basis swaps
    and projector expansions synthesized to CNOT, Rz, H/S rotations.
    Not Cartan/KAK and not minimal CNOT count.
    """
    from .compiler_passes import single_qubit_euler
    from itertools import combinations
    U=np.asarray(unitary,complex)
    if U.ndim!=2 or U.shape[0]!=U.shape[1] or len(U)<2 or len(U)&(len(U)-1) or len(U)>1<<min(max_qubits,3) or not np.isfinite(U).all():raise ValidationError("unitary shape/bound")
    d=len(U);n=d.bit_length()-1
    if not np.allclose(U.conj().T@U,np.eye(d),atol=tolerance,rtol=0):raise ValidationError("not unitary")
    A=U.copy();steps=[]
    for k in range(d-1):
        for j in reversed(range(k+1,d)):
            a,b=A[j-1,k],A[j,k];r=math.hypot(abs(a),abs(b))
            if abs(b)<1e-15:continue
            G=np.array([[a.conjugate(),b.conjugate()],[-b,a]],complex)/r
            A[[j-1,j],:]=G@A[[j-1,j],:];steps.append((j-1,j,G.conj().T))
    if np.max(abs(A-np.diag(np.diag(A))))>tolerance:raise ValidationError("QR residual")
    c=CircuitIR(n)
    def add_gate(name,w,params=()):
        if len(c)>=max_operations:raise ResourceLimitExceeded("synthesis gate cap")
        c.append(name,w,params)
    def parity_rotate(w,angle):
        if abs(angle)<1e-15:return
        if not w:c.global_phase-=angle/2;return
        t=w[-1]
        for q in w[:-1]:add_gate("CNOT",[q,t])
        add_gate("Rz",[t],[angle])
        for q in reversed(w[:-1]):add_gate("CNOT",[q,t])
    def expand_projector(mask_w,bit_pattern,angle,target=None):
        # exp(-i angle/2 P_mask) or exp(-i angle/2 P_mask*Z_target)
        k=len(mask_w)
        for bits in range(1<<k):
            qs=[mask_w[j] for j in range(k) if bits>>j&1]
            sign=(-1)**sum((bit_pattern>>q)&1 for q in qs)
            parity_rotate(qs+([] if target is None else [target]),angle*sign/(1<<k))
    def phase_basis(x,phase):expand_projector(list(range(n)),x,-2*phase)
    def local_pair(a,b,V):
        t=(a^b).bit_length()-1
        if a>>t&1:V=V[::-1,::-1]
        phase,theta,phi,lam=single_qubit_euler(V);controls=[q for q in range(n) if q!=t]
        expand_projector(controls,a,-2*(phase+(phi+lam)/2))
        expand_projector(controls,a,lam,t)
        # Ry basis change: Sdg then H, Z rotation, then H and S.
        add_gate("Sdg",[t]);add_gate("H",[t]);expand_projector(controls,a,theta,t);add_gate("H",[t]);add_gate("S",[t])
        expand_projector(controls,a,phi,t)
    X=np.array([[0,1],[1,0]],complex)
    def two_level(a,b,V):
        path=[a];x=a
        while (x^b).bit_count()>1:
            q=((x^b)&-(x^b)).bit_length()-1;x^=1<<q;path.append(x)
        swaps=list(zip(path,path[1:]))
        for x,y in swaps:local_pair(x,y,X)
        local_pair(path[-1],b,V)
        for x,y in reversed(swaps):local_pair(x,y,X)
    for x,v in enumerate(np.diag(A)):phase_basis(x,float(np.angle(v)))
    for a,b,V in reversed(steps):two_level(a,b,V)
    ref=c.unitary_matrix(max_qubits=3);err=float(np.max(abs(ref-U)))
    if err>tolerance:raise ValidationError(f"QR synthesis reference error {err}")
    return {"circuit":c,"max_error":err,"two_level_factors":len(steps),"entanglers":sum(i.name=="CNOT" for i in c),"method":"Givens/Gray/projector synthesis, no KAK optimality"}

def custom_device(width,*,topology="line",columns=None,name="synthetic-custom",duration_seconds=1e-7,error=0.001,t1=1e-4,t2=8e-5):
    from .device_profile import DeviceProfile
    if type(width)!=int or not 1<=width<=500 or topology not in ("line","grid") or not math.isfinite(error) or not 0<=error<=1:raise ValidationError("device shape/calibration")
    if topology=="line":edges=[(j,j+1) for j in range(width-1)]
    else:
        if type(columns)!=int or not 1<=columns<=width or width%columns:raise ValidationError("grid columns")
        edges=[(j,j+1) for j in range(width) if (j+1)%columns]+[(j,j+columns) for j in range(width-columns)]
    basis=("H","X","Rz","Ry","CNOT","SWAP","I")
    return DeviceProfile(name,width,basis,tuple(edges),{k:duration_seconds for k in basis},(t1,)*width,(t2,)*width,{k:error for k in basis},synthetic=True)

def simplify_classical(node,*,max_nodes=1024):
    """Typed data-only constant folding of integer/boolean expressions.
    Runtime measurement refs remain symbolic; no eval/host dispatch.
    """
    count=0
    def rec(x,depth=0):
        nonlocal count
        count+=1
        if count>max_nodes or depth>64:raise ResourceLimitExceeded("expression budget")
        if type(x) in (int,bool):
            if type(x)==int and x.bit_length()>64:raise ResourceLimitExceeded("integer width")
            return x, type(x)
        if not isinstance(x,dict):raise ValidationError("classical expression")
        if set(x)=={"bit"} and type(x["bit"])==int and 0<=x["bit"]<=499:return dict(x),bool
        if set(x)!={"op","args"} or not isinstance(x["args"],list) or len(x["args"])!=2:raise ValidationError("binary expression")
        a,ta=rec(x["args"][0],depth+1);b,tb=rec(x["args"][1],depth+1);op=x["op"]
        if op in ("+","-","*") and ta is tb is int:
            if type(a)==type(b)==int:
                v={"+":lambda:a+b,"-":lambda:a-b,"*":lambda:a*b}[op]()
                if v.bit_length()>64:raise ResourceLimitExceeded("integer result width")
                return v,int
            return {"op":op,"args":[a,b]},int
        if op in ("and","or","xor") and ta is tb is bool:
            if type(a)==type(b)==bool:return {"and":a and b,"or":a or b,"xor":a^b}[op],bool
            if op=="and" and (a is False or b is False):return False,bool
            if op=="or" and (a is True or b is True):return True,bool
            if op=="and" and a is True or op=="or" and a is False:return b,bool
            if op=="and" and b is True or op=="or" and b is False:return a,bool
            return {"op":op,"args":[a,b]},bool
        if op in ("eq","lt") and ta is tb and (op=="eq" or ta is int):
            if type(a)==type(b) and type(a) in (int,bool):return (a==b if op=="eq" else a<b),bool
            return {"op":op,"args":[a,b]},bool
        raise ValidationError("operator/type mismatch")
    out,t=rec(node);return {"expression":out,"type":"bool" if t is bool else "int","visited":count}
