"""Inspectable compiler passes, scheduling and portable dependency artifacts."""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from typing import Callable
import math
import numpy as np
from .errors import ValidationError, FeatureNotAvailableError, ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import instruction_matrix

def blank(c):
    return CircuitIR(c.n_qubits,c.n_clbits,name=c.name,metadata=dict(c.metadata),global_phase=c.global_phase)

def append(c,i):
    c.append(i.name,i.qubits,i.params,clbits=i.clbits,condition=i.condition,matrix=i.matrix,label=i.label)

@dataclass(frozen=True)
class CompilerPass:
    name: str
    transform: Callable[[CircuitIR],CircuitIR]
    precondition: Callable[[CircuitIR],bool] | None = None
    postcondition: Callable[[CircuitIR],bool] | None = None

class PassManager:
    """Trusted local Python plugin API; no automatic loading or remote code."""
    def __init__(self,passes=(),max_operations=100000):
        self.passes=tuple(passes);self.max_operations=max_operations
    def run(self,c,callback=None):
        from .compiler import _copy_validated
        out=_copy_validated(c);trace=[]
        for p in self.passes:
            if len(out)>self.max_operations:raise ResourceLimitExceeded("pass input exceeds operation budget")
            if p.precondition and not p.precondition(out):raise ValidationError(f"{p.name} precondition failed")
            before=len(out);out=_copy_validated(p.transform(out.copy()))
            if len(out)>self.max_operations:raise ResourceLimitExceeded("pass output exceeds operation budget")
            if p.postcondition and not p.postcondition(out):raise ValidationError(f"{p.name} postcondition failed")
            record={"pass":p.name,"before":before,"after":len(out),"depth":out.depth()};trace.append(record)
            if callback:callback(dict(record),out.copy())
        return out,trace

def lower_three(c):
    """Exact fixed decomposition for Toffoli, CCZ, Fredkin and 2-control aliases."""
    out=blank(c)
    for i in c:
        name=i.name
        if name in {"MCX","MCZ"} and len(i.qubits)==3:name={"MCX":"Toffoli","MCZ":"CCZ"}[name]
        if name not in {"Toffoli","CCZ","Fredkin"}:append(out,i);continue
        a,b,t=i.qubits
        def emit(g,*qs):out.append(g,qs,condition=i.condition)
        def toff(x,y,z):
            emit("H",z);emit("CNOT",y,z);emit("Tdg",z);emit("CNOT",x,z);emit("T",z)
            emit("CNOT",y,z);emit("Tdg",z);emit("CNOT",x,z);emit("T",y);emit("T",z);emit("H",z)
            emit("CNOT",x,y);emit("T",x);emit("Tdg",y);emit("CNOT",x,y)
        if name=="CCZ":emit("H",t);toff(a,b,t);emit("H",t)
        elif name=="Fredkin":emit("CNOT",t,b);toff(a,b,t);emit("CNOT",t,b)
        else:toff(a,b,t)
    return out

def single_qubit_euler(matrix):
    """Return (global_phase, theta, phi, lambda) for an arbitrary 2x2 unitary."""
    u=np.asarray(matrix,dtype=complex)
    if u.shape!=(2,2) or not np.allclose(u.conj().T@u,np.eye(2),atol=1e-9):raise ValidationError("expected 2x2 unitary")
    theta=2*math.atan2(abs(u[1,0]),abs(u[0,0]))
    if abs(u[0,0])<1e-12:
        phase=0.;phi=float(np.angle(u[1,0]));lam=float(np.angle(-u[0,1]))
    elif abs(u[1,0])<1e-12:
        phase=float(np.angle(u[0,0]));phi=0.;lam=float(np.angle(u[1,1])-phase)
    else:
        phase=float(np.angle(u[0,0]));phi=float(np.angle(u[1,0])-phase);lam=float(np.angle(-u[0,1])-phase)
    return phase,theta,phi,lam

def dependency_graph(c):
    """Conservative wire and classical read/write hazard graph."""
    last={};parents=[]
    for j,i in enumerate(c):
        keys=[("q",q) for q in i.qubits]+[("c",b) for b in i.clbits]
        if i.condition is not None:keys.append(("c",i.condition[0]))
        # Quantum/classical resources remain serialized on repeated use.
        parents.append(sorted({last[k] for k in keys if k in last}))
        for k in keys:last[k]=j
    return parents

def graph_dot(c):
    parents=dependency_graph(c)
    nodes=[f'  n{k} [label="{i.name} {",".join(map(str,i.qubits))}"];' for k,i in enumerate(c)]
    edges=[f"  n{p} -> n{k};" for k,ps in enumerate(parents) for p in ps]
    return "digraph circuit {\n"+"\n".join(nodes+edges)+"\n}"

def schedule(c,durations,*,method="asap"):
    """ASAP or ALAP schedule given positive per-gate durations; barriers may be zero."""
    if method not in {"asap","alap"}:raise ValidationError("unknown schedule method")
    parents=dependency_graph(c);ds=[]
    for i in c:
        d=durations.get(i.name,0 if i.name=="barrier" else None)
        if d is None or not math.isfinite(d) or d<0 or (d==0 and i.name!="barrier"):
            raise ValidationError(f"invalid/missing duration for {i.name}")
        ds.append(float(d))
    starts=[]
    for j,ps in enumerate(parents):starts.append(max((starts[p]+ds[p] for p in ps),default=0.))
    total=max((t+d for t,d in zip(starts,ds)),default=0.)
    if method=="alap":
        children=defaultdict(list)
        for j,ps in enumerate(parents):
            for p in ps:children[p].append(j)
        for j in reversed(range(len(ds))):starts[j]=min((starts[k] for k in children[j]),default=total)-ds[j]
    return {"method":method,"makespan":total,"instructions":[{"index":j,"gate":i.name,"qubits":list(i.qubits),"start":starts[j],"duration":ds[j],"parents":parents[j]} for j,i in enumerate(c)]}

def validate_target(c,target):
    edges=set(target.coupling or ())
    for i in c:
        if not i.is_gate:continue
        if target.basis is not None and i.name not in target.basis:raise ValidationError(f"illegal target gate {i.name}")
        if target.coupling is not None and len(i.qubits)>1:
            if len(i.qubits)!=2:raise ValidationError("multiwire operation not routed")
            a,b=i.qubits
            if (a,b) not in edges and ((target.directed and i.name=="CNOT") or (b,a) not in edges):
                raise ValidationError(f"illegal target edge {a},{b}")
    return True

def commute_cancel(c,*,lookback=128):
    """Cancel inverse pairs across gates acting on disjoint wires.

    Barriers, labels, classical control and nonunitary instructions are fences.
    Bounded scan; does not infer general commutation.
    """
    from .compiler import _INVERSE
    out=blank(c)
    for i in c:
        cancelled=False
        if i.is_gate and not i.condition and not i.label and not i.params and i.matrix is None:
            for j in range(len(out.instructions)-1,max(-1,len(out.instructions)-1-lookback),-1):
                p=out.instructions[j]
                if not p.is_gate or p.condition or p.label:break
                if set(i.qubits).isdisjoint(p.qubits):continue
                if p.qubits==i.qubits and not p.params and p.matrix is None and _INVERSE.get(p.name)==i.name:
                    del out.instructions[j];cancelled=True
                break
        if not cancelled:append(out,i)
    return out

def compress_single_qubit(c,*,engine=None):
    """Fuse consecutive bound, unconditional one-wire chains into a U3 plus phase."""
    from .matrix_engine import DEFAULT_MATRIX_ENGINE,SparseMatrix
    from .quantum.simulator import instruction_matrix
    eng=engine or DEFAULT_MATRIX_ENGINE;out=blank(c);pending=[]
    def flush():
        if len(pending)==1:append(out,pending[0])
        elif pending:
            m=SparseMatrix.from_dense(np.eye(2))
            for i in pending:m=eng.multiply(SparseMatrix.from_dense(instruction_matrix(i)),m)
            phase,theta,phi,lam=single_qubit_euler(m.to_dense());out.global_phase+=phase
            out.append("U3",pending[0].qubits,[theta,phi,lam])
        pending.clear()
    for i in c:
        if i.is_gate and len(i.qubits)==1 and not i.condition and not i.parameters and not i.label:
            if pending and pending[0].qubits!=i.qubits:flush()
            pending.append(i)
        else:flush();append(out,i)
    flush();return out

def linear_map(c):
    """GF(2) map on computational basis bits for CNOT/SWAP-only circuits."""
    if c.n_qubits>512:raise ResourceLimitExceeded("linear synthesis limit")
    a=np.eye(c.n_qubits,dtype=np.uint8)
    for i in c:
        if i.condition or i.label or i.name not in {"CNOT","SWAP","I","barrier"}:raise ValidationError("linear circuit required")
        if i.name=="CNOT":x,y=i.qubits;a[y]^=a[x]
        if i.name=="SWAP":x,y=i.qubits;a[[x,y]]=a[[y,x]]
    return a

def synthesize_linear(matrix):
    """Reversible Gaussian elimination of a nonsingular GF(2) map."""
    from .quantum.circuit_ir import CircuitIR
    a=np.asarray(matrix)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 1<=len(a)<=512 or not np.isin(a,[0,1]).all():raise ValidationError("binary square matrix required")
    a=a.astype(np.uint8,copy=True);n=len(a);ops=[]
    for k in range(n):
        rows=np.flatnonzero(a[k:,k])
        if not len(rows):raise ValidationError("singular binary map")
        j=int(rows[0])+k
        if j!=k:a[[j,k]]=a[[k,j]];ops.append(("SWAP",j,k))
        for i in np.flatnonzero(a[:,k]):
            if i!=k:a[i]^=a[k];ops.append(("CNOT",k,int(i)))
    c=CircuitIR(n)
    for name,x,y in reversed(ops):c.append(name,(x,y))
    return c

def lower_controlled(c,basis=None):
    """Exact controlled rotation and U3 decomposition, preserving symbolic angles.

    Emits CNOT, H, Rz, Ry, Phase. If basis is given, gates already legal
    are untouched; basis conversion handles emitted primitives afterwards.
    """
    out=blank(c)
    for i in c:
        if i.name not in {"CRx","CRy","CRz","CP","CU"} or (basis is not None and i.name in basis):
            append(out,i);continue
        a,b=i.qubits
        def emit(n,q,p=()):out.append(n,q,p,condition=i.condition)
        def cx():emit("CNOT",(a,b))
        def rot(kind,x):emit(kind,(b,),(x,))
        if i.name in {"CRx","CRy","CRz"}:
            t=i.params[0]
            if i.name=="CRx":emit("H",(b,))
            kind="Ry" if i.name=="CRy" else "Rz"
            rot(kind,t/2);cx();rot(kind,-t/2);cx()
            if i.name=="CRx":emit("H",(b,))
        elif i.name=="CP":
            t=i.params[0];emit("Phase",(a,),(t/2,));rot("Phase",t/2);cx();rot("Phase",-t/2);cx()
        else:
            t,p,l=i.params
            emit("Phase",(a,),((p+l)/2,));rot("Rz",(l-p)/2);cx()
            rot("Rz",-(p+l)/2);rot("Ry",-t/2);cx()
            rot("Ry",t/2);rot("Rz",p)
    return out

def defer_single_measurement(c):
    """Defer one control measurement across gate-only classical feedback.

    Only one measurement may precede later gates; its classical destination
    must be unique. Later gates cannot touch the measured wire and conditions
    must depend on that one bit. No reset. Preserves measured probabilities,
    not a general quantum instrument rewrite.
    """
    from .quantum.simulator import instruction_matrix
    if not c.is_bound() or any(i.name=="reset" for i in c):raise ValidationError("bound no-reset circuit required")
    first=next((j for j,i in enumerate(c) if i.name=="measure"),None)
    if first is None:return c.copy()
    m=c.instructions[first]
    if len(m.qubits)!=1 or 0 in (len(m.clbits),) or m.condition:raise ValidationError("single unconditional measure required")
    q,bit=m.qubits[0],m.clbits[0]
    out=blank(c)
    for i in c.instructions[:first]:append(out,i)
    for i in c.instructions[first+1:]:
        if q in i.qubits or bit in i.clbits:raise ValidationError("deferred measured resource reused")
        if i.condition is not None:
            if not i.is_gate or i.condition[0]!=bit or len(i.qubits)>3:raise ValidationError("unsupported feedback")
            u=instruction_matrix(i);d=len(u);mat=np.eye(2*d,dtype=complex);offset=i.condition[1]*d;mat[offset:offset+d,offset:offset+d]=u
            out.unitary(mat,(q,*i.qubits))
        else:append(out,i)
    append(out,m);return out

def lint(c,target=None):
    """Instruction-index diagnostics; validates each typed instruction independently."""
    diagnostics=[];written=set();measured=set()
    def emit(j,code,message,remediation,severity="warning"):
        diagnostics.append({"instruction":j,"code":code,"message":message,"remediation":remediation,"severity":severity})
    for j,i in enumerate(c):
        try:
            probe=blank(c);append(probe,i)
        except Exception as exc:
            emit(j,"SQ-L001",str(exc),"correct gate name, parameters, wires or matrix","error");continue
        if i.parameters:emit(j,"SQ-L002","unbound parameter","bind values before numerical execution")
        if i.condition and i.condition[0] not in written:emit(j,"SQ-L003","condition reads initialized-zero classical bit","measure/write the bit first or confirm zero-conditioned intent")
        if i.is_gate and measured.intersection(i.qubits):emit(j,"SQ-L004","gate touches previously measured wire","confirm intended dynamic circuit; use trajectory backend")
        if i.name=="measure":written.update(i.clbits);measured.update(i.qubits)
        if i.name=="reset":measured.difference_update(i.qubits)
        if target is not None:
            try:validate_target(probe,target)
            except ValidationError as exc:emit(j,"SQ-L005",str(exc),"compile for the selected device or change target","error")
    return diagnostics

def resource_metrics(c):
    """Logical gate counts, depth, and T-depth on conservative DAG layers."""
    parents=dependency_graph(c);td=[];depth=[];counts={}
    for j,i in enumerate(c):
        counts[i.name]=counts.get(i.name,0)+1
        depth.append(1+max((depth[p] for p in parents[j]),default=0))
        td.append(int(i.name in {"T","Tdg"})+max((td[p] for p in parents[j]),default=0))
    return {"width":c.n_qubits,"depth":max(depth,default=0),"gate_counts":counts,"t_count":counts.get("T",0)+counts.get("Tdg",0),"t_dependency_depth":max(td,default=0),"two_wire_gates":sum(i.is_gate and len(i.qubits)==2 for i in c),"scope":"logical instructions; no fault-tolerant synthesis or parallel factory allocation"}
