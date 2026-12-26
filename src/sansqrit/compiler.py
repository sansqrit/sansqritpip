"""Typed compiler/decompiler with conservative rewrites and topology routing."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from typing import Iterable
import numpy as np
from .errors import FeatureNotAvailableError, ValidationError
from .quantum.circuit_ir import CircuitIR, Instruction
from .quantum.simulator import instruction_matrix, equivalent
from .matrix_engine import MatrixEngine, DEFAULT_MATRIX_ENGINE

_INVERSE={"I":"I","X":"X","Y":"Y","Z":"Z","H":"H","S":"Sdg","Sdg":"S","T":"Tdg","Tdg":"T","SX":"SXdg","SXdg":"SX","CNOT":"CNOT","CZ":"CZ","SWAP":"SWAP","Toffoli":"Toffoli","CCZ":"CCZ","Fredkin":"Fredkin","MCX":"MCX","MCZ":"MCZ"}
_ROT={"Rx","Ry","Rz","Phase","RXX","RYY","RZZ","RZX","CRx","CRy","CRz","CP"}


def _blank(c):
    return CircuitIR(c.n_qubits,c.n_clbits,name=c.name,metadata=dict(c.metadata),global_phase=c.global_phase)


def _append(c,i):
    c.append(i.name,i.qubits,i.params,clbits=i.clbits,condition=i.condition,matrix=i.matrix,label=i.label)


def _copy_validated(c):
    if not math.isfinite(c.global_phase):raise ValidationError("nonfinite global phase")
    out=_blank(c)
    for ins in c.instructions: _append(out,ins)
    return out


@dataclass(frozen=True)
class CompilerTarget:
    """Optional undirected coupling graph and permitted canonical gate names."""
    coupling: tuple[tuple[int,int],...] | None = None
    basis: frozenset[str] | None = None
    name: str = "generic"
    directed: bool = False


@dataclass
class CompiledCircuit:
    circuit: CircuitIR
    source_digest: str
    target: str
    passes: list[dict] = field(default_factory=list)
    verification: str = "not_requested"

    def manifest(self):
        return {"schema":"sansqrit.compiled/1","source_digest":self.source_digest,"target":self.target,
                "passes":self.passes,"verification":self.verification,
                "circuit_digest":sha256(self.circuit.to_json(sort_keys=True).encode()).hexdigest(),
                "qubits":self.circuit.n_qubits,"operations":len(self.circuit)}

    def export(self,format="sqir"):
        return export_circuit(self.circuit,format)

    def run(self,**kwargs):
        from .emulator import Emulator
        emulator=kwargs.pop("emulator",None) or Emulator()
        return emulator.run(self.circuit,**kwargs)


def _shortest(n, edges, start, end):
    graph={i:set() for i in range(n)}
    for a,b in edges:
        if not (0<=a<n and 0<=b<n and a!=b): raise ValidationError("invalid coupling edge")
        graph[a].add(b); graph[b].add(a)
    todo=deque([[start]]); seen={start}
    while todo:
        path=todo.popleft()
        if path[-1]==end:return path
        for q in sorted(graph[path[-1]]-seen):
            seen.add(q); todo.append(path+[q])
    raise ValidationError(f"no coupling route between {start} and {end}")


def _optimize(c):
    out=_blank(c)
    for i in c.instructions:
        prev=out.instructions[-1] if out.instructions else None
        if i.is_gate and not i.condition and not i.label:
            if i.name=="I": continue
            if prev and not prev.condition and not prev.label and prev.qubits==i.qubits:
                if _INVERSE.get(prev.name)==i.name and not prev.params and not i.params:
                    out.instructions.pop(); continue
                if prev.name==i.name and i.name in _ROT:
                    out.instructions.pop()
                    out.append(i.name,i.qubits,[prev.params[0]+i.params[0]])
                    continue
        _append(out,i)
    return out


def _routing(c,target):
    if target.coupling is None:return c
    out=_blank(c)
    for i in c.instructions:
        if not i.is_gate or len(i.qubits)<2:
            _append(out,i);continue
        if len(i.qubits)!=2: raise FeatureNotAvailableError("topology routing supports gates of at most two wires; decompose first")
        a,b=i.qubits; path=_shortest(c.n_qubits,target.coupling,a,b)
        swaps=list(zip(path[:-2],path[1:-1]))
        # Restore the original layout after each instruction, including conditional gates.
        for x,y in swaps:out.swap(x,y)
        out.append(i.name,[path[-2],b],i.params,condition=i.condition,matrix=i.matrix,label=i.label)
        for x,y in reversed(swaps):out.swap(x,y)
    return out


def _basis(c,target):
    if target.basis is None:return c
    out=_blank(c)
    for i in c.instructions:
        if not i.is_gate or i.name in target.basis:
            _append(out,i);continue
        try:done=_basis_rules(c,i,target)
        except FeatureNotAvailableError:
            from .synthesis_a22 import native_set,translate_basis
            native=native_set(target.basis)
            if native is None or i.parameters or i.label is not None:raise
            one=CircuitIR(c.n_qubits,c.n_clbits);_append(one,i)
            done,_=translate_basis(one,native)
        out.global_phase+=done.global_phase
        for x in done.instructions:_append(out,x)
    return out


def _basis_rules(c,i,target):
    """Written rules for one gate; gates without one are synthesised from their matrix."""
    out=CircuitIR(c.n_qubits,c.n_clbits)
    def emit(name,qs,params=()):
        if name not in target.basis: raise FeatureNotAvailableError(f"target basis cannot lower {i.name}: missing {name}")
        out.append(name,qs,params,condition=i.condition)
    if i.name=="SWAP":
        a,b=i.qubits;emit("CNOT",[a,b]);emit("CNOT",[b,a]);emit("CNOT",[a,b])
    elif i.name=="CZ":
        a,b=i.qubits;emit("H",[b]);emit("CNOT",[a,b]);emit("H",[b])
    elif i.name=="I":pass
    elif i.name in {"S","Sdg","T","Tdg","Z"}:
        angle={"S":math.pi/2,"Sdg":-math.pi/2,"T":math.pi/4,"Tdg":-math.pi/4,"Z":math.pi}[i.name]
        emit("Phase",i.qubits,[angle])
    elif len(i.qubits)==1 and not i.parameters and "U3" in target.basis and i.condition is None:
        from .compiler_passes import single_qubit_euler
        phase,theta,phi,lam=single_qubit_euler(instruction_matrix(i))
        out.global_phase+=phase
        emit("U3",i.qubits,[theta,phi,lam])
    else:raise FeatureNotAvailableError(f"no validated lowering for {i.name} to {sorted(target.basis)}")
    return out


def _fuse(c,engine):
    out=_blank(c); pending=None
    def flush():
        if pending is not None: _append(out,pending)
    for i in c.instructions:
        eligible=i.is_gate and i.condition is None and len(i.qubits)<=2 and not i.parameters and not i.label
        if eligible and pending is not None and i.qubits==pending.qubits:
            # a symbolic pattern plan, then bind both numeric local matrices
            from .matrix_engine import SparseMatrix
            a=SparseMatrix.from_dense(instruction_matrix(i));b=SparseMatrix.from_dense(instruction_matrix(pending))
            m=engine.multiply(a,b).to_dense()
            pending=Instruction("unitary",i.qubits,matrix=engine.block(m))
        else:
            flush();pending=i if eligible else None
            if not eligible:_append(out,i)
    flush();return out


def _direction(c,target):
    if not target.directed or target.coupling is None:return c
    edges=set(target.coupling);out=_blank(c)
    for i in c:
        if i.name=="CNOT" and i.qubits not in edges:
            a,b=i.qubits
            if (b,a) not in edges:raise ValidationError("CNOT edge unavailable")
            if target.basis is not None and "H" not in target.basis:raise FeatureNotAvailableError("direction correction requires H in target basis")
            for g,qs in [("H",(a,)),("H",(b,)),("CNOT",(b,a)),("H",(a,)),("H",(b,))]:
                out.append(g,qs,condition=i.condition)
        else:_append(out,i)
    return out

def compile_circuit(source, *, target=None, bindings=None, optimize=True, fuse=False, verify=False, engine=None, passes=(), callback=None, phase_polynomial=False, compression_preset=None, linear_reversible=False, cache=None):
    """Compile CircuitIR, SQIR JSON or supported OpenQASM into a pass-traced artifact."""
    if cache is not None:
        from .compiler_a13 import CompileCache
        if not isinstance(cache,CompileCache) or passes or callback is not None or engine is not None:raise ValidationError("cache requires built-in passes and default engine")
        return cache.compile(decompile(source) if isinstance(source,str) else source,target=target,bindings=bindings,optimize=optimize,fuse=fuse,verify=verify,phase_polynomial=phase_polynomial,compression_preset=compression_preset,linear_reversible=linear_reversible)
    from .circuit import Circuit
    if not isinstance(source,(str,CircuitIR,Circuit)):raise ValidationError("source must be CircuitIR, legacy Circuit, or source text")
    c=decompile(source) if isinstance(source,str) else _copy_validated(source if isinstance(source,CircuitIR) else CircuitIR.from_legacy(source))
    if bindings is not None:c=c.bind(bindings,strict=True)
    original=c.copy();target=CompilerTarget() if target is None else target;engine=engine or DEFAULT_MATRIX_ENGINE
    from .quantum.circuit_ir import INSTRUCTION_SET
    if not isinstance(target,CompilerTarget):raise ValidationError("target must be CompilerTarget")
    if target.basis is not None and (not isinstance(target.basis,(set,frozenset)) or set(target.basis)-set(INSTRUCTION_SET)-{"unitary"}):raise ValidationError("invalid target basis")
    if target.coupling is not None:
        if any(not isinstance(e,(list,tuple)) or len(e)!=2 or any(type(q)!=int or not 0<=q<c.n_qubits for q in e) or e[0]==e[1] for e in target.coupling):raise ValidationError("invalid target coupling graph")
    digest=sha256(c.to_json(sort_keys=True).encode()).hexdigest(); trace=[]
    from .compiler_passes import lower_three, validate_target, PassManager, commute_cancel, lower_controlled
    from .compiler_a7 import lower_multicontrol
    if passes:
        c,extra=PassManager(passes).run(c,callback=callback);trace.extend(extra)
    from .compiler_a9 import optimize_fixed
    from .compiler_a8 import phase_optimize
    from .compiler_a12 import optimize_linear
    for name,fn in [("linear_reversible",optimize_linear if linear_reversible else None),("compression",(lambda x:optimize_fixed(x,preset=compression_preset)[0]) if compression_preset is not None else None),
                    ("phase_polynomial",phase_optimize if phase_polynomial else None),
                    ("rewrite",_optimize if optimize else None),
                    ("commute_cancel",commute_cancel if optimize else None),
                    ("multicontrol",lambda x:lower_multicontrol(x) if target.basis is not None and any(i.name in {"MCX","MCZ"} and i.name not in target.basis for i in x) else x),
                    ("decompose",lower_three if target.coupling is not None or target.basis is not None else None),
                    ("controlled_decomposition",lambda x:lower_controlled(x,target.basis) if target.basis is not None else x),
                    ("routing",lambda x:_routing(x,target)),
                    ("basis",lambda x:_basis(x,target)),
                    ("direction",lambda x:_direction(x,target)),
                    ("matrix_fusion",lambda x:_fuse(x,engine) if fuse else x)]:
        if fn is None:continue
        if name=="matrix_fusion" and fuse and target.basis is not None:
            raise ValidationError("matrix fusion emits unitary blocks; incompatible with explicit target basis")
        before=len(c);c=fn(c)
        trace.append({"pass":name,"before":before,"after":len(c),"depth":c.depth()})
        if callback:callback(dict(trace[-1]),c.copy())
    validate_target(c,target)
    verification="not_requested"
    if verify:
        if not original.is_bound():raise ValidationError("exact compiler verification requires bound parameters")
        if any(not i.is_gate and i.name!="barrier" or i.condition for i in original):
            from .compiler_a7 import equivalent_instrument
            if not equivalent_instrument(original,c):raise ValidationError("compiler instrument equivalence check failed")
            verification="exact_instrument"
        else:
            if original.n_qubits>8:raise ValidationError("exact unitary verification supports up to 8 qubits")
            if not equivalent(original,c,up_to_global_phase=False,max_qubits=8):raise ValidationError("compiler equivalence check failed")
            verification="exact_unitary"
    return CompiledCircuit(c,digest,target.name,trace,verification)


def decompile(source):
    """Strict SQIR/OpenQASM import. Recovers supported instructions, not original high-level intent."""
    if isinstance(source,CircuitIR): return _copy_validated(source)
    if not isinstance(source,str):raise ValidationError("expected CircuitIR, SQIR JSON or OpenQASM text")
    if source.lstrip().startswith("{"):c=CircuitIR.from_json(source)
    elif source.lstrip().upper().startswith("OPENQASM") or source.lstrip().startswith(("//","/*")):c=CircuitIR.from_qasm(source)
    else:
        from .compiler_a12 import parse_native
        c=parse_native(source)
    return _copy_validated(c)


def export_circuit(c, format="sqir"):
    """Strict interchange; refuses representations that would discard semantic information."""
    fmt=format.lower()
    if fmt in {"json","sqir"}:return c.to_json(indent=2)
    if fmt=="sq":
        from .compiler_a11 import emit_sq
        return emit_sq(c)
    if fmt=="svg":
        from .compiler_a7 import circuit_svg
        return circuit_svg(c)
    if fmt=="dot":
        from .compiler_passes import graph_dot
        return graph_dot(c)
    if fmt=="graph":
        from .compiler_passes import dependency_graph
        return json.dumps({"instructions":[i.to_dict() for i in c],"parents":dependency_graph(c)},indent=2)
    if fmt in {"qasm2","qasm3"}:
        if c.global_phase!=0:raise ValidationError("this QASM exporter cannot preserve nonzero global phase; use SQIR")
        if any(i.condition is not None and not i.is_gate for i in c):raise ValidationError("conditional non-gate export unsupported")
        if fmt=="qasm3":
            if any(i.name=="CU" for i in c):raise FeatureNotAvailableError("QASM3 CU requires a fourth phase parameter; use SQIR or QASM2")
            names=[p.name.replace("[","_").replace("]","") for p in c.parameters]
            if len(set(names))!=len(names):raise ValidationError("QASM parameter names collide")
        return c.to_qasm2() if fmt=="qasm2" else c.to_qasm3()
    if fmt in {"qiskit-py","cirq-py","qpy"}:
        from .compiler_exports import sdk_source,qpy_bytes
        if fmt=="qpy":return qpy_bytes(c)
        return sdk_source(c,fmt.split("-")[0])
    if fmt in {"qiskit","cirq","braket","pennylane"}:
        from . import interop
        from importlib.util import find_spec
        if find_spec(fmt) is None: raise FeatureNotAvailableError(f"install sansqrit[{fmt}] to export")
        return getattr(interop,{"qiskit":"to_qiskit","cirq":"to_cirq","braket":"to_braket","pennylane":"apply_to_pennylane"}[fmt])(c)
    raise ValidationError(f"unsupported export format {format!r}")
