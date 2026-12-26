"""Bounded, non-executing native circuit source, interchange preflight and fixture audit.

The native circuit subset is deliberately not the general-purpose .sq runtime.
No eval, exec, import, arbitrary attribute resolution, or host functions.
"""
from __future__ import annotations
import ast, hashlib, json, re, time
from dataclasses import dataclass
from importlib import metadata
from .errors import ValidationError, ResourceLimitExceeded, FeatureNotAvailableError, SansqritError
from .quantum.circuit_ir import CircuitIR, INSTRUCTION_SET, canonical_name
from .quantum.parameters import Parameter, ParameterExpression, expression_from_dict, parse_expression
from .compiler_a10 import digest, semantic_check

def _fail(node, message, code="SQ-250"):
    raise ValidationError(message,code=code,details={"line":getattr(node,"lineno",1),"column":getattr(node,"col_offset",0)+1},
                          remediation="Use the documented static circuit subset, or a trusted Python builder.")

def parse_sq(source, *, max_bytes=2<<20, max_operations=10000, max_qubits=500, lines=None):
    """Read one native circuit builder without running host code.

    Supported: let/const circuit = CircuitIR(n,m), named Parameter declarations,
    literal append, gate methods and numeric/symbolic parameters. Canonical
    exported expressions also preserve UID and bounds using literal dictionaries.
    ``lines`` receives the source line of every instruction.
    """
    if not isinstance(source,str): raise ValidationError("expected source text")
    if len(source.encode())>max_bytes: raise ResourceLimitExceeded("native source byte limit")
    source=re.sub(r"(?m)^(\s*)(?:let|const)\s+",r"\1",source)
    try: tree=ast.parse(source)
    except (SyntaxError,ValueError,RecursionError) as exc:
        raise ValidationError("invalid native circuit syntax",code="SQ-251",details={"line":getattr(exc,"lineno",1),"column":getattr(exc,"offset",1)}) from None
    if sum(1 for _ in ast.walk(tree))>max(1000,max_operations*40): raise ResourceLimitExceeded("native AST budget")
    circuit=None; var=None; symbols={}; decoded={}; where=[]
    def literal(n):
        try: return ast.literal_eval(n)
        except (ValueError,TypeError,RecursionError,SyntaxError): _fail(n,"expected literal value")
    def integer(n):
        v=literal(n)
        if type(v)!=int: _fail(n,"expected integer")
        return v
    def kwargs(call,allowed):
        out={}
        for k in call.keywords:
            if k.arg is None or k.arg not in allowed or k.arg in out: _fail(k,"unknown or duplicate keyword")
            out[k.arg]=literal(k.value)
        return out
    def param(n):
        if isinstance(n,ast.Dict):
            d=literal(n)
            try: return expression_from_dict(d,decoded)
            except (KeyError,TypeError,ValueError,AttributeError,RecursionError): _fail(n,"invalid parameter expression")
        if isinstance(n,ast.Constant) and isinstance(n.value,str):
            _fail(n,"string parameters are not permitted; declare a Parameter")
        try:
            return parse_expression(ast.unparse(n),symbols,allow_new_symbols=False)
        except (ValueError,TypeError,OverflowError,ArithmeticError,SansqritError,RecursionError): _fail(n,"invalid or undeclared parameter expression")
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name):
            name=node.targets[0].id; call=node.value
            if name.startswith("_") or name in symbols or name==var: _fail(node,"invalid or duplicate builder name")
            if call.func.id=="CircuitIR":
                if circuit is not None or not 1<=len(call.args)<=2: _fail(node,"one CircuitIR declaration required")
                n=integer(call.args[0]); m=integer(call.args[1]) if len(call.args)==2 else 0
                if not 1<=n<=max_qubits or not 0<=m<=max_qubits: raise ResourceLimitExceeded("native circuit width limit")
                opts=kwargs(call,{"name","metadata","global_phase"})
                if "metadata" in opts and not isinstance(opts["metadata"],dict): _fail(node,"metadata must be a dict")
                if "name" in opts and not isinstance(opts["name"],str): _fail(node,"name must be text")
                import math
                if "global_phase" in opts and (type(opts["global_phase"]) not in (int,float) or not math.isfinite(opts["global_phase"])): _fail(node,"invalid phase")
                circuit=CircuitIR(n,m,**opts);var=name;continue
            if call.func.id=="Parameter" and len(call.args)==1:
                label=literal(call.args[0]); opts=kwargs(call,{"bounds","uid"})
                if not isinstance(label,str):_fail(node,"parameter name must be text")
                symbols[name]=Parameter(label,**opts);continue
            _fail(node,"unsupported assignment")
        if not (circuit is not None and isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)):
            _fail(node,"only circuit declarations and gate calls are supported")
        call=node.value; fn=call.func
        if not (isinstance(fn,ast.Attribute) and isinstance(fn.value,ast.Name) and fn.value.id==var):
            _fail(node,"call is not on declared circuit")
        if len(circuit)>=max_operations: raise ResourceLimitExceeded("native operation budget")
        try:
            if fn.attr=="append":
                if not 2<=len(call.args)<=3: _fail(node,"append requires gate and wires")
                gate=literal(call.args[0]); wires=literal(call.args[1])
                if not isinstance(gate,str) or not isinstance(wires,(tuple,list)) or any(type(w)!=int for w in wires): _fail(node,"invalid gate or wire literals")
                ps=[]
                if len(call.args)==3:
                    if not isinstance(call.args[2],(ast.List,ast.Tuple)): _fail(node,"parameters must be list/tuple")
                    ps=[param(p) for p in call.args[2].elts]
                opts=kwargs(call,{"clbits","condition","matrix","label"})
                if "matrix" in opts:
                    if len(wires)>5:_fail(node,"custom matrix limit (5 wires)")
                    if isinstance(opts["matrix"],dict):
                        import numpy as np
                        m=opts["matrix"]
                        if set(m)!={"re","im"}:_fail(node,"invalid matrix fields")
                        re_,im=np.asarray(m["re"],float),np.asarray(m["im"],float)
                        if re_.shape!=im.shape or re_.shape!=(1<<len(wires),)*2:_fail(node,"matrix shape mismatch")
                        z=np.empty(re_.shape,complex);z.real=re_;z.imag=im;opts["matrix"]=z
                    elif not isinstance(opts["matrix"],list):_fail(node,"expected literal matrix")
                circuit.append(gate,wires,ps,**opts)
            elif fn.attr in {"measure","reset","barrier"}:
                if call.keywords: _fail(node,"directive keywords unsupported")
                if fn.attr=="measure" and len(call.args)==2:
                    q,b=map(literal,call.args)
                    circuit.measure(q,b)
                elif fn.attr=="reset" and len(call.args)==1: circuit.reset(integer(call.args[0]))
                elif fn.attr=="barrier": circuit.barrier(*(integer(q) for q in call.args))
                else:_fail(node,"directive arity mismatch")
            else:
                gate=canonical_name(fn.attr)
                if gate not in INSTRUCTION_SET or call.keywords: _fail(node,"unsupported gate method")
                nq,np_=INSTRUCTION_SET[gate]
                nq=len(call.args)-np_ if nq is None else nq
                if len(call.args)!=nq+np_: _fail(node,"gate method arity mismatch","SQ-214")
                circuit.append(gate,[integer(q) for q in call.args[np_:]],[param(p) for p in call.args[:np_]])
        except SansqritError as exc:
            exc.details.setdefault("line",node.lineno);exc.details.setdefault("column",node.col_offset+1);raise
        except (TypeError,ValueError,IndexError,OverflowError) as exc: _fail(node,"invalid circuit instruction: "+str(exc))
        where+=[node.lineno]*(len(circuit)-len(where))
    if lines is not None:lines[:]=where
    if circuit is None: _fail(tree,"missing CircuitIR declaration")
    return circuit

def emit_sq(c):
    """Canonical native circuit subset, with data-only parameter expression trees."""
    lines=["# Sansqrit static circuit source v1",f"let c = CircuitIR({c.n_qubits}, {c.n_clbits}, name={c.name!r}, metadata={c.metadata!r}, global_phase={c.global_phase!r})"]
    for i in c:
        ps=[p.to_dict() if isinstance(p,ParameterExpression) else float(p) for p in i.params]
        options={}
        if i.clbits:options["clbits"]=list(i.clbits)
        if i.condition is not None:options["condition"]=tuple(i.condition)
        if i.matrix is not None:
            if len(i.qubits)>5:raise ResourceLimitExceeded("native custom matrix limit")
            options["matrix"]={"re":i.matrix.real.tolist(),"im":i.matrix.imag.tolist()}
        if i.label is not None:options["label"]=i.label
        tail="".join(f", {k}={v!r}" for k,v in options.items())
        lines.append(f"c.append({i.name!r}, {list(i.qubits)!r}, {ps!r}{tail})")
    return "\n".join(lines)+"\n"

@dataclass(frozen=True)
class Adapter:
    name:str
    version:str
    importable:bool
    exportable:bool
    symbolic:bool
    dynamic:bool
    custom_unitary:bool
    global_phase:bool
    dependency:str|None=None
    diagram_only:bool=False
    def manifest(self):
        from dataclasses import asdict
        d=asdict(self)
        if self.dependency is not None:
            try:d["installed_version"]=metadata.version(self.dependency)
            except metadata.PackageNotFoundError:d["installed_version"]=None
        return d
    def preflight(self,c):
        if not self.exportable:raise FeatureNotAvailableError("format cannot export")
        if self.diagram_only:return
        if not self.symbolic and not c.is_bound():raise FeatureNotAvailableError("adapter requires parameter binding")
        if not self.dynamic and any(not i.is_gate or i.condition is not None for i in c):raise FeatureNotAvailableError("adapter does not support dynamic or classical instructions")
        if not self.custom_unitary and any(i.matrix is not None for i in c):raise FeatureNotAvailableError("adapter does not support explicit unitary")
        if not self.global_phase and c.global_phase!=0:raise FeatureNotAvailableError("adapter cannot preserve global phase")
        if self.name in {"qasm2","qasm3"}:
            if any(i.condition is not None and (not i.is_gate or (self.name=="qasm2" and c.n_clbits!=1)) for i in c):
                raise FeatureNotAvailableError("unsupported conditional instruction")
            if self.name=="qasm3" and any(i.name=="CU" for i in c):raise FeatureNotAvailableError("phase-bearing CU unsupported")
        if self.dependency and not self.manifest()["installed_version"]:raise FeatureNotAvailableError("optional dependency is not installed: "+self.dependency)

ADAPTERS={a.name:a for a in [
    Adapter("sqir","1",True,True,True,True,True,True),
    Adapter("sq","1",True,True,True,True,True,True),
    Adapter("qasm2","2.0 subset",True,True,False,True,False,False),
    Adapter("qasm3","3.0 subset",True,True,True,True,False,False),
    Adapter("svg","1",False,True,True,True,True,True,diagram_only=True),
    *[Adapter(f,"bounded subset",False,True,False,False,False,False,dep) for f,dep in [("qiskit","qiskit"),("cirq","cirq-core"),("braket","amazon-braket-sdk"),("pennylane","pennylane")]]
]}
def adapter_manifest():return [a.manifest() for a in ADAPTERS.values()]
def convert(source,format,*,bindings=None,verify=False):
    from .compiler import decompile,export_circuit
    from .circuit import Circuit
    if format not in ADAPTERS:raise ValidationError("unknown adapter")
    c=CircuitIR.from_legacy(source) if isinstance(source,Circuit) else decompile(source)
    if bindings is not None:c=c.bind(bindings,strict=True)
    a=ADAPTERS[format];a.preflight(c)
    payload=export_circuit(c,format)
    if verify:
        if not a.importable:raise FeatureNotAvailableError("cannot independently round trip this adapter")
        from .compiler import decompile
        if not semantic_check(c,decompile(payload)):raise ValidationError("round-trip mismatch")
    return payload
def fixture_report(fixtures,formats=("sqir","sq","qasm2","qasm3")):
    """Return every case/format outcome with explicit errors, bindings and counts."""
    from collections import Counter
    from .compiler import export_circuit,decompile
    rows=[]
    for name,c,bindings in fixtures:
        for fmt in formats:
            r={"fixture":name,"format":fmt,"digest":digest(c)}
            try:
                a=ADAPTERS[fmt];a.preflight(c)
                if not a.importable:
                    r.update(status="skipped",reason="adapter has no supported import")
                else:
                    result=decompile(export_circuit(c,fmt))
                    if not bindings and not c.is_bound():
                        r.update(status="skipped",reason="symbolic verification requires explicit fixtures")
                    else:
                        pairs=bindings or [None]
                        ok=True
                        for b in pairs:
                            x,y=(c,result) if b is None else (c.bind(b,strict=True),result.bind(b,strict=True))
                            ok=ok and semantic_check(x,y)
                        r.update(status="passed" if ok else "failed",bindings_tested=len(pairs))
            except (FeatureNotAvailableError,ResourceLimitExceeded) as e:r.update(status="unsupported",reason=str(e))
            except SansqritError as e:r.update(status="failed",reason=str(e),code=e.code)
            rows.append(r)
    return {"schema":"sansqrit.roundtrip/1","counts":dict(Counter(r["status"] for r in rows)),"rows":rows}

def profile_execution(c,*,backend="auto",shots=1024,seed=0,emulator=None):
    """Per-call profiler with an isolated MatrixEngine by default."""
    from .emulator import Emulator
    from .matrix_engine import MatrixEngine
    from . import __version__
    em=emulator or Emulator(engine=MatrixEngine())
    before=dict(em.engine.stats); t=time.perf_counter()
    r=em.run(c,backend=backend,shots=shots,seed=seed)
    elapsed=time.perf_counter()-t
    return r,{"schema":"sansqrit.profile/1","version":__version__,"fingerprint":digest(c),"backend_requested":backend,"backend_used":r.backend,"shots":shots,"seed":seed,"width":c.n_qubits,"operations":len(c),"depth":c.depth(),"seconds":elapsed,"cache_delta":{k:v-before.get(k,0) for k,v in em.engine.stats.items()},"settings":{"max_qubits":em.max_qubits,"max_support":em.max_support,"max_dense_bytes":em.max_dense_bytes,"max_operations":em.max_operations,"max_shots":em.max_shots,"max_bond_dim":em.max_bond_dim,"mps_cutoff":em.mps_cutoff},"exact":r.exact}

class InstructionRegistry:
    """Explicit data-only instruction definitions; no dynamic module loading.

    Built-in instructions have fixed arity/parameter counts. Custom definitions
    are independently validated CircuitIR templates lowered immediately at append.
    """
    def __init__(self):
        self._definitions={}
    def register(self,name,template):
        from .compiler import _copy_validated
        if not isinstance(name,str) or not name.isidentifier() or name.startswith("_") or name.lower() in {k.lower() for k in INSTRUCTION_SET}|{"unitary","measure","reset","barrier"} or name in self._definitions:raise ValidationError("invalid or duplicate custom instruction")
        if not isinstance(template,CircuitIR) or not 1<=template.n_qubits<=8 or template.n_clbits or not 1<=len(template)<=4096 or any(not i.is_gate or i.condition is not None for i in template):raise ValidationError("bounded gate-only template required")
        c=_copy_validated(template);self._definitions[name]=c.to_json(sort_keys=True)
    def manifest(self):
        out={k:{"wires":v[0],"parameters":v[1],"custom":False} for k,v in INSTRUCTION_SET.items()}
        for name,raw in self._definitions.items():
            c=CircuitIR.from_json(raw);out[name]={"wires":c.n_qubits,"parameters":c.num_parameters,"custom":True,"sha256":hashlib.sha256(raw.encode()).hexdigest()}
        return out
    def append(self,destination,name,wires,params=(),*,inverse=False):
        from .compiler import _append
        wires=tuple(wires);params=tuple(params)
        if name not in self._definitions:
            if inverse:
                temp=CircuitIR(destination.n_qubits);temp.append(name,wires,params);temp=temp.inverse()
                for i in temp:_append(destination,i)
                destination.global_phase+=temp.global_phase
            else:destination.append(name,wires,params)
            return destination
        c=CircuitIR.from_json(self._definitions[name])
        if len(wires)!=c.n_qubits or len(set(wires))!=len(wires) or any(type(q)!=int or not 0<=q<destination.n_qubits for q in wires):raise ValidationError("custom gate arity or wire mismatch",code="SQ-214")
        if len(params)!=c.num_parameters:raise ValidationError("custom parameter count mismatch",code="SQ-215")
        c=c.bind(params,strict=True)
        if inverse:c=c.inverse()
        temp=CircuitIR(destination.n_qubits,destination.n_clbits,global_phase=c.global_phase)
        for i in c:temp.append(i.name,[wires[q] for q in i.qubits],i.params,matrix=i.matrix,label=i.label)
        destination.instructions.extend(temp.instructions);destination.global_phase+=temp.global_phase
        return destination

def lint_sq(source):
    """Stable first diagnostic, line, column and remediation; no executable output on failure."""
    try:
        c=parse_sq(source)
        return {"valid":True,"diagnostics":[],"fingerprint":digest(c),"operations":len(c)}
    except SansqritError as e:
        return {"valid":False,"diagnostics":[e.to_dict()]}

def differential_fuzz(*,seed=0,cases=48,max_width=4,depth=12):
    """Seeded bounded random compiler/route differential checks with reduction.
    On failure, greedily remove operations while preserving failure status.
    """
    import numpy as np
    from .compiler import compile_circuit,CompilerTarget
    from .compiler_passes import append,blank
    if type(cases)!=int or not 1<=cases<=200 or not 2<=max_width<=5 or not 1<=depth<=32:raise ValidationError("invalid fuzz budget")
    rng=np.random.default_rng(seed);rows=[]
    for case in range(cases):
        n=int(rng.integers(2,max_width+1));dynamic=case%4==0
        c=CircuitIR(n,1 if dynamic else 0)
        for j in range(depth):
            q=int(rng.integers(n));choice=int(rng.integers(8))
            if choice<3:c.append(("H","S","X")[choice],[q])
            elif choice<6:c.append(("Rx","Ry","Rz")[choice-3],[q],[float(rng.uniform(-3,3))])
            else:
                r=int(rng.choice([v for v in range(n) if v!=q]));c.append("CNOT" if choice==6 else "CZ",[q,r])
            if dynamic and j==depth//2:c.measure(q,0);c.x((q+1)%n,condition=(0,1));c.reset(q)
        target=CompilerTarget(coupling=tuple((i,i+1) for i in range(n-1)),name="linear")
        def failure(src):
            try:
                r=compile_circuit(src,target=target,verify=True)
                return None
            except (SansqritError,ValueError) as exc:return str(exc)
        error=failure(c)
        row={"case":case,"width":n,"operations":len(c),"source_digest":digest(c),"target":{"name":target.name,"coupling":target.coupling},"status":"passed" if error is None else "failed"}
        if error is not None:
            reduced=c
            # Greedy one-instruction reduction; capped by input depth.
            i=0
            while i<len(reduced):
                t=blank(reduced)
                for j,ins in enumerate(reduced):
                    if i!=j:append(t,ins)
                if failure(t)==error:reduced=t
                else:i+=1
            row.update(error=error,source=c.to_json(sort_keys=True),reproducer=reduced.to_json(sort_keys=True))
        rows.append(row)
    return {"seed":seed,"cases":cases,"depth":depth,"max_width":max_width,"rows":rows,"passed":sum(r["status"]=="passed" for r in rows)}
