"""Scoped declarative composite lowering, constrained target placement and pipeline."""
from __future__ import annotations
import math,time,json
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR,canonical_name,INSTRUCTION_SET
from .quantum.parameters import Parameter,ParameterExpression,parse_expression
from .compiler import CompilerTarget,compile_circuit,_append,_copy_validated
from .compiler_a10 import digest,semantic_check

def lower_program(definitions,entry,*,arguments=(),max_operations=10000,max_visits=40000):
    """Data-only subroutines with lexical parameters, nested calls, inverse,
    constant bounded repetitions, and a per-emitted-gate source path.
    No Python code or dynamic measured control is evaluated here.
    """
    if not isinstance(definitions,dict) or not 1<=len(definitions)<=128 or entry not in definitions:raise ValidationError("invalid definitions")
    if type(max_operations)!=int or not 1<=max_operations<=100000 or type(max_visits)!=int or not 1<=max_visits<=400000:raise ValidationError("invalid expansion budget")
    for name,d in definitions.items():
        if not isinstance(name,str) or not name.isidentifier() or name.startswith("_") or not isinstance(d,dict) or set(d)!={"wires","parameters","steps"}:raise ValidationError("invalid definition schema")
        try:canonical_name(name)
        except ValidationError:pass
        else:raise ValidationError("definition shadows built-in")
        if type(d["wires"])!=int or not 1<=d["wires"]<=500 or not isinstance(d["steps"],list):raise ValidationError("invalid definition shape")
        p=d["parameters"]
        if not isinstance(p,list) or len(p)>64 or any(not isinstance(k,str) or not k.isidentifier() or k.startswith("_") or k in {"pi","e"} for k in p) or len(set(p))!=len(p):raise ValidationError("invalid or duplicate lexical parameters")
    out=CircuitIR(definitions[entry]["wires"]);trace=[];visits=0;emitted=0
    def value(x,scope):
        if type(x) in (int,float):
            if not math.isfinite(x):raise ValidationError("nonfinite parameter")
            return float(x)
        if not isinstance(x,str) or len(x)>512:raise ValidationError("parameter expression must be finite number or bounded text")
        try:return parse_expression(x,scope,allow_new_symbols=False)
        except (ArithmeticError,ValueError,TypeError,RecursionError) as exc:raise ValidationError("bad parameter expression") from exc
    def expand(name,wires,args,stack,path,inverse=False):
        nonlocal visits,emitted
        visits+=1
        if visits>max_visits:raise ResourceLimitExceeded("definition visit budget")
        if name in stack:raise ValidationError("recursive definition: "+" -> ".join((*stack,name)))
        d=definitions[name]
        if len(wires)!=d["wires"] or len(args)!=len(d["parameters"]):raise ValidationError("definition argument or wire arity")
        scope=dict(zip(d["parameters"],args));indices=range(len(d["steps"]))
        if inverse:indices=reversed(indices)
        for j in indices:
            s=d["steps"][j]
            if not isinstance(s,dict) or not {"gate","wires"}<=set(s) or set(s)-{"gate","wires","params","repeat","inverse"}:raise ValidationError("invalid step")
            g=s["gate"];qs=s["wires"];args_=s.get("params",[]);rep=s.get("repeat",1);inv=s.get("inverse",False)
            if not isinstance(g,str) or not isinstance(qs,list) or any(type(q)!=int or not 0<=q<len(wires) for q in qs) or len(qs)!=len(set(qs)) or not isinstance(args_,list) or len(args_)>64 or type(rep)!=int or not 0<=rep<=max_visits or type(inv)!=bool:raise ValidationError("bad step arguments")
            mapped=[wires[q] for q in qs];params=[value(x,scope) for x in args_]
            for r in range(rep):
                visits+=1
                if visits>max_visits:raise ResourceLimitExceeded("expansion visit budget")
                loc=path+[(name,j,rep-1-r if inverse else r)]
                if g in definitions:
                    expand(g,mapped,params,(*stack,name),loc,inv^inverse)
                else:
                    builtin=canonical_name(g)
                    if builtin not in INSTRUCTION_SET:raise ValidationError("non-gate step")
                    temp=CircuitIR(out.n_qubits);temp.append(builtin,mapped,params)
                    if inv^inverse:temp=temp.inverse()
                    emitted+=len(temp)
                    if emitted>max_operations:raise ResourceLimitExceeded("expanded gate limit")
                    for i in temp:
                        _append(out,i);trace.append({"instruction":len(out)-1,"path":loc,"gate":i.name})
                    out.global_phase+=temp.global_phase
    if not isinstance(arguments,(list,tuple)) or any(not isinstance(p,ParameterExpression) and (type(p) not in (int,float) or not math.isfinite(p)) for p in arguments):raise ValidationError("invalid entry arguments")
    expand(entry,list(range(out.n_qubits)),list(arguments),(),[])
    return {"circuit":out,"lineage":trace,"visits":visits,"level":"gate-ir"}

def placed_compile(c,edges,physical_width,*,pinned=None,reserved=(),basis=None,directed=False,verify=True):
    """Exact small interaction placement with restore-on-route layout and
    unchanged classical measurement indices. No gates on reserved wires.
    """
    import numpy as np
    from .compiler_a9 import exact_placement
    c=_copy_validated(c)
    if type(physical_width)!=int or not c.n_qubits<=physical_width<=9:raise ResourceLimitExceeded("physical placement width <=9")
    pins=dict(pinned or {});rs=tuple(reserved)
    if any(type(q)!=int or not 0<=q<physical_width for q in rs) or len(set(rs))!=len(rs) or any(type(k)!=int or type(v)!=int for k,v in pins.items()):raise ValidationError("invalid reserved/pinned wires")
    graph=[];d=np.full((physical_width,physical_width),float(physical_width*physical_width));np.fill_diagonal(d,0)
    for e in edges:
        if not isinstance(e,(tuple,list)) or len(e)!=2 or any(type(q)!=int or not 0<=q<physical_width for q in e) or e[0]==e[1]:raise ValidationError("invalid coupling edge")
        a,b=e
        if a in rs or b in rs:continue
        d[a,b]=d[b,a]=1;graph.append((a,b))
    for k in range(physical_width):d=np.minimum(d,d[:,k,None]+d[None,k,:])
    layout=exact_placement(c,d,pinned=pins,reserved=rs)
    mapping=layout["layout"]
    mapped=CircuitIR(physical_width,c.n_clbits,global_phase=c.global_phase)
    for i in c:mapped.append(i.name,[mapping[q] for q in i.qubits],i.params,condition=i.condition,clbits=i.clbits,matrix=i.matrix,label=i.label)
    target=CompilerTarget(coupling=tuple(graph),basis=None if basis is None else frozenset(basis),name="placed",directed=directed)
    result=compile_circuit(mapped,target=target,optimize=False,verify=verify)
    if any(set(i.qubits)&set(rs) for i in result.circuit):raise ValidationError("reserved wire used")
    return {"circuit":result.circuit,"layout":mapping,"distance_cost":layout["cost"],"identity_cost":sum(w*d[a,b] for (a,b),w in layout["interactions"].items()),"verification":result.verification,"reserved":rs}

def pipeline(c,config,*,target=None):
    """Versioned safe JSON pipeline; explicitly scoped allowed passes.
    Verification uses independent bounded reference at each stage.
    """
    from .compiler_passes import commute_cancel,lower_three,validate_target
    from .compiler_a9 import diagonal_fuse,zx_local
    from .compiler_a12 import optimize_linear
    c=_copy_validated(c)
    if not isinstance(config,dict) or set(config)!={"version","passes","verify","max_operations"} or config["version"]!=1 or type(config["verify"])!=bool or type(config["max_operations"])!=int or not 1<=config["max_operations"]<=100000 or not isinstance(config["passes"],list) or len(config["passes"])>32:raise ValidationError("pipeline configuration")
    allowed={"cancel":commute_cancel,"lower_three":lower_three,"diagonal":diagonal_fuse,"zx_local":zx_local,"linear":optimize_linear}
    trace=[];out=c
    if len(c)>config["max_operations"]:raise ResourceLimitExceeded("pipeline input limit")
    for name in config["passes"]:
        if not isinstance(name,str) or name not in allowed:raise ValidationError("unknown pipeline pass")
        t=time.perf_counter();before=out;out=_copy_validated(allowed[name](before.copy()))
        if len(out)>config["max_operations"]:raise ResourceLimitExceeded("pass output limit")
        verified=False
        if config["verify"]:
            verified=semantic_check(before,out)
            if not verified:raise ValidationError("pipeline semantic mismatch")
        trace.append({"pass":name,"source":digest(before),"output":digest(out),"before":len(before),"after":len(out),"depth":out.depth(),"seconds":time.perf_counter()-t,"verification":verified})
    if target is not None:validate_target(out,target)
    return {"circuit":out,"trace":trace,"config":config.copy()}

def dependency_artifacts(c):
    from .compiler_a13 import dependency_report
    c=_copy_validated(c);r=dependency_report(c);lines=["digraph circuit {"]
    for k,i in enumerate(c):
        lines.append('  n%d [label=%s];'%(k,json.dumps(str(k)+": "+i.name)))
        for p in r["parents"][k]:lines.append(f"  n{p} -> n{k};")
    lines.append("}")
    return {"dot":"\n".join(lines),"graph":{"nodes":[{"id":k,"gate":i.name,"wires":i.qubits,"level":r["levels"][k]} for k,i in enumerate(c)],"edges":[[p,k] for k,ps in enumerate(r["parents"]) for p in ps]}}

def diagram(c,format="svg",*,max_wires=32,max_operations=120):
    """PNG/PDF/SVG schematics use identical lane, operation and role metadata.
    Optional matplotlib dependency is loaded only for diagram rendering.
    """
    from .errors import FeatureNotAvailableError
    from io import BytesIO
    c=_copy_validated(c)
    if format not in ("svg","png","pdf"):raise ValidationError("diagram format")
    if c.n_qubits+c.n_clbits>max_wires or len(c)>max_operations:raise ResourceLimitExceeded("diagram size limit")
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.patches import Rectangle
    except ImportError as exc:raise FeatureNotAvailableError("install sansqrit[diagrams]") from exc
    lanes=c.n_qubits+c.n_clbits
    f=Figure(figsize=(max(3,min(40,.65*(len(c)+2))),max(2,.45*(lanes+2))),dpi=120);FigureCanvasAgg(f)
    ax=f.add_subplot(111);ax.set_xlim(-1,len(c)+.8);ax.set_ylim(lanes-.3,-.8);ax.set_axis_off()
    for j in range(lanes):
        ax.hlines(j,-.45,len(c)+.35,linestyles="--" if j>=c.n_qubits else "-",colors="#475569",linewidth=.7)
        ax.text(-.55,j,"q"+str(j) if j<c.n_qubits else "c"+str(j-c.n_qubits),ha="right",va="center",fontsize=8)
    ops=[]
    for k,i in enumerate(c):
        q=list(i.qubits);bits=[c.n_qubits+b for b in i.clbits];cond=c.n_qubits+i.condition[0] if i.condition else None
        active=q+bits+([cond] if cond is not None else [])
        if active:ax.vlines(k,min(active),max(active),colors="#334155",linewidth=.9)
        for j,wire in enumerate(q):
            role=("control" if j<len(q)-1 else "target") if i.name in {"CNOT","CZ","CY","CH","CRx","CRy","CRz","CP","MCX","MCZ","Toffoli","C3X","C4X"} else "gate"
            if role=="control":ax.plot(k,wire,"o",color="#0369a1",markersize=4)
            else:
                ax.add_patch(Rectangle((k-.31,wire-.26),.62,.52,facecolor="#e0f2fe",edgecolor="#0369a1",linewidth=.7))
                ax.text(k,wire,i.name,fontsize=6,ha="center",va="center")
        for b in bits:ax.text(k,b-.15,"M",fontsize=7,ha="center")
        if cond is not None:ax.text(k,cond-.15,"="+str(i.condition[1]),fontsize=7,ha="center")
        ops.append({"index":k,"name":i.name,"wires":q,"clbits":list(i.clbits),"condition":i.condition})
    f.tight_layout(pad=.5);b=BytesIO();f.savefig(b,format=format,dpi=150);f.clear()
    return {"bytes":b.getvalue(),"format":format,"operations":ops,"lanes":lanes,"scope":"schematic; parameters and exact semantics retained in original SQIR, not executable image"}

def main(argv=None):
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description="Compile a bounded SQIR using safe declarative pass configuration")
    parser.add_argument("source");parser.add_argument("config");parser.add_argument("output");parser.add_argument("--trace")
    args=parser.parse_args(argv)
    def read(path):
        with open(path,"rb") as f:data=f.read((2<<20)+1)
        if len(data)>2<<20:raise ResourceLimitExceeded("CLI input limit")
        return data.decode()
    result=pipeline(CircuitIR.from_json(read(args.source)),json.loads(read(args.config)))
    with open(args.output,"x",encoding="utf-8") as f:f.write(result["circuit"].to_json(indent=2))
    if args.trace:
        with open(args.trace,"x",encoding="utf-8") as f:json.dump(result["trace"],f,indent=2)
    return 0

if __name__=="__main__":raise SystemExit(main())
