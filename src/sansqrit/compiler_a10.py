"""Replayable compiler artifacts, immutable analysis snapshots, and verified fixed-point loops."""
from hashlib import sha256
from dataclasses import dataclass
import json,math
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .compiler_passes import CompilerPass,PassManager
from .compiler_a9 import exact_placement,timing_report
from .compiler_a7 import equivalent_instrument
from .compiler import equivalent,export_circuit,decompile

def digest(c):return sha256(c.to_json(sort_keys=True).encode()).hexdigest()
def analysis(c):
    return {"fingerprint":digest(c),"depth":c.depth(),"gate_count":len(c),"width":c.n_qubits,"two_wire_edges":sorted({tuple(sorted(i.qubits)) for i in c if len(i.qubits)==2})}

def replayable_passes(c,passes,*,callback=None,max_operations=100000):
    """Store exact SQIR inputs/outputs for replay; callbacks receive copies."""
    current=c.copy();records=[]
    for p in passes:
        before=current.to_json(sort_keys=True);pre=analysis(current)
        current,trace=PassManager([p],max_operations=max_operations).run(current)
        after=current.to_json(sort_keys=True);record={"pass":p.name,"input":before,"output":after,"before":pre,"after":analysis(current),"metrics":trace[0]}
        records.append(record)
        if callback:callback(json.loads(json.dumps(record)))
    return current,records
def replay(record,p):
    if p.name!=record["pass"]:raise ValidationError("wrong compiler pass")
    original=CircuitIR.from_json(record["input"])
    if digest(original)!=record["before"]["fingerprint"]:raise ValidationError("input artifact checksum mismatch")
    out,_=PassManager([p]).run(original)
    if digest(out)!=record["after"]["fingerprint"]:raise ValidationError("pass replay mismatch")
    return out
def fixed_point(c,transform,*,max_rounds=16,max_operations=100000):
    if not 1<=max_rounds<=100:raise ValidationError("invalid iteration bound")
    current=c.copy();seen={digest(current)};trace=[]
    for k in range(max_rounds):
        out,_=PassManager([CompilerPass("iteration",transform)],max_operations=max_operations).run(current)
        old,new=digest(current),digest(out);trace.append({"round":k+1,"input":old,"output":new})
        if old==new:return out,{"status":"fixed_point","trace":trace}
        if new in seen:return current,{"status":"cycle","trace":trace}
        seen.add(new);current=out
    return current,{"status":"iteration_limit","trace":trace}

def semantic_check(a,b):
    if not a.is_bound() or not b.is_bound():raise ValidationError("bind circuits before checking")
    if a.n_qubits!=b.n_qubits or a.n_clbits!=b.n_clbits:return False
    if any(i.name in ("measure","reset") or i.condition is not None for c in (a,b) for i in c):
        return equivalent_instrument(a,b)
    if a.n_qubits>8:raise ResourceLimitExceeded("exact verification <=8 wires")
    return equivalent(a,b,up_to_global_phase=False,max_qubits=8)

def export_manifest(c,formats=("sqir","qasm2","qasm3")):
    from .errors import FeatureNotAvailableError
    out={"schema":"sansqrit.export-manifest/1","source_digest":digest(c),"artifacts":[]}
    for fmt in formats:
        try:
            payload=export_circuit(c,fmt)
            if not isinstance(payload,str):raise ValidationError("text export expected")
            try:
                other=decompile(payload);checked=semantic_check(c,other)
                status="verified" if checked else "failed"
            except (ValidationError,ResourceLimitExceeded,FeatureNotAvailableError):
                status="unverified"
            out["artifacts"].append({"format":fmt,"payload":payload,"sha256":sha256(payload.encode()).hexdigest(),"status":status,"executable":status=="verified"})
        except (ValidationError,ResourceLimitExceeded,FeatureNotAvailableError) as e:out["artifacts"].append({"format":fmt,"status":"rejected","executable":False,"reason":str(e)})
    return out
def verify_manifest(manifest):
    if manifest.get("schema")!="sansqrit.export-manifest/1":raise ValidationError("manifest schema mismatch")
    for row in manifest["artifacts"]:
        if "payload" in row and sha256(row["payload"].encode()).hexdigest()!=row["sha256"]:raise ValidationError("artifact checksum mismatch")
        if row["executable"] and row["status"]!="verified":raise ValidationError("unverified artifact marked executable")
    return True
def placement_report(c,distances,**kwargs):
    r=exact_placement(c,distances,**kwargs);r["forward"]={q:p for q,p in enumerate(r["layout"])};r["reverse"]={p:q for q,p in r["forward"].items()};r["method"]="bounded exhaustive injective placement";r["certificate"]="optimal over all feasible injective layouts within the <=9 physical wire bound";return r
def strict_schedule(c,durations,*,tick=1.0,measurement_latency=None,reset_latency=None,conflicts=(),unit="ns"):
    if unit not in ("ns","us","ms","s"):raise ValidationError("unsupported time unit")
    for i in c:
        if i.name=="barrier":continue
        if i.name=="measure":
            if measurement_latency is None:raise ValidationError("missing measurement duration")
        elif i.name=="reset":
            if reset_latency is None:raise ValidationError("missing reset duration")
        elif i.name not in durations:raise ValidationError("missing gate duration: "+i.name)
    r=timing_report(c,durations,tick=tick,measurement_latency=measurement_latency or 0,reset_latency=reset_latency or 0,conflicts=conflicts);r["unit"]=unit;r["tick"]=tick
    return r
