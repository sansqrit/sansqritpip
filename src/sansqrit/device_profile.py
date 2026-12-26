"""Versioned device manifests with synthetic or dated measured calibration."""
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import math, json
from .errors import ValidationError
from .compiler import CompilerTarget,compile_circuit
from .compiler_passes import schedule

@dataclass(frozen=True)
class DeviceProfile:
    name:str
    qubits:int
    basis:tuple[str,...]
    coupling:tuple[tuple[int,int],...]
    durations_seconds:dict[str,float]
    t1_seconds:tuple[float,...]
    t2_seconds:tuple[float,...]
    gate_errors:dict[str,float]=field(default_factory=dict)
    synthetic:bool=True
    calibrated_at:str|None=None
    directed:bool=False
    def __post_init__(self):
        from .quantum.circuit_ir import canonical_name,INSTRUCTION_SET
        if not self.name or type(self.qubits)!=int or not 1<=self.qubits<=500 or not self.basis or len(set(self.basis))!=len(self.basis) or any(g not in INSTRUCTION_SET for g in self.basis):raise ValidationError("invalid device identity or basis")
        if any(len(e)!=2 or e[0]==e[1] or any(type(q)!=int or not 0<=q<self.qubits for q in e) for e in self.coupling):raise ValidationError("invalid device coupling")
        if set(self.basis)-set(self.durations_seconds) or any(not math.isfinite(x) or x<=0 for x in self.durations_seconds.values()):raise ValidationError("invalid duration in seconds")
        if len(self.t1_seconds)!=self.qubits or len(self.t2_seconds)!=self.qubits or any(not math.isfinite(x) or x<=0 for x in (*self.t1_seconds,*self.t2_seconds)) or any(b>2*a for a,b in zip(self.t1_seconds,self.t2_seconds)):raise ValidationError("require 0<T2<=2*T1")
        if set(self.gate_errors)-set(self.basis) or any(not math.isfinite(x) or not 0<=x<=1 for x in self.gate_errors.values()):raise ValidationError("invalid error probabilities")
        if not self.synthetic and not self.calibrated_at:raise ValidationError("measured profile requires calibration timestamp")
        if self.calibrated_at:
            try:
                t=datetime.fromisoformat(self.calibrated_at.replace('Z','+00:00'))
                if t.tzinfo is None:raise ValueError()
            except (ValueError,AttributeError) as e:raise ValidationError("timestamp must be timezone-aware ISO 8601") from e
    def check_age(self,*,now,max_age_seconds):
        if self.synthetic:raise ValidationError("synthetic profile has no measured calibration")
        t=datetime.fromisoformat(self.calibrated_at.replace('Z','+00:00'))
        if now.tzinfo is None or not math.isfinite(max_age_seconds) or max_age_seconds<0 or not 0<=(now-t).total_seconds()<=max_age_seconds:raise ValidationError("calibration stale or future-dated")
    def to_json(self):
        return json.dumps({"schema":"sansqrit.device/1",**asdict(self)},sort_keys=True,allow_nan=False)
    @classmethod
    def from_json(cls,text):
        try:
            d=json.loads(text)
            if d.pop("schema")!="sansqrit.device/1":raise ValueError()
            for k in ("basis","t1_seconds","t2_seconds"):d[k]=tuple(d[k])
            d["coupling"]=tuple(tuple(e) for e in d["coupling"])
            return cls(**d)
        except (TypeError,ValueError,KeyError) as e:raise ValidationError("invalid device profile") from e
    def compile(self,c,**kwargs):
        if c.n_qubits>self.qubits:raise ValidationError("circuit wider than device")
        # No layout assignment; compile on first n physical wires only.
        edges=tuple((a,b) for a,b in self.coupling if max(a,b)<c.n_qubits)
        return compile_circuit(c,target=CompilerTarget(edges,frozenset(self.basis),self.name,self.directed),**kwargs)
    def timing(self,artifact):
        return schedule(artifact.circuit,self.durations_seconds)

def thermal_relaxation(t,t1,t2):
    """Kraus model: zero-temperature amplitude damping plus pure dephasing."""
    from .quantum.information import amplitude_damping
    import numpy as np
    if not all(math.isfinite(x) for x in (t,t1,t2)) or t<0 or not 0<t2<=2*t1:raise ValidationError("invalid relaxation constants")
    a=amplitude_damping(-math.expm1(-t/t1));coherence=math.exp(-t*(1/t2-1/(2*t1)));p=(1-coherence)/2
    return [b@k for b in (np.sqrt(1-p)*np.eye(2),np.sqrt(p)*np.diag([1,-1])) for k in a]
