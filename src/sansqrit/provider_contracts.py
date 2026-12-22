"""Provider-neutral explicit capability manifests and bounded preflight; no remote submission."""
from dataclasses import dataclass,asdict
from hashlib import sha256
import json,math
from .errors import ValidationError,FeatureNotAvailableError,ResourceLimitExceeded
from .quantum.circuit_ir import INSTRUCTION_SET
@dataclass(frozen=True)
class ProviderCapability:
    name:str
    version:str
    max_qubits:int
    max_operations:int
    max_shots:int
    gates:tuple[str,...]
    dynamic:bool=False
    symbolic:bool=False
    unitary:bool=False
    local:bool=True
    max_gate_wires:int=10
    def __post_init__(self):
        if not self.name or not self.version or any(type(x)!=int or x<1 for x in (self.max_qubits,self.max_operations,self.max_shots,self.max_gate_wires)) or len(set(self.gates))!=len(self.gates) or set(self.gates)-set(INSTRUCTION_SET):raise ValidationError("invalid provider capability")
    def snapshot(self):
        p=asdict(self);p["digest"]=sha256(json.dumps(p,sort_keys=True,separators=(",",":")).encode()).hexdigest();return p
    def validate(self,c,*,shots):
        if c.n_qubits>self.max_qubits or len(c)>self.max_operations or type(shots)!=int or not 1<=shots<=self.max_shots:raise ResourceLimitExceeded("provider resource envelope exceeded")
        if not self.symbolic and not c.is_bound():raise FeatureNotAvailableError("provider requires bound parameters")
        if not self.dynamic and (c.has_mid_circuit_measurement() or any(i.condition is not None or i.name=="reset" for i in c)):raise FeatureNotAvailableError("provider dynamic circuit unsupported")
        for i in c:
            if i.is_gate and len(i.qubits)>self.max_gate_wires:raise ResourceLimitExceeded("local gate width exceeds capability")
            if i.name=="unitary":
                if not self.unitary:raise FeatureNotAvailableError("provider unsupported custom unitary")
            elif i.is_gate and i.name not in self.gates:raise FeatureNotAvailableError(f"provider unsupported gate {i.name}")
        return {"provider":self.name,"manifest":self.snapshot(),"qubits":c.n_qubits,"operations":len(c),"shots":shots}
def local_capabilities():
    # Conservative explicit capabilities of bounded paths, not remote provider promises.
    return [ProviderCapability("statevector-reference","1",20,100000,100000,tuple(INSTRUCTION_SET),True,False,True),
            ProviderCapability("weighted-dd","1",500,10000,100000,tuple(INSTRUCTION_SET),False,False,True,True,5)]
