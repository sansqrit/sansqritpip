"""Restricted local circuit execution and signed data-only extension lifecycle."""
from __future__ import annotations
from hashlib import sha256
from .errors import ValidationError,ResourceLimitExceeded,SecurityError
from .compiler_a11 import parse_sq,InstructionRegistry
from .security_a11 import CircuitExtensionPolicy
from .emulator import Emulator
from .backend_a12 import preflight
from .quantum.circuit_ir import CircuitIR

def run_restricted(source,*,shots=128,seed=0,max_qubits=10,max_operations=512,max_bytes=65536,max_work=20_000_000):
    """Only the static AST-interpreted .sq circuit subset; no general .sq runtime,
    imports, Python callbacks, files, networking, credentials or external providers.
    Limits cover estimated dense arithmetic, AST/source, width and shots, not OS isolation.
    """
    if any(type(v)!=int or v<1 for v in (max_qubits,max_operations,max_bytes,max_work,shots)) or max_qubits>12 or max_operations>4096 or max_bytes>1<<20 or shots>4096 or type(seed)!=int or seed<0:raise ValidationError("invalid restricted limits")
    c=parse_sq(source,max_bytes=max_bytes,max_qubits=max_qubits,max_operations=max_operations)
    if not c.is_bound():raise ValidationError("restricted runner requires bound circuit")
    work=(1<<c.n_qubits)*max(1,len(c))*shots*max([1]+[1<<len(i.qubits) for i in c if i.is_gate])
    if work>max_work:raise ResourceLimitExceeded("restricted dense work budget")
    em=Emulator(max_qubits=max_qubits,max_operations=max_operations,max_shots=4096,max_dense_bytes=16<<20)
    p=preflight(em,c,backend="dense",shots=shots)
    r=em.run(c,backend="dense",shots=shots,seed=seed)
    return {"counts":r.counts,"preflight":p,"estimated_work":work,"scope":"static restricted circuit AST execution; not arbitrary Python sandbox"}

class ApprovedExtensions:
    """Install/uninstall authenticated local SQIR artifacts with pinned digests.
    No entry-point auto-loading or host code evaluation. Trust and key provisioning
    are the caller's responsibility. Registry rebuild makes removal atomic.
    """
    def __init__(self,approved,*,max_plugins=32,max_bytes=1<<20):
        if type(max_plugins)!=int or not 1<=max_plugins<=128:raise ValidationError("extension count limit")
        self.policy=CircuitExtensionPolicy(approved,max_bytes=max_bytes)
        self.max_plugins=max_plugins;self.registry=InstructionRegistry();self._records={}
    def install(self,name,version,artifact,manifest,key):
        if name in self._records or len(self._records)>=self.max_plugins:raise ValidationError("duplicate or maximum extensions")
        if not isinstance(version,str) or not 1<=len(version)<=64 or not isinstance(manifest,dict) or not isinstance(manifest.get("payload"),dict) or manifest["payload"].get("version")!=version:raise SecurityError("version pin mismatch")
        info=self.policy.load(name,artifact,manifest,key,self.registry)
        self._records[name]=(version,artifact,dict(info))
        return {**info,"version":version}
    def uninstall(self,name):
        if name not in self._records:raise KeyError(name)
        registry=InstructionRegistry()
        for k,(_,raw,_) in self._records.items():
            if k!=name:registry.register(k,CircuitIR.from_json(raw.decode()))
        self.registry=registry;del self._records[name]
    def list(self):
        return [{**info,"version":version} for version,_,info in self._records.values()]
    def append(self,c,name,wires,params=(),*,inverse=False):
        if name not in self._records:raise SecurityError("extension not installed")
        return self.registry.append(c,name,wires,params,inverse=inverse)
