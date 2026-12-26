"""Fail-closed approval gate for data-only signed circuit extensions."""
from __future__ import annotations
import hashlib
from .errors import SecurityError,ValidationError,ResourceLimitExceeded
from .enterprise_tools import verify_manifest
from .compiler_a11 import InstructionRegistry
from .quantum.circuit_ir import CircuitIR

class CircuitExtensionPolicy:
    """No Python plugin loading. Caller explicitly approves digest and authenticates artifact.
    This is NOT a sandbox for existing arbitrary Python plugins or general .sq scripts.
    """
    def __init__(self,approved,*,max_bytes=1<<20):
        self.approved=dict(approved);self.max_bytes=max_bytes
        if type(max_bytes)!=int or not 1<=max_bytes<=16<<20:raise ValidationError("invalid extension size bound")
        if any(not isinstance(k,str) or not isinstance(v,str) or len(v)!=64 or set(v)-set("0123456789abcdef") for k,v in self.approved.items()):raise ValidationError("invalid approved digest")
    def load(self,name,artifact,manifest,key,registry):
        if not isinstance(artifact,bytes) or len(artifact)>self.max_bytes:raise ResourceLimitExceeded("extension byte limit")
        if not isinstance(registry,InstructionRegistry):raise ValidationError("expected circuit instruction registry")
        if self.approved.get(name)!=hashlib.sha256(artifact).hexdigest():raise SecurityError("extension not on approved digest list")
        if not verify_manifest(manifest,artifact,key) or manifest["payload"]["name"]!=name:raise SecurityError("extension authentication failed")
        try:c=CircuitIR.from_json(artifact.decode())
        except (ValueError,TypeError,KeyError,UnicodeError) as exc:raise ValidationError("extension must contain a typed SQIR circuit") from exc
        registry.register(name,c)
        return {"name":name,"sha256":self.approved[name],"kind":"data-only circuit definition","executed_host_code":False}
