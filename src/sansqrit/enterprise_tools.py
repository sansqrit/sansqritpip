"""Explicit local connector registry, readiness checklist and signed manifests."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,hmac,json,math
from pathlib import Path
from .errors import ValidationError,ResourceLimitExceeded

class ConnectorRegistry:
    def __init__(self):
        self._loaders={}
    def register(self,name,loader,*,description=""):
        if not isinstance(name,str) or not name or name in self._loaders or not callable(loader):raise ValidationError("invalid/duplicate connector")
        self._loaders[name]=(loader,description)
    def manifest(self):return [{"name":k,"description":v[1]} for k,v in sorted(self._loaders.items())]
    def open(self,name,*args,**kwargs):
        if name not in self._loaders:raise ValidationError("unknown connector")
        return self._loaders[name][0](*args,**kwargs)
    @classmethod
    def local(cls):
        from .data_io import load_table
        from .data_flows import sqlite_batches
        r=cls();r.register("table",load_table,description="local table formats with installed extras")
        r.register("sqlite",sqlite_batches,description="read-only snapshot batches")
        return r

def readiness(brief):
    """Minimum pilot readiness checklist, not approval or domain certification."""
    required=("objective","decision_variables","constraints","data_owner","baseline","success_metric","budget","human_approver")
    missing=[k for k in required if k not in brief or brief[k] is None or (isinstance(brief[k],(str,list,dict)) and not brief[k])]
    budget=brief.get("budget")
    if budget is not None and (type(budget) not in (int,float) or not math.isfinite(budget) or budget<0):missing.append("valid nonnegative budget")
    return {"ready":not missing,"missing":missing,"required":required}

def _canonical(m):return json.dumps(m,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def signed_manifest(name,version,artifact,key):
    """HMAC-SHA256 integrity/authentication with caller-provided shared secret.
    Not an asymmetric signature, identity provider or plugin sandbox.
    """
    if not isinstance(key,bytes) or len(key)<32 or not name or not version or not isinstance(artifact,bytes):raise ValidationError("manifest requires name, version, bytes and >=32-byte secret")
    payload={"schema":"sansqrit.plugin/1","name":name,"version":version,"sha256":hashlib.sha256(artifact).hexdigest(),"size":len(artifact)}
    return {"payload":payload,"hmac_sha256":hmac.new(key,_canonical(payload),hashlib.sha256).hexdigest()}

def verify_manifest(record,artifact,key):
    if not isinstance(key,bytes) or len(key)<32 or not isinstance(artifact,bytes):raise ValidationError("invalid verification key/artifact")
    try:
        p=record["payload"];sig=record["hmac_sha256"]
        if p["schema"]!="sansqrit.plugin/1" or not isinstance(sig,str):return False
        expected=hmac.new(key,_canonical(p),hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig,expected) and p["size"]==len(artifact) and hmac.compare_digest(p["sha256"],hashlib.sha256(artifact).hexdigest())
    except (TypeError,KeyError,ValueError):return False

def stable_file_snapshot(path,*,max_bytes=64<<20):
    p=Path(path)
    before=p.stat()
    if before.st_size>max_bytes or not p.is_file():raise ResourceLimitExceeded("file snapshot limit")
    with p.open("rb") as f:data=f.read(max_bytes+1)
    after=p.stat()
    if len(data)>max_bytes:raise ResourceLimitExceeded("snapshot byte limit")
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino) or len(data)!=after.st_size:raise ValidationError("file changed during snapshot")
    return {"data":data,"sha256":hashlib.sha256(data).hexdigest(),"size":len(data)}

def discover_connectors():
    """Discover installed connector declarations without importing drivers or
    invoking third-party entry points. Installation is not execution approval."""
    from importlib import metadata
    installed={d.metadata.get("Name","").lower().replace("_","-"):d.version for d in metadata.distributions()}
    builtin=[("csv",None),("json",None),("sqlite",None),("excel","openpyxl"),("parquet","pyarrow"),("arrow","pyarrow")]
    rows=[{"id":name,"dependency":dep,"installed":dep is None or dep in installed,"version":installed.get(dep),"kind":"builtin"} for name,dep in builtin]
    seen={r["id"] for r in rows}
    for ep in metadata.entry_points(group="sansqrit.connectors"):
        dist=ep.dist
        rows.append({"id":ep.name,"kind":"unapproved_entrypoint","installed":True,"target":ep.value,"distribution":None if dist is None else dist.metadata.get("Name"),"version":None if dist is None else dist.version,"collision":ep.name in seen})
        seen.add(ep.name)
    return rows
