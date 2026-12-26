"""Offline dependency inventory, artifact hashing and declared dependency review."""
from __future__ import annotations
import hashlib,importlib.metadata as md,json
from pathlib import Path
from .errors import ValidationError,ResourceLimitExceeded

def dependency_inventory(names=("numpy","scipy"),*,max_packages=128):
    """Inventory explicit installed package metadata without importing packages.
    Does not infer legal redistribution approval from metadata alone.
    """
    names=tuple(names)
    if not names or len(names)>max_packages or len(set(names))!=len(names):raise ValidationError("invalid package inventory set")
    result=[]
    for name in names:
        if not isinstance(name,str) or not name:raise ValidationError("invalid package name")
        try:d=md.distribution(name)
        except md.PackageNotFoundError:
            result.append({"name":name,"installed":False,"license_review":"missing distribution"});continue
        m=d.metadata;license_expr=m.get("License-Expression");license_text=m.get("License")
        result.append({"name":m.get("Name",name),"version":d.version,"installed":True,"license_expression":license_expr,"license_metadata":None if license_text is None else license_text[:4096],"license_classifiers":[x for x in m.get_all("Classifier",[]) if x.startswith("License ::")],"requires_dist":d.requires or [],"license_review":"manual review required"})
    return {"schema":"sansqrit.dependency-inventory/1","packages":result,"scope":"declared installed metadata; not a transitive SBOM or vulnerability/legal clearance"}

def artifact_manifest(paths,*,max_file_bytes=1<<30):
    records=[];seen=set()
    for path in paths:
        p=Path(path)
        if not p.is_file() or p.name in seen:raise ValidationError("missing or duplicate artifact name")
        stat=p.stat()
        if stat.st_size>max_file_bytes:raise ResourceLimitExceeded("artifact byte budget")
        h=hashlib.sha256();n=0
        with p.open("rb") as f:
            while chunk:=f.read(1<<20):
                n+=len(chunk)
                if n>max_file_bytes:raise ResourceLimitExceeded("artifact byte budget")
                h.update(chunk)
        after=p.stat()
        if n!=stat.st_size or (stat.st_mtime_ns,stat.st_size,stat.st_ino)!=(after.st_mtime_ns,after.st_size,after.st_ino):raise ValidationError("artifact changed while hashing")
        seen.add(p.name);records.append({"filename":p.name,"bytes":n,"sha256":h.hexdigest()})
    return {"schema":"sansqrit.artifacts/1","artifacts":records}

def check_artifacts(manifest,paths):
    return artifact_manifest(paths)==manifest
