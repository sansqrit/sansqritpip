"""Strict portable graph intake and built-in data adapter discovery."""
from __future__ import annotations
from importlib.util import find_spec
from .errors import ValidationError, ResourceLimitExceeded

def parse_dimacs_edges(text,*,max_vertices=100000,max_edges=1000000):
    """Read undirected DIMACS edge format (p edge N M, e U V).
    Reject loops, duplicates, count mismatch, weighted/unknown records.
    """
    if not isinstance(text,str) or len(text.encode())>64<<20:raise ResourceLimitExceeded("graph input budget")
    n=m=None;edges=set()
    for line in text.splitlines():
        f=line.split()
        if not f or f[0]=="c":continue
        if f[0]=="p":
            if n is not None or len(f)!=4 or f[1]!="edge":raise ValidationError("invalid DIMACS header")
            try:n,m=map(int,f[2:])
            except ValueError:raise ValidationError("invalid graph sizes") from None
            if not 1<=n<=max_vertices or not 0<=m<=max_edges:raise ResourceLimitExceeded("declared graph size")
        elif f[0]=="e" and n is not None and len(f)==3:
            try:a,b=map(int,f[1:])
            except ValueError:raise ValidationError("invalid graph edge") from None
            if not 1<=a<=n or not 1<=b<=n or a==b:raise ValidationError("invalid edge endpoints")
            e=tuple(sorted((a-1,b-1)))
            if e in edges:raise ValidationError("duplicate edge")
            if len(edges)>=m:raise ValidationError("excess edge records")
            edges.add(e)
        else:raise ValidationError("unsupported graph record")
    if n is None or len(edges)!=m:raise ValidationError("missing header or edge count mismatch")
    return {"vertices":n,"edges":sorted(edges),"index_base":0,"format":"DIMACS edge (unweighted undirected)"}

def connector_manifest():
    specs=[("csv",None,True),("xlsx","openpyxl",True),("parquet","pyarrow",True),("sqlite",None,True),("dimacs",None,True),("arrow","pyarrow",False)]
    return [{"name":name,"dependency":dep,"dependency_present":dep is None or find_spec(dep) is not None,"implemented_read":implemented,"scope":"local read; no remote credentials or arbitrary plugins"} for name,dep,implemented in specs]

def read_connector(name,source,**kwargs):
    """Dispatch only built-in local readers; no URL/network resolution."""
    from pathlib import Path
    if not isinstance(source,(str,Path)):raise ValidationError("local path required")
    path=Path(source)
    if not path.is_file():raise ValidationError("local file not found")
    if name=="dimacs":
        if path.stat().st_size>64<<20:raise ResourceLimitExceeded("graph file budget")
        return parse_dimacs_edges(path.read_text(encoding="utf-8"),**kwargs)
    if name=="sqlite":
        from .data_flows import sqlite_batches
        return sqlite_batches(path,**kwargs)
    suffix={"csv":".csv","xlsx":".xlsx","parquet":".parquet"}
    if name not in suffix or path.suffix.lower()!=suffix[name]:raise ValidationError("unknown connector or extension mismatch")
    from .data_io import load_table
    return load_table(path,**kwargs)
