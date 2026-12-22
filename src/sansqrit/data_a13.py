"""Strict bounded local graph and molecular interchange adapters."""
from __future__ import annotations
import math
from .errors import ValidationError,ResourceLimitExceeded

def parse_tsplib(text,*,max_nodes=2000):
    """TSPLIB EXPLICIT FULL_MATRIX TSP/ATSP subset. No dropped constraints."""
    if not isinstance(text,str) or len(text.encode())>64<<20:raise ResourceLimitExceeded("input size")
    fields={};data=[];section=False;ended=False
    for line in text.splitlines():
        line=line.strip()
        if not line:continue
        if ended:raise ValidationError("trailing TSPLIB data")
        if line=="EOF":ended=True;continue
        if line=="EDGE_WEIGHT_SECTION" and not section:section=True;continue
        if not section:
            k,sep,v=line.partition(":")
            k=k.strip()
            if not sep or k not in ("NAME","TYPE","COMMENT","DIMENSION","EDGE_WEIGHT_TYPE","EDGE_WEIGHT_FORMAT") or k in fields:raise ValidationError("unsupported or duplicate TSPLIB header")
            fields[k]=v.strip()
        else:
            try:data.extend(float(x) for x in line.split())
            except ValueError:raise ValidationError("invalid distance data") from None
            if len(data)>max_nodes*max_nodes:raise ResourceLimitExceeded("distance matrix budget")
    try:n=int(fields["DIMENSION"])
    except (ValueError,KeyError):raise ValidationError("missing dimension") from None
    if not 2<=n<=max_nodes:raise ResourceLimitExceeded("node limit")
    if not ended or fields.get("TYPE") not in ("TSP","ATSP") or fields.get("EDGE_WEIGHT_TYPE")!="EXPLICIT" or fields.get("EDGE_WEIGHT_FORMAT")!="FULL_MATRIX" or len(data)!=n*n or any(not math.isfinite(x) or x<0 for x in data):raise ValidationError("unsupported or malformed explicit TSPLIB matrix")
    d=[data[i*n:(i+1)*n] for i in range(n)]
    if any(d[i][i]!=0 for i in range(n)) or fields["TYPE"]=="TSP" and any(d[i][j]!=d[j][i] for i in range(n) for j in range(i)):raise ValidationError("invalid diagonal or asymmetric TSP")
    return {"name":fields.get("NAME",""),"type":fields["TYPE"],"distance_matrix":d,"units":"unspecified TSPLIB distance units"}

def parse_sdf_v2000(text,*,max_atoms=500,max_bonds=1000):
    """Single neutral V2000 record: coordinates, elements and bond orders only.
    Reject stereochemical, charge, isotope, property and multi-record extensions.
    """
    if not isinstance(text,str) or len(text.encode())>4<<20:raise ResourceLimitExceeded("molecule input size")
    lines=text.splitlines()
    if len(lines)<6 or "V2000" not in lines[3]:raise ValidationError("V2000 record required")
    try:n=int(lines[3][:3]);m=int(lines[3][3:6])
    except ValueError:raise ValidationError("invalid counts line") from None
    if not 1<=n<=max_atoms or not 0<=m<=max_bonds:raise ResourceLimitExceeded("molecule size")
    if len(lines)<5+n+m or lines[4+n+m].strip()!="M  END" or any(x.strip() not in ("","$$$$") for x in lines[5+n+m:]) or sum(x.strip()=="$$$$" for x in lines[5+n+m:])>1:raise ValidationError("unsupported SDF extensions")
    import re
    atoms=[];bonds=[];seen=set()
    for line in lines[4:4+n]:
        f=line.split()
        if len(f)!=16 or not re.fullmatch(r"[A-Z][a-z]?",f[3]):raise ValidationError("invalid V2000 atom")
        try:xyz=[float(x) for x in f[:3]];flags=[int(x) for x in f[4:]]
        except ValueError:raise ValidationError("invalid atom fields") from None
        if any(not math.isfinite(x) for x in xyz) or any(flags):raise ValidationError("unsupported atom flags")
        atoms.append({"element":f[3],"xyz":xyz})
    for line in lines[4+n:4+n+m]:
        try:a,b,order,*flags=map(int,line.split())
        except ValueError:raise ValidationError("invalid bond fields") from None
        key=tuple(sorted((a,b)))
        if not 1<=a<=n or not 1<=b<=n or a==b or key in seen or order not in (1,2,3,4) or any(flags):raise ValidationError("unsupported bond or duplicate")
        seen.add(key);bonds.append({"a":a-1,"b":b-1,"order":order})
    return {"name":lines[0],"atoms":atoms,"bonds":bonds,"coordinate_units":"angstrom","scope":"geometry/bonds only, not quantum chemistry integrals"}
