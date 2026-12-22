"""Durable exact block interning and bounded reusable local transition formulas.

Keys contain canonical little-endian complex128 bytes, shape and format version.
Logical register width is independent of local matrix width. No full-register
array is generated; sparse support may nevertheless grow exponentially.
"""
from __future__ import annotations
from contextlib import closing
import hashlib, json, sqlite3, struct, time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded

def _positive(n,name):
    if type(n)!=int or n<1:raise ValidationError("positive "+name+" required")
    return n

def canonical_block(matrix,limit=65536):
    a=np.asarray(matrix)
    if a.ndim!=2 or min(a.shape)<1 or a.size>limit:raise ResourceLimitExceeded("block size")
    a=np.asarray(a,dtype="<c16",order="C")
    if not np.isfinite(a).all():raise ValidationError("nonfinite matrix")
    return a.shape,a.tobytes()

def _key(shape,raw):
    return hashlib.sha256(b"SQ-block-v1\0"+struct.pack("<QQ",*shape)+raw).hexdigest()

class BlockStore:
    """Bounded local SQLite CAS with atomic deduplication and LRU eviction.
    Storage budget covers logical payload bytes, not SQLite filesystem overhead.
    Hashes detect accidental corruption; not an authentication mechanism.
    """
    def __init__(self,path,*,max_entries=512,max_bytes=64<<20,max_block_entries=65536):
        self.path=str(path)
        self.max_entries=_positive(max_entries,"entry limit")
        self.max_bytes=_positive(max_bytes,"byte limit")
        self.max_block_entries=min(_positive(max_block_entries,"block limit"),self.max_bytes//16)
        if not self.max_block_entries:raise ValidationError("byte limit smaller than one element")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS sq_blocks_v1 (digest TEXT PRIMARY KEY, rows INTEGER NOT NULL, cols INTEGER NOT NULL, raw BLOB NOT NULL, touched INTEGER NOT NULL)")
        self.hits=self.misses=self.evictions=0
    def _read(self,db,key):
        limit=16*self.max_block_entries
        row=db.execute("SELECT rows,cols,length(raw),CASE WHEN length(raw)<=? THEN raw END FROM sq_blocks_v1 WHERE digest=?",(limit,key)).fetchone()
        if row is None:return None
        m,n,size,raw=row
        if type(m)!=int or type(n)!=int or not 1<=m*n<=self.max_block_entries or min(m,n)<1 or raw is None or size!=16*m*n or _key((m,n),raw)!=key:raise ValidationError("block integrity failure")
        a=np.frombuffer(raw,dtype="<c16").reshape(m,n)
        if not np.isfinite(a).all():raise ValidationError("nonfinite stored block")
        return a
    def intern(self,matrix):
        shape,raw=canonical_block(matrix,self.max_block_entries);key=_key(shape,raw)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            a=self._read(db,key)
            if a is not None:
                if a.tobytes()!=raw:raise ValidationError("digest collision")
                self.hits+=1
                db.execute("UPDATE sq_blocks_v1 SET touched=? WHERE digest=?",(time.time_ns(),key))
                return key,a
            self.misses+=1
            count,total=db.execute("SELECT count(*),coalesce(sum(length(raw)),0) FROM sq_blocks_v1").fetchone()
            while count>=self.max_entries or total+len(raw)>self.max_bytes:
                old,size=db.execute("SELECT digest,length(raw) FROM sq_blocks_v1 ORDER BY touched,digest LIMIT 1").fetchone()
                db.execute("DELETE FROM sq_blocks_v1 WHERE digest=?",(old,));count-=1;total-=size;self.evictions+=1
            db.execute("INSERT INTO sq_blocks_v1 VALUES (?,?,?,?,?)",(key,*shape,raw,time.time_ns()))
        return key,np.frombuffer(raw,dtype="<c16").reshape(shape)
    def get(self,key):
        if not isinstance(key,str) or len(key)!=64 or any(c not in "0123456789abcdef" for c in key):raise ValidationError("invalid digest")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE");a=self._read(db,key)
            if a is None:self.misses+=1;raise KeyError(key)
            self.hits+=1;db.execute("UPDATE sq_blocks_v1 SET touched=? WHERE digest=?",(time.time_ns(),key));return a
    def stats(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            count,size=db.execute("SELECT count(*),coalesce(sum(length(raw)),0) FROM sq_blocks_v1").fetchone()
        return {"entries":count,"payload_bytes":size,"file_bytes":Path(self.path).stat().st_size,"hits":self.hits,"misses":self.misses,"evictions":self.evictions}

@dataclass(frozen=True)
class LocalFormula:
    """Reusable structural formula, ordered wires use first as local MSB."""
    width:int
    wires:tuple
    rows_by_column:tuple
    offsets:tuple
    mask:int
    @classmethod
    def prepare(cls,width,wires,matrix):
        wires=tuple(wires)
        if type(width)!=int or not 1<=width<=500 or not 1<=len(wires)<=8 or any(type(q)!=int or not 0<=q<width for q in wires) or len(set(wires))!=len(wires):raise ValidationError("local formula width/wires")
        shape,raw=canonical_block(matrix)
        d=1<<len(wires)
        if shape!=(d,d):raise ValidationError("local block shape")
        a=np.frombuffer(raw,dtype="<c16").reshape(shape)
        slots=tuple(tuple(map(int,np.flatnonzero(a[:,c]))) for c in range(d))
        offsets=tuple(sum(((r>>(len(wires)-1-k))&1)<<q for k,q in enumerate(wires)) for r in range(d))
        return cls(width,wires,slots,offsets,sum(1<<q for q in wires))
    def evaluate(self,state,matrix,*,max_support=100000,max_work=5_000_000):
        _positive(max_support,"support");_positive(max_work,"work")
        shape,raw=canonical_block(matrix)
        d=len(self.offsets)
        if shape!=(d,d):raise ValidationError("block shape mismatch")
        a=np.frombuffer(raw,dtype="<c16").reshape(shape)
        if any(tuple(map(int,np.flatnonzero(a[:,c])))!=r for c,r in enumerate(self.rows_by_column)):raise ValidationError("numeric binding changed structural pattern")
        if len(state)>max_support:raise ResourceLimitExceeded("input support limit")
        out=defaultdict(complex);work=0
        for basis,value in state.items():
            if type(basis)!=int or not 0<=basis<1<<self.width or not np.isfinite(value):raise ValidationError("invalid sparse amplitude")
            col=0
            for q in self.wires:col=(col<<1)|((basis>>q)&1)
            for row in self.rows_by_column[col]:
                work+=1
                if work>max_work:raise ResourceLimitExceeded("transition work limit")
                i=(basis&~self.mask)|self.offsets[row]
                out[i]+=value*complex(a[row,col])
                if len(out)>max_support:raise ResourceLimitExceeded("output support limit")
        if any(not np.isfinite(v) for v in out.values()):raise ValidationError("nonfinite output")
        return {i:v for i,v in out.items() if v}

def structured_apply(width,state,*,kind,wires=(),phase=1,controls=(),max_support=100000):
    """Identity, controlled flip/permutation, controlled phase; no dense arrays.
    Positive controls only. Phase applies when all listed wires are 1.
    """
    if type(width)!=int or not 1<=width<=500:raise ValidationError("width 1..500")
    _positive(max_support,"support")
    wires=tuple(wires);controls=tuple(controls);allq=wires+controls
    if any(type(q)!=int or not 0<=q<width for q in allq) or len(set(allq))!=len(allq):raise ValidationError("invalid or repeated wire")
    if kind not in ("identity","flip","phase") or (kind=="identity" and allq) or (kind!="identity" and not wires):raise ValidationError("invalid structured operation")
    if not np.isfinite(phase) or not np.isclose(abs(phase),1,atol=1e-12,rtol=0):raise ValidationError("phase must be unit modulus")
    if len(state)>max_support:raise ResourceLimitExceeded("input support")
    m=sum(1<<q for q in wires);ctrl=sum(1<<q for q in controls);out={}
    for k,v in state.items():
        if type(k)!=int or not 0<=k<1<<width or not np.isfinite(v):raise ValidationError("invalid amplitude")
        if kind=="flip" and k&ctrl==ctrl:k^=m
        elif kind=="phase" and k&(m|ctrl)==m|ctrl:v*=phase
        if v:out[k]=v
    return out

def formula_registry():
    return {"version":1,"families":["identity","controlled_flip","controlled_phase"],"records":[{"qubits":n,"dimension":str(1<<n),"local_width_max":min(n,8),"rules":["identity","controlled_flip","controlled_phase"]} for n in range(1,501)]}
def load_formula_registry(path,*,max_bytes=1<<20):
    with open(path,"rb") as f:raw=f.read(max_bytes+1)
    if len(raw)>max_bytes:raise ResourceLimitExceeded("registry size")
    try:obj=json.loads(raw)
    except (ValueError,UnicodeError,RecursionError) as e:raise ValidationError("invalid registry") from e
    # Compare entire versioned schema including all widths, dimensions and families.
    if json.dumps(obj,sort_keys=True,separators=(",",":"))!=json.dumps(formula_registry(),sort_keys=True,separators=(",",":")):raise ValidationError("registry content/schema mismatch")
    return obj

def execution_plan(engine,a,b,*,max_bytes=64<<20):
    """Explicit eligibility report for sparse matrix multiplication; no allocations
    proportional to logical dimensions. Models numerical allocations, not RSS.
    Selection follows the existing adaptive planner with explicit term eligibility.
    """
    from .matrix_engine import SparseMatrix
    if not isinstance(a,SparseMatrix) or not isinstance(b,SparseMatrix) or a.shape[1]!=b.shape[0]:raise ValidationError("compatible sparse matrices required")
    _positive(max_bytes,"byte limit")
    m,k=a.shape;_,n=b.shape
    ca=defaultdict(int);cb=defaultdict(int)
    for _,j in a.pattern:ca[j]+=1
    for i,_ in b.pattern:cb[i]+=1
    products=sum(v*cb[j] for j,v in ca.items());output=min(m*n,products)
    dense=16*(m*k+k*n+m*n);csr=32*(a.nnz+b.nnz+output)+16*(m+k+n+3)
    candidates={
        "dense":{"bytes":max(dense,128*output),"eligible":dense<=max_bytes and 128*output<=max_bytes},
        "csr":{"bytes":max(csr,128*output),"eligible":max(m,k,n)<2**63 and csr<=max_bytes and 128*output<=max_bytes},
        "formula":{"bytes":128*products,"eligible":128*products<=max_bytes and products<=engine.max_terms and a.nnz+b.nnz<=engine.max_terms}}
    selected="dense" if candidates["dense"]["eligible"] and 4*a.nnz*b.nnz>=m*k*k*n else "csr" if candidates["csr"]["eligible"] else "formula" if candidates["formula"]["eligible"] else None
    return {"shape":[m,k,n],"products":products,"output_upper_bound":output,"max_bytes":max_bytes,"candidates":candidates,"selected":selected,"approximation":False,"scope":"modeled numerical buffers; no runtime advantage or process-memory guarantee"}

class PrecisionProducts:
    """Bounded exact/approx matrix-pair lookup; precision and tolerance are
    explicit key namespaces. Approximate products admitted only when checked
    against a complex128 reference on this bounded workload, not certified
    against exact real arithmetic or another input.
    """
    def __init__(self,*,max_entries=32,max_bytes=8<<20,max_block_entries=16384):
        from collections import OrderedDict
        self.entries=_positive(max_entries,"entry limit");self.budget=_positive(max_bytes,"byte limit");self.block_limit=_positive(max_block_entries,"block limit")
        self._cache=OrderedDict();self.bytes=0;self.hits=0;self.misses=0;self.evictions=0
    def multiply(self,a,b,*,precision="complex128",absolute_tolerance=None):
        sa,ra=canonical_block(a,self.block_limit);sb,rb=canonical_block(b,self.block_limit)
        if sa[1]!=sb[0] or sa[0]*sb[1]>self.block_limit:raise ValidationError("incompatible or oversized output")
        if precision=="complex128":
            if absolute_tolerance is not None:raise ValidationError("exact namespace has no approximation tolerance")
        elif precision=="complex64":
            if absolute_tolerance is None or not np.isfinite(absolute_tolerance) or absolute_tolerance<0:raise ValidationError("explicit absolute tolerance required")
        else:raise ValidationError("unknown precision")
        key=("matrix-product/v1",precision,None if absolute_tolerance is None else float(absolute_tolerance).hex(),_key(sa,ra),_key(sb,rb))
        if key in self._cache:
            self.hits+=1;v=self._cache.pop(key);self._cache[key]=v
            return {"matrix":v[0],"error":v[1],"cache_hit":True,"precision":precision}
        self.misses+=1
        A=np.frombuffer(ra,dtype="<c16").reshape(sa);B=np.frombuffer(rb,dtype="<c16").reshape(sb)
        ref=A@B;err=0.
        if precision=="complex64":
            out=(A.astype(np.complex64)@B.astype(np.complex64)).astype("<c16")
            err=float(np.linalg.norm(out-ref))
            if not np.isfinite(err) or err>absolute_tolerance:raise ValidationError("approximation exceeds tolerance")
        else:out=ref
        if not np.isfinite(out).all():raise ValidationError("nonfinite matrix product")
        raw=out.astype("<c16").tobytes();v=np.frombuffer(raw,dtype="<c16").reshape(out.shape)
        # Honor byte and count budgets; no mutation of cached result.
        if v.nbytes<=self.budget:
            while self._cache and (len(self._cache)>=self.entries or self.bytes+v.nbytes>self.budget):
                _,old=self._cache.popitem(last=False);self.bytes-=old[0].nbytes;self.evictions+=1
            self._cache[key]=(v,err);self.bytes+=v.nbytes
        return {"matrix":v,"error":err,"cache_hit":False,"precision":precision}
