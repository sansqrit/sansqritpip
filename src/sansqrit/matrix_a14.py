"""Content-addressed shared DAG storage and matrix-free structured operators."""
from __future__ import annotations
from contextlib import closing
from hashlib import sha256
import sqlite3,json
import numpy as np
from .matrix_a10 import encode_expression,decode_expression
from .matrix_a9 import Expr
from .errors import ValidationError,ResourceLimitExceeded

def _raw(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

class MerkleExpressionStore:
    """Shared per-node exact expression storage. No executable or numeric-result cache.
    Limits logical stored bytes and traversal; SQLite pages are not bounded by this.
    """
    def __init__(self,path,*,max_bytes=64<<20,max_payload=16<<20,max_nodes=10000):
        if not 1<=max_payload<=max_bytes or not 1<=max_nodes<=100000:raise ValidationError("invalid store limits")
        self.path=str(path);self.max_bytes=max_bytes;self.max_payload=max_payload;self.max_nodes=max_nodes
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS nodes (digest TEXT PRIMARY KEY, raw BLOB NOT NULL, checksum TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS roots (digest TEXT PRIMARY KEY)")
    def put(self,e):
        raw=encode_expression(e,max_nodes=self.max_nodes,max_bytes=self.max_payload)
        # Validate canonical shape, bytes and operations before persisting.
        decode_expression(raw,max_nodes=self.max_nodes,max_bytes=self.max_payload)
        obj=json.loads(raw);root=obj["root"];new=0
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            count,size=db.execute("SELECT COUNT(*),COALESCE(SUM(length(raw)),0) FROM nodes").fetchone()
            for key,node in obj["nodes"].items():
                value=_raw(node);digest=sha256(value).hexdigest()
                old=db.execute("SELECT length(raw), CASE WHEN length(raw)<=? THEN raw END,checksum FROM nodes WHERE digest=?",(self.max_payload,key)).fetchone()
                if old:
                    if old[1]!=value or old[2]!=digest:raise ValidationError("node digest conflict or corruption")
                else:
                    count+=1;size+=len(value);new+=1
                    if count>self.max_nodes or size>self.max_bytes:raise ResourceLimitExceeded("Merkle store capacity")
                    db.execute("INSERT INTO nodes VALUES(?,?,?)",(key,value,digest))
            db.execute("INSERT OR IGNORE INTO roots VALUES(?)",(root,))
        return {"digest":root,"new_nodes":new,"total_nodes":count,"logical_bytes":size}
    def get(self,key):
        nodes={};active=set();size=0
        with closing(sqlite3.connect(self.path)) as db, db:
            if not db.execute("SELECT 1 FROM roots WHERE digest=?",(key,)).fetchone():raise KeyError(key)
            def visit(k):
                nonlocal size
                if k in active:raise ValidationError("cyclic node store")
                if k in nodes:return
                if not isinstance(k,str) or len(k)!=64 or len(nodes)+len(active)>=self.max_nodes or len(active)>128:raise ResourceLimitExceeded("node traversal limit")
                row=db.execute("SELECT length(raw), CASE WHEN length(raw)<=? THEN raw END,checksum FROM nodes WHERE digest=?",(self.max_payload,k)).fetchone()
                if not row or not isinstance(row[1],bytes) or sha256(row[1]).hexdigest()!=row[2]:raise ValidationError("missing or corrupt expression node")
                size+=row[0]
                if size>self.max_payload:raise ResourceLimitExceeded("expression traversal byte limit")
                try:node=json.loads(row[1]);args=node["args"]
                except (ValueError,KeyError,TypeError) as e:raise ValidationError("invalid node") from e
                if not isinstance(args,list):raise ValidationError("invalid node edges")
                active.add(k)
                for child in args:visit(child)
                active.remove(k);nodes[k]=node
            visit(key)
        return decode_expression(_raw({"schema":"sansqrit.matrix-expression/1","root":key,"nodes":nodes}),max_nodes=self.max_nodes,max_bytes=self.max_payload)

def apply_structured(expr,vector,*,max_elements=1<<20,max_work=10_000_000):
    """Matrix-free apply for Kronecker, add, product, block diagonal and adjoint.
    Complex128 numerical arithmetic. Does not materialize the composite matrix.
    """
    if not isinstance(expr,Expr):raise ValidationError("expected expression")
    v=np.asarray(vector,complex)
    if v.ndim!=1 or v.size!=expr.shape[1] or v.size>max_elements or not np.isfinite(v).all():raise ValidationError("vector shape/budget")
    work=0
    def charge(n):
        nonlocal work
        work+=n
        if work>max_work:raise ResourceLimitExceeded("matrix-free work estimate exceeded")
    def apply(a,x,adj=False,depth=0):
        if depth>128:raise ResourceLimitExceeded("expression depth")
        r,c=a.shape[::-1] if adj else a.shape
        if max(r,c)>max_elements or len(x)!=c:raise ResourceLimitExceeded("vector budget or dimension")
        op=a.op;charge(r+c)
        if op=="identity":return x.copy()
        if op=="dense":
            charge(r*c);m=np.frombuffer(a.payload,"<c16").reshape(a.shape)
            return (m.conj().T if adj else m)@x
        if op=="diagonal":
            m=np.frombuffer(a.payload,"<c16")
            return (m.conj() if adj else m)*x
        if op=="permutation":
            p=np.frombuffer(a.payload,"<i8")
            if adj:return x[p]
            y=np.empty_like(x);y[p]=x;return y
        if op=="adjoint":return apply(a.args[0],x,not adj,depth+1)
        if op=="matmul":
            p,q=a.args
            if adj:p,q=q,p
            return apply(p,apply(q,x,adj,depth+1),adj,depth+1)
        if op=="add":return apply(a.args[0],x,adj,depth+1)+apply(a.args[1],x,adj,depth+1)
        if op=="block_diag":
            result=[];off=0
            for child in a.args:
                nc=child.shape[0 if adj else 1];result.append(apply(child,x[off:off+nc],adj,depth+1));off+=nc
            return np.concatenate(result)
        if op=="kron":
            p,q=a.args;pr,pc=p.shape[::-1] if adj else p.shape;qr,qc=q.shape[::-1] if adj else q.shape
            if pc*qr>max_elements:raise ResourceLimitExceeded("Kronecker intermediate budget")
            y=np.stack([apply(q,row,adj,depth+1) for row in x.reshape(pc,qc)])
            z=np.stack([apply(p,y[:,j],adj,depth+1) for j in range(qr)],axis=1)
            return z.reshape(-1)
        raise ValidationError("unbound or unsupported expression")
    result=apply(expr,v)
    if not np.isfinite(result).all():raise ValidationError("nonfinite matrix-free result")
    return result,{"mode":"structured matvec","work_estimate":work,"dense_composite_entries":expr.shape[0]*expr.shape[1]}

class FFTMatvec:
    """Reusable FFT of a circulant/Toeplitz embedding, complex128."""
    def __init__(self,column,row=None,*,max_elements=1<<20):
        a=np.asarray(column,complex);b=None if row is None else np.asarray(row,complex)
        if a.ndim!=1 or not a.size or not np.isfinite(a).all() or b is not None and (b.ndim!=1 or not b.size or not np.isfinite(b).all() or a[0]!=b[0]):raise ValidationError("invalid structured matrix")
        self.shape=(len(a),len(a) if b is None else len(b));self.kind="circulant" if b is None else "toeplitz"
        length=len(a) if b is None else len(a)+len(b)-1
        if length>max_elements:raise ResourceLimitExceeded("FFT workspace budget")
        self._spectrum=np.fft.fft(a if b is None else np.r_[a,b[:0:-1]])
        self._spectrum.setflags(write=False)
    def apply(self,vector):
        x=np.asarray(vector,complex)
        if x.shape!=(self.shape[1],) or not np.isfinite(x).all():raise ValidationError("invalid vector")
        y=np.fft.ifft(self._spectrum*np.fft.fft(x,n=len(self._spectrum)))
        return y[:self.shape[0]]
    def report(self):return {"shape":self.shape,"kind":self.kind,"spectrum_bytes":self._spectrum.nbytes,"dense_complex128_bytes":16*self.shape[0]*self.shape[1],"scope":"FFT roundoff; no exact algebraic arithmetic"}
