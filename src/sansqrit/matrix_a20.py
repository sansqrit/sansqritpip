"""Versioned exact sparse row chunks, reusable formulas and implicit gates.

All bounds refer to encoded payload or numerical work, not process RSS.
No dense allocation proportional to logical matrix dimension.
"""
import hashlib, json, math, sqlite3, struct, time
from collections import defaultdict
from contextlib import closing
from itertools import islice
from pathlib import Path
import numpy as np
from .errors import ValidationError, ResourceLimitExceeded
from .matrix_engine import SparseMatrix
from .matrix_a12 import SelectedPlan
from .matrix_a16 import LocalFormula, structured_apply

_HDR=struct.Struct(">4sHIHHI") # magic, coordinate bits, count, delta bits, code bits, dictionary count
def _digest(raw):return hashlib.sha256(raw).hexdigest()
def _json(value):return json.dumps(value,separators=(",",":"),sort_keys=True).encode()
def _bits(n):return max(1,n.bit_length())
def _pack(values,width):
    if not 1<=width<=500:raise ValidationError("packed bit width")
    out=bytearray();acc=bits=0
    for value in values:
        if type(value)!=int or not 0<=value<1<<width:raise ValidationError("packed index out of range")
        acc=(acc<<width)|value;bits+=width
        while bits>=8:
            bits-=8;out.append(acc>>bits);acc&=(1<<bits)-1
    if bits:out.append(acc<<(8-bits))
    return bytes(out)

def _unpack(raw,width,count):
    if not 1<=width<=500 or len(raw)!=(width*count+7)//8:raise ValidationError("packed payload length")
    out=[];acc=bits=0
    for v in raw:
        acc=(acc<<8)|v;bits+=8
        while bits>=width and len(out)<count:
            bits-=width;out.append(acc>>bits);acc&=(1<<bits)-1
    if len(out)!=count or acc:raise ValidationError("noncanonical padding")
    return out

def encode_row(columns,values,*,coordinate_bits,max_entries=100000):
    """Sorted column deltas with minimum bit width; exact complex IEEE bytes
    interned within a row. Zero entries forbidden, signed component zero retained."""
    if type(coordinate_bits)!=int or not 1<=coordinate_bits<=500 or type(max_entries)!=int or not 1<=max_entries<=100000:raise ValidationError("row bounds")
    cs=list(islice(iter(columns),max_entries+1));vs=list(islice(iter(values),max_entries+1))
    if not 1<=len(cs)==len(vs)<=max_entries:raise ResourceLimitExceeded("row entry count")
    prev=-1;deltas=[];dictionary=[];codes=[];lookup={}
    for c,v in zip(cs,vs):
        if type(c)!=int or not prev<c<1<<coordinate_bits:raise ValidationError("column ordering or range")
        deltas.append(c if prev<0 else c-prev-1);prev=c
        z=complex(v)
        if not z or not math.isfinite(z.real) or not math.isfinite(z.imag):raise ValidationError("zero or nonfinite entry")
        raw=struct.pack("<dd",z.real,z.imag)
        if raw not in lookup:lookup[raw]=len(dictionary);dictionary.append(raw)
        codes.append(lookup[raw])
    dw=_bits(max(deltas));cw=_bits(len(dictionary)-1)
    return _HDR.pack(b"SQR1",coordinate_bits,len(cs),dw,cw,len(dictionary))+b"".join(dictionary)+_pack(deltas,dw)+_pack(codes,cw)

def decode_row(raw,*,max_entries=100000,max_bytes=8<<20):
    if not isinstance(raw,bytes) or len(raw)>max_bytes or len(raw)<_HDR.size:raise ResourceLimitExceeded("row byte budget")
    magic,bits,n,dw,cw,nd=_HDR.unpack_from(raw)
    if magic!=b"SQR1" or not 1<=bits<=500 or not 1<=n<=min(max_entries,100000) or not 1<=nd<=n or not 1<=dw<=bits or cw!=_bits(nd-1):raise ValidationError("row schema/version/limits")
    p=_HDR.size+16*nd;end=p+(dw*n+7)//8
    if len(raw)!=end+(cw*n+7)//8:raise ValidationError("row packed length")
    entries=[raw[_HDR.size+16*i:_HDR.size+16*(i+1)] for i in range(nd)]
    if len(set(entries))!=nd:raise ValidationError("duplicate dictionary")
    vals=[complex(*struct.unpack("<dd",v)) for v in entries]
    if any(not v or not math.isfinite(v.real) or not math.isfinite(v.imag) for v in vals):raise ValidationError("invalid dictionary")
    ds=_unpack(raw[p:end],dw,n);codes=_unpack(raw[end:],cw,n)
    if dw!=_bits(max(ds)) or set(codes)!=set(range(nd)):raise ValidationError("noncanonical packed row")
    cs=[];prev=-1
    for d in ds:
        c=d if prev<0 else prev+1+d
        if c>=1<<bits:raise ValidationError("decoded index range")
        cs.append(c);prev=c
    if list(dict.fromkeys(codes))!=list(range(nd)):raise ValidationError("noncanonical dictionary order")
    return {"coordinate_bits":bits,"columns":cs,"values":[vals[k] for k in codes],"unique_values":nd,"encoded_bytes":len(raw),"delta_bits":dw,"code_bits":cw}

class SparseChunkStore:
    """Immutable content-addressed row manifests and independently hashed chunks.
    SQLite transaction makes a root visible only after all chunks commit.
    Identical row contents shared across matrices; no eviction of live roots.
    Logical payload quota includes root manifests, row chunks and digest bytes.
    Caller owns filesystem access; hashes are integrity checks, not signatures.
    """
    def __init__(self,path,*,max_bytes=64<<20,max_entries=100000,chunk_entries=2048):
        if type(max_bytes)!=int or not 4096<=max_bytes<=1<<30 or type(max_entries)!=int or not 1<=max_entries<=100000 or type(chunk_entries)!=int or not 1<=chunk_entries<=2048:raise ValidationError("store bounds")
        self.path=str(path);self.max_bytes=max_bytes;self.max_entries=max_entries;self.chunk_entries=chunk_entries
        with closing(sqlite3.connect(self.path)) as c,c:
            c.execute("CREATE TABLE IF NOT EXISTS sq20_chunks (hash TEXT PRIMARY KEY, raw BLOB NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS sq20_roots (hash TEXT PRIMARY KEY, raw BLOB NOT NULL)")
    def _read(self,c,table,key,cap):
        if table not in ("sq20_chunks","sq20_roots") or not isinstance(key,str) or len(key)!=64 or any(x not in "0123456789abcdef" for x in key):raise ValidationError("invalid content key")
        row=c.execute(f"SELECT length(raw),CASE WHEN length(raw)<=? THEN raw END FROM {table} WHERE hash=?",(cap,key)).fetchone()
        if row is None:raise KeyError(key)
        n,raw=row
        if raw is None:raise ResourceLimitExceeded("stored content exceeds byte cap")
        if not isinstance(raw,bytes) or _digest(raw)!=key:raise ValidationError("content integrity failure")
        return raw
    def put(self,matrix):
        if not isinstance(matrix,SparseMatrix) or max(matrix.shape)>1<<500 or matrix.nnz>self.max_entries:raise ResourceLimitExceeded("matrix shape or support budget")
        cb=_bits(matrix.shape[1]-1);byrow=defaultdict(list)
        for i,j,v in matrix.entries:byrow[i].append((j,v))
        chunks={};rows=[]
        for i,es in sorted(byrow.items()):
            keys=[]
            for k in range(0,len(es),self.chunk_entries):
                block=es[k:k+self.chunk_entries];raw=encode_row([j for j,v in block],[v for j,v in block],coordinate_bits=cb,max_entries=self.chunk_entries)
                key=_digest(raw);chunks[key]=raw;keys.append(key)
            rows.append([str(i),keys])
        manifest=_json({"format":"SQCSR1","shape":list(map(str,matrix.shape)),"nnz":matrix.nnz,"rows":rows})
        if len(manifest)>min(self.max_bytes,16<<20):raise ResourceLimitExceeded("root manifest byte cap")
        root=_digest(manifest)
        with closing(sqlite3.connect(self.path)) as c,c:
            c.execute("BEGIN IMMEDIATE")
            total=sum(c.execute(f"SELECT coalesce(sum(length(raw)+64),0) FROM {t}").fetchone()[0] for t in ("sq20_roots","sq20_chunks"))
            for table,objects in (("sq20_chunks",chunks),("sq20_roots",{root:manifest})):
                for key,raw in objects.items():
                    try:
                        if self._read(c,table,key,self.max_bytes)!=raw:raise ValidationError("content collision")
                    except KeyError:
                        total+=len(raw)+64
                        if total>self.max_bytes:raise ResourceLimitExceeded("content store quota; transaction rolled back")
                        c.execute(f"INSERT INTO {table} VALUES (?,?)",(key,raw))
        return root
    def _manifest(self,c,key):
        raw=self._read(c,"sq20_roots",key,min(self.max_bytes,16<<20))
        try:
            obj=json.loads(raw);shape=tuple(int(x) for x in obj["shape"]);rows=obj["rows"];nnz=obj["nnz"]
            if obj["format"]!="SQCSR1" or len(shape)!=2 or min(shape)<1 or max(shape)>1<<500 or type(nnz)!=int or not 0<=nnz<=self.max_entries or len(rows)>nnz:raise ValueError
            if any(not isinstance(r,list) or len(r)!=2 or not isinstance(r[0],str) or not isinstance(r[1],list) or not r[1] for r in rows):raise ValueError
            inds=[int(r[0]) for r in rows]
            if inds!=sorted(set(inds)) or any(i<0 or i>=shape[0] for i in inds) or sum(len(r[1]) for r in rows)>nnz:raise ValueError
            return shape,nnz,{i:ks for i,(_,ks) in zip(inds,rows)}
        except (ValueError,TypeError,KeyError,OverflowError,RecursionError) as e:raise ValidationError("invalid row manifest") from e
    def _row(self,c,shape,keys):
        result={};prev=-1
        for key in keys:
            r=decode_row(self._read(c,"sq20_chunks",key,min(self.max_bytes,8<<20)),max_entries=2048)
            if r["coordinate_bits"]!=_bits(shape[1]-1):raise ValidationError("row coordinate width mismatch")
            for col,v in zip(r["columns"],r["values"]):
                if col<=prev or col>=shape[1] or len(result)>=self.max_entries:raise ValidationError("row ordering/range/size")
                result[col]=v;prev=col
        return result
    def row(self,root,index):
        with closing(sqlite3.connect(self.path)) as c:
            c.execute("BEGIN");shape,_,rows=self._manifest(c,root)
            if type(index)!=int or not 0<=index<shape[0]:raise ValidationError("row index")
            return self._row(c,shape,rows.get(index,[]))
    def get(self,root):
        with closing(sqlite3.connect(self.path)) as c:
            c.execute("BEGIN");shape,n,rows=self._manifest(c,root);values={}
            for i,keys in rows.items():
                for j,v in self._row(c,shape,keys).items():
                    if len(values)>=n:raise ValidationError("manifest support mismatch")
                    values[i,j]=v
            if len(values)!=n:raise ValidationError("manifest support mismatch")
            return SparseMatrix.from_entries(shape,values)
    def stats(self):
        with closing(sqlite3.connect(self.path)) as c:
            counts={t:c.execute(f"SELECT count(*),coalesce(sum(length(raw)+64),0) FROM {t}").fetchone() for t in ("sq20_roots","sq20_chunks")}
        return {"roots":counts["sq20_roots"][0],"chunks":counts["sq20_chunks"][0],"logical_bytes_including_digests":sum(v[1] for v in counts.values()),"sqlite_file_bytes":Path(self.path).stat().st_size}

def formula_source(plan,position):
    """Exact retained selected-plan expression with original coordinate slots.
    Distinguish known structural zero from an unplanned output."""
    if not isinstance(plan,SelectedPlan):raise ValidationError("selected plan required")
    p=tuple(position)
    if len(p)!=2 or any(type(x)!=int for x in p) or not 0<=p[0]<plan.left_shape[0] or not 0<=p[1]<plan.right_shape[1]:raise ValidationError("output position")
    if p not in plan.positions:return {"position":p,"status":"outside_plan","expression":None,"terms":[]}
    terms=[{"left":plan.left_pattern[x],"right":plan.right_pattern[y],"left_slot":x,"right_slot":y} for pos,x,y in plan.terms if pos==p]
    expr=" + ".join(f"A[{t['left'][0]},{t['left'][1]}]*B[{t['right'][0]},{t['right'][1]}]" for t in terms) or "0"
    return {"position":p,"status":"retained","expression":expr,"terms":terms}

class ImplicitGate:
    """Local gate embedded into a 1..500-wire register; selected entries and
    sparse-state application share the same ordered local transition recipe."""
    def __init__(self,width,wires,matrix):
        self.formula=LocalFormula.prepare(width,wires,matrix)
        raw=np.asarray(matrix,dtype="<c16").tobytes()
        self.matrix=np.frombuffer(raw,dtype="<c16").reshape(1<<len(self.formula.wires),-1)
        if not np.allclose(self.matrix.conj().T@self.matrix,np.eye(len(self.matrix)),atol=1e-10,rtol=0):raise ValidationError("unitary local gate required")
    def entry(self,row,col):
        f=self.formula
        if any(type(x)!=int or not 0<=x<1<<f.width for x in (row,col)):raise ValidationError("gate entry index")
        if (row^col)&~f.mask:return 0j
        def local(x):
            j=0
            for q in f.wires:j=(j<<1)|((x>>q)&1)
            return j
        return complex(self.matrix[local(row),local(col)])
    def apply(self,state,**limits):return self.formula.evaluate(state,self.matrix,**limits)

def storage_benchmark(directory,*,seed=42):
    """Compare exact row bytes including header/value dictionary and physical
    SQLite size, clustered vs random support and repeated vs unique values."""
    rng=np.random.default_rng(seed);out=[]
    for bits in (16,64,500):
        for pattern in ("clustered","random"):
            n=512
            cols=list(range(n)) if pattern=="clustered" else sorted({int.from_bytes(rng.bytes((bits+7)//8),"big")&((1<<bits)-1) for _ in range(n)})
            for values in ("repeated","unique"):
                vs=[complex((i%4)+1) if values=="repeated" else complex(i+1,i/7) for i in range(len(cols))]
                t=time.perf_counter();raw=encode_row(cols,vs,coordinate_bits=bits);enc=time.perf_counter()-t
                t=time.perf_counter();dec=decode_row(raw);elapsed=time.perf_counter()-t
                if dec["columns"]!=cols or dec["values"]!=vs:raise ValidationError("row reference mismatch")
                out.append({"bits":bits,"pattern":pattern,"values":values,"entries":len(cols),"packed_bytes":len(raw),"fixed_width_reference_bytes":len(cols)*((bits+7)//8+16),"encode_seconds":enc,"decode_seconds":elapsed})
    p=Path(directory)/"matrix_benchmark.sqlite";store=SparseChunkStore(p,chunk_entries=128)
    x=SparseMatrix.from_entries((1<<500,1<<500),{(i,j):1 for i in (0,(1<<500)-1) for j in range(512)})
    t=time.perf_counter();root=store.put(x);put=time.perf_counter()-t
    same=store.put(x);t=time.perf_counter();row=store.row(root,(1<<500)-1);get=time.perf_counter()-t
    if root!=same or store.get(root)!=x or len(row)!=512:raise ValidationError("store reference mismatch")
    return {"rows":out,"store":store.stats(),"put_seconds":put,"selected_row_seconds":get,"scope":"logical payload and database file size; exact bytes, not universally smaller"}

from dataclasses import dataclass

@dataclass(frozen=True)
class ChunkFormulaPlan:
    """Structure-only selected-output plan over stored sparse rows. Coefficients
    may change on rebind without rebuilding terms; touched row patterns must
    agree exactly. No requirement to fetch inactive rows."""
    left_shape:tuple
    right_shape:tuple
    positions:tuple
    left_patterns:tuple
    right_patterns:tuple
    terms:tuple
    def evaluate(self,store,left_root,right_root):
        if not isinstance(store,SparseChunkStore):raise ValidationError("chunk store required")
        with closing(sqlite3.connect(store.path)) as c:
            c.execute("BEGIN");ls,_,lm=store._manifest(c,left_root);rs,_,rm=store._manifest(c,right_root)
            if (ls,rs)!=(self.left_shape,self.right_shape):raise ValidationError("stored formula shape changed")
            left={};right={};total=0
            for patterns,manifest,shape,dst in ((self.left_patterns,lm,ls,left),(self.right_patterns,rm,rs,right)):
                for row,pattern in patterns:
                    v=store._row(c,shape,manifest.get(row,[]));total+=len(v)
                    if total>store.max_entries*2:raise ResourceLimitExceeded("binding support budget")
                    if tuple(v)!=pattern:raise ValidationError("touched row pattern changed")
                    dst[row]=v
            out=dict.fromkeys(self.positions,0j)
            for i,j,k in self.terms:out[i,j]+=left[i][k]*right[k][j]
            if not all(np.isfinite(v) for v in out.values()):raise ValidationError("nonfinite stored matrix product")
            return out

def chunk_formula_plan(store,left_root,right_root,positions,*,max_terms=100000):
    if not isinstance(store,SparseChunkStore) or type(max_terms)!=int or not 1<=max_terms<=250000:raise ValidationError("stored formula budget")
    ps=tuple(tuple(p) for p in islice(iter(positions),10001))
    if not 1<=len(ps)<=10000 or len(set(ps))!=len(ps):raise ValidationError("selected coordinates")
    with closing(sqlite3.connect(store.path)) as c:
        c.execute("BEGIN");ls,_,lm=store._manifest(c,left_root);rs,_,rm=store._manifest(c,right_root)
        if ls[1]!=rs[0] or any(len(p)!=2 or any(type(v)!=int for v in p) or not 0<=p[0]<ls[0] or not 0<=p[1]<rs[1] for p in ps):raise ValidationError("stored products shape/index")
        left={};right={};terms=[];work=0;loaded=0
        for i,j in ps:
            if i not in left:
                left[i]=store._row(c,ls,lm.get(i,[]));loaded+=len(left[i])
            for k in left[i]:
                work+=1
                if work>max_terms:raise ResourceLimitExceeded("stored formula work cap")
                if k not in right:
                    right[k]=store._row(c,rs,rm.get(k,[]));loaded+=len(right[k])
                    if loaded>2*store.max_entries:raise ResourceLimitExceeded("stored row support cap")
                if j in right[k]:terms.append((i,j,k))
        return ChunkFormulaPlan(ls,rs,ps,tuple((i,tuple(v)) for i,v in left.items()),tuple((i,tuple(v)) for i,v in right.items()),tuple(terms))
