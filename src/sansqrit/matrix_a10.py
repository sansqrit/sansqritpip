"""Versioned symbolic expression persistence, binding and bounded selected evaluation."""
from contextlib import closing
from collections import OrderedDict
from hashlib import sha256
import json,math,sqlite3,base64
import numpy as np
from .matrix_a9 import Expr,matrix,identity,diagonal,permutation,multiply,kron,add,adjoint,block_diag
from .errors import ValidationError,ResourceLimitExceeded

def parameter(name,shape):
    if not isinstance(name,str) or not name or len(name)>128 or len(shape)!=2 or any(type(n)!=int or n<=0 for n in shape):raise ValidationError("invalid matrix parameter")
    return Expr("parameter",tuple(shape),payload=name.encode())

def encode_expression(expr,*,max_nodes=10000,max_bytes=16<<20):
    nodes={};visiting=set();seen={}
    def visit(e):
        # digest recursively; graph cycle impossible under ordinary frozen construction
        if len(visiting)>128:raise ResourceLimitExceeded("expression depth")
        if id(e) in visiting:raise ValidationError("cyclic expression")
        if id(e) in seen:return seen[id(e)]
        visiting.add(id(e));children=[visit(a) for a in e.args];visiting.remove(id(e))
        key=e.digest
        if key not in nodes:
            if len(nodes)>=max_nodes:raise ResourceLimitExceeded("expression node limit")
            nodes[key]={"op":e.op,"shape":list(e.shape),"args":children,"payload":base64.b64encode(e.payload).decode()}
        seen[id(e)]=key
        return key
    root=visit(expr);data=json.dumps({"schema":"sansqrit.matrix-expression/1","root":root,"nodes":nodes},sort_keys=True,separators=(',',':')).encode()
    if len(data)>max_bytes:raise ResourceLimitExceeded("expression payload limit")
    return data

def decode_expression(raw,*,max_nodes=10000,max_bytes=16<<20):
    if len(raw)>max_bytes:raise ResourceLimitExceeded("expression payload limit")
    try:
        obj=json.loads(raw);nodes=obj["nodes"];root=obj["root"]
        if obj["schema"]!="sansqrit.matrix-expression/1" or not isinstance(nodes,dict) or len(nodes)>max_nodes:raise ValidationError("expression schema or node limit")
        cache={};active=set()
        def load(key):
            if key in cache:return cache[key]
            if key in active:raise ValidationError("expression cycle")
            if len(active)>128:raise ResourceLimitExceeded("expression depth")
            active.add(key);d=nodes[key];shape=tuple(d["shape"])
            if len(shape)!=2 or any(type(n)!=int or n<=0 or n.bit_length()>1001 for n in shape):raise ValidationError("invalid shape")
            op=d["op"];args=tuple(load(x) for x in d["args"]);payload=base64.b64decode(d["payload"],validate=True)
            if op=="parameter" and not args:e=parameter(payload.decode(),shape)
            elif op=="identity" and not args and not payload:e=identity(shape[0])
            elif op=="dense" and not args:e=matrix(np.frombuffer(payload,'<c16').reshape(shape))
            elif op=="diagonal" and not args:e=diagonal(np.frombuffer(payload,'<c16'))
            elif op=="permutation" and not args:e=permutation(np.frombuffer(payload,'<i8'))
            elif op in ("matmul","kron","add") and len(args)==2 and not payload:
                # retain exact serialized structure even if simplifiable
                a,b=args
                if op=="matmul":
                    if a.shape[1]!=b.shape[0]:raise ValidationError("invalid product")
                    expected=(a.shape[0],b.shape[1])
                elif op=="kron":expected=(a.shape[0]*b.shape[0],a.shape[1]*b.shape[1])
                else:
                    if a.shape!=b.shape:raise ValidationError("invalid sum")
                    expected=a.shape
                e=Expr(op,expected,args)
            elif op=="adjoint" and len(args)==1 and not payload:e=Expr(op,args[0].shape[::-1],args)
            elif op=="block_diag" and args and not payload:e=block_diag(*args)
            else:raise ValidationError("unsupported expression node")
            if e.shape!=shape or e.digest!=key:raise ValidationError("expression content digest mismatch")
            active.remove(key);cache[key]=e;return e
        e=load(root)
        if len(cache)!=len(nodes):raise ValidationError("unreachable expression nodes")
        return e
    except (ValueError,TypeError,KeyError,UnicodeError,AttributeError,OverflowError,RecursionError) as e:raise ValidationError("invalid expression encoding") from e

class ExpressionStore:
    def __init__(self,path,*,max_bytes=64<<20,max_payload=16<<20):
        if not 1<=max_payload<=max_bytes:raise ValidationError("invalid expression store bounds")
        self.path=str(path);self.max_bytes=max_bytes;self.max_payload=max_payload
        with closing(sqlite3.connect(self.path)) as db, db:db.execute("CREATE TABLE IF NOT EXISTS expr (key TEXT PRIMARY KEY, raw BLOB, checksum TEXT)")
    def put(self,e):
        raw=encode_expression(e,max_bytes=self.max_payload);key=e.digest
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE");used=db.execute("SELECT COALESCE(SUM(length(raw)),0) FROM expr WHERE key != ?",(key,)).fetchone()[0]
            if used+len(raw)>self.max_bytes:raise ResourceLimitExceeded("persistent expression byte limit")
            db.execute("INSERT OR REPLACE INTO expr VALUES(?,?,?)",(key,raw,sha256(raw).hexdigest()))
        return key
    def get(self,key):
        with closing(sqlite3.connect(self.path)) as db, db:
            row=db.execute("SELECT raw,checksum FROM expr WHERE key=?",(key,)).fetchone()
        if row is None:return None
        raw,checksum=row
        if sha256(raw).hexdigest()!=checksum:raise ValidationError("stored expression checksum mismatch")
        e=decode_expression(raw,max_bytes=self.max_payload)
        if e.digest!=key:raise ValidationError("stored expression key mismatch")
        return e

class ExpressionBinder:
    """Cache by node digest and only dependencies' content digests."""
    def __init__(self,max_entries=256):
        if not 1<=max_entries<=10000:raise ValidationError("invalid binding cache")
        self.max_entries=max_entries;self.cache=OrderedDict();self.hits=self.misses=0
    def bind(self,e,values):
        local={}
        def visit(x):
            key=x.digest
            if key in local:return local[key]
            if x.op=="parameter":
                name=x.payload.decode()
                if name not in values:raise ValidationError("missing matrix parameter "+name)
                v=matrix(values[name])
                if v.shape!=x.shape:raise ValidationError("matrix parameter shape mismatch")
                out=v
            elif not x.args:out=x
            else:
                args=tuple(visit(a) for a in x.args);k=(key,tuple(a.digest for a in args))
                if k in self.cache:self.hits+=1;self.cache.move_to_end(k);out=self.cache[k]
                else:
                    self.misses+=1;out=Expr(x.op,x.shape,args,x.payload);self.cache[k]=out
                    while len(self.cache)>self.max_entries:self.cache.popitem(last=False)
            local[key]=out;return out
        return visit(e)

def selected(e,positions,*,max_work=100000):
    """Compute selected coordinates directly from structure; refuse too-large generic inner products."""
    cache={};work=0
    def visit(x,i,j):
        nonlocal work
        if not 0<=i<x.shape[0] or not 0<=j<x.shape[1]:raise ValidationError("matrix index outside shape")
        key=(x.digest,i,j)
        if key in cache:return cache[key]
        work+=1
        if work>max_work:raise ResourceLimitExceeded("selected-expression work budget")
        if x.op=="identity":v=complex(i==j)
        elif x.op=="diagonal":v=complex(np.frombuffer(x.payload,'<c16')[i]) if i==j else 0j
        elif x.op=="dense":v=complex(np.frombuffer(x.payload,'<c16').reshape(x.shape)[i,j])
        elif x.op=="permutation":v=complex(np.frombuffer(x.payload,'<i8')[j]==i)
        elif x.op=="add":v=visit(x.args[0],i,j)+visit(x.args[1],i,j)
        elif x.op=="adjoint":v=visit(x.args[0],j,i).conjugate()
        elif x.op=="kron":
            a,b=x.args;v=visit(a,i//b.shape[0],j//b.shape[1])*visit(b,i%b.shape[0],j%b.shape[1])
        elif x.op=="block_diag":
            v=0j;ri=ci=0
            for a in x.args:
                if ri<=i<ri+a.shape[0] and ci<=j<ci+a.shape[1]:v=visit(a,i-ri,j-ci);break
                ri+=a.shape[0];ci+=a.shape[1]
        elif x.op=="matmul":
            a,b=x.args
            if a.op=="identity":v=visit(b,i,j)
            elif b.op=="identity":v=visit(a,i,j)
            elif a.op=="diagonal":v=visit(a,i,i)*visit(b,i,j)
            elif b.op=="diagonal":v=visit(a,i,j)*visit(b,j,j)
            else:
                if a.shape[1]>max_work-work:raise ResourceLimitExceeded("inner product exceeds selected work budget")
                v=sum(visit(a,i,k)*visit(b,k,j) for k in range(a.shape[1]))
        else:raise ValidationError("unbound or unsupported expression")
        cache[key]=v;return v
    answer={}
    for i,j in positions:
        if type(i)!=int or type(j)!=int:raise ValidationError("integer coordinates required")
        answer[i,j]=visit(e,i,j)
    return {"values":answer,"evaluated_nodes":work}
def trace(e,*,max_work=100000):
    if e.shape[0]!=e.shape[1]:raise ValidationError("square matrix required")
    if e.op=="identity":return e.shape[0]
    if e.shape[0]>max_work:raise ResourceLimitExceeded("trace budget")
    return sum(selected(e,((j,j) for j in range(e.shape[0])),max_work=max_work)["values"].values())
