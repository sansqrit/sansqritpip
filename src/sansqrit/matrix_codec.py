"""Lossless sparse matrix codec: fixed-width wide positions and byte-exact scalar IDs."""
from __future__ import annotations
import hashlib, json, struct, zlib
import numpy as np
from .matrix_engine import SparseMatrix
from .errors import ValidationError, ResourceLimitExceeded

def scalar_dictionary(values):
    """Intern IEEE complex128 bytes; distinguish +/-0; reject NaN and infinity."""
    a=np.asarray(values,dtype='<c16')
    if a.ndim!=1 or not np.isfinite(a).all():raise ValidationError("finite one-dimensional coefficients required")
    ids=[];table=[];seen={}
    for v in a:
        b=np.asarray(v,dtype='<c16').tobytes()
        if b not in seen:seen[b]=len(table);table.append(b)
        ids.append(seen[b])
    return tuple(table),tuple(ids)

def restore_scalars(table,ids):
    if any(not isinstance(v,bytes) or len(v)!=16 for v in table) or any(not isinstance(i,int) or i<0 or i>=len(table) for i in ids):raise ValidationError("invalid scalar dictionary")
    out=np.frombuffer(b''.join(table[i] for i in ids),dtype='<c16').copy()
    if not np.isfinite(out).all():raise ValidationError("nonfinite scalar")
    return out

def encode_matrix(matrix,*,max_bytes=64*1024**2):
    """SMX5 format: digest, bounded metadata, zlib payload, no pickle.

    Encoding uses the smaller of raw coordinate/complex values and dictionary IDs.
    Coordinates are unsigned arbitrary-width, up to 500 bits.
    """
    if max(matrix.shape)>1<<500:raise ResourceLimitExceeded("matrix dimension exceeds 500-bit index limit")
    widths=[max(1,((n-1).bit_length()+7)//8) for n in matrix.shape]
    n=matrix.nnz
    if n*(sum(widths)+32)>max_bytes:raise ResourceLimitExceeded("matrix encoding exceeds budget")
    table,ids=scalar_dictionary([v for _,_,v in matrix.entries])
    iw=max(1,((max(len(table)-1,0)).bit_length()+7)//8)
    dict_mode=16*len(table)+iw*n<16*n
    meta={"version":1,"shape":[str(x) for x in matrix.shape],"nnz":n,"dictionary":len(table) if dict_mode else 0,"id_width":iw if dict_mode else 16}
    header=json.dumps(meta,sort_keys=True,separators=(',',':')).encode()
    body=bytearray(b''.join(table) if dict_mode else b'')
    for k,(i,j,v) in enumerate(matrix.entries):
        body+=i.to_bytes(widths[0],'big')+j.to_bytes(widths[1],'big')
        body+=ids[k].to_bytes(iw,'big') if dict_mode else np.asarray(v,dtype='<c16').tobytes()
    compressed=zlib.compress(body)
    raw=b'SMX5'+struct.pack('>I',len(header))+header+compressed
    if len(raw)+32>max_bytes:raise ResourceLimitExceeded("encoded matrix exceeds budget")
    return hashlib.sha256(raw).digest()+raw

def decode_matrix(payload,*,max_bytes=64*1024**2,max_entries=250000):
    if not isinstance(payload,bytes) or len(payload)>max_bytes or len(payload)<40:raise ResourceLimitExceeded("invalid encoded size")
    digest,raw=payload[:32],payload[32:]
    if hashlib.sha256(raw).digest()!=digest or raw[:4]!=b'SMX5':raise ValidationError("matrix digest or format mismatch")
    h=struct.unpack('>I',raw[4:8])[0]
    if not 1<=h<=4096 or 8+h>len(raw):raise ValidationError("bad metadata length")
    try:
        m=json.loads(raw[8:8+h])
        if not isinstance(m,dict) or set(m)!={"version","shape","nnz","dictionary","id_width"} or not isinstance(m["shape"],list) or len(m["shape"])!=2 or any(not isinstance(x,str) or not x.isascii() or not x.isdecimal() or len(x)>151 for x in m["shape"]):raise ValueError()
        shape=tuple(int(x) for x in m['shape']);n=m['nnz'];d=m['dictionary'];iw=m['id_width']
        if type(m['version'])!=int or m['version']!=1 or len(shape)!=2 or any(not 1<=x<=1<<500 for x in shape) or type(n)!=int or n<0 or type(d)!=int or not 0<=d<=n or type(iw)!=int or (not 1<=iw<=4 if d else iw!=16):raise ValueError()
    except (ValueError,TypeError,KeyError,OverflowError,RecursionError) as e:raise ValidationError("invalid matrix metadata") from e
    if n>max_entries:raise ResourceLimitExceeded("entry count exceeds budget")
    widths=[max(1,((x-1).bit_length()+7)//8) for x in shape]
    expected=d*16+n*(sum(widths)+iw)
    if expected>max_bytes:raise ResourceLimitExceeded("decoded payload exceeds budget")
    try:
        dec=zlib.decompressobj();body=dec.decompress(raw[8+h:],expected+1)
    except zlib.error as e:raise ValidationError("invalid compressed payload") from e
    if len(body)!=expected or not dec.eof or dec.unused_data or dec.unconsumed_tail:raise ValidationError("incorrect decoded length")
    table=[body[k*16:(k+1)*16] for k in range(d)];p=d*16;entries=[]
    for _ in range(n):
        i=int.from_bytes(body[p:p+widths[0]],'big');p+=widths[0]
        j=int.from_bytes(body[p:p+widths[1]],'big');p+=widths[1]
        b=body[p:p+iw];p+=iw
        if d:
            k=int.from_bytes(b,'big')
            if k>=d:raise ValidationError("invalid coefficient ID")
            b=table[k]
        entries.append((i,j,complex(np.frombuffer(b,dtype='<c16')[0])))
    return SparseMatrix(shape,tuple(entries))

def multiply_encoded(a,b,*,engine=None):
    """Decode, reuse structural plans and encode result; not compressed-domain multiplication."""
    from .matrix_engine import DEFAULT_MATRIX_ENGINE
    eng=engine or DEFAULT_MATRIX_ENGINE
    return encode_matrix(eng.multiply_adaptive(decode_matrix(a),decode_matrix(b))[0])
