"""Bounded tensor train decomposition and matrix-free structured operators."""
import numpy as np
from .errors import ValidationError, ResourceLimitExceeded

def tensor_train(array,*,max_rank=64,relative_tol=0,max_entries=2**20):
    a=np.asarray(array,complex)
    if not 1<=a.ndim<=30 or not a.size or a.size>max_entries:raise ResourceLimitExceeded("tensor size budget")
    if not np.isfinite(a).all() or not isinstance(max_rank,int) or max_rank<1 or not 0<=relative_tol<1:raise ValidationError("invalid tensor train settings")
    sizes=a.shape;norm=np.linalg.norm(a);budget=(relative_tol*norm)**2/max(1,a.ndim-1);error2=0.;r=1;cores=[];v=a
    for d in sizes[:-1]:
        u,s,vh=np.linalg.svd(v.reshape(r*d,-1),full_matrices=False)
        tail=np.r_[np.cumsum(s[::-1]**2)[::-1],0.]
        k=min(max_rank,max(1,int(np.flatnonzero(tail<=budget)[0])))
        error2+=float(tail[k]);cores.append(u[:,:k].reshape(r,d,k));v=s[:k,None]*vh[:k];r=k
    cores.append(v.reshape(r,sizes[-1],1))
    return cores,{"shape":sizes,"ranks":[c.shape[2] for c in cores],"stored_entries":sum(c.size for c in cores),"discarded_frobenius_bound":np.sqrt(error2),"relative_bound":np.sqrt(error2)/norm if norm else 0.}

def reconstruct_train(cores,*,max_entries=2**20):
    cores=[np.asarray(c) for c in cores]
    if not cores or any(c.ndim!=3 for c in cores) or cores[0].shape[0]!=1 or cores[-1].shape[2]!=1:raise ValidationError("invalid tensor cores")
    import math
    if math.prod(c.shape[1] for c in cores)*max(c.shape[2] for c in cores)>max_entries:raise ResourceLimitExceeded("reconstruction budget")
    v=cores[0][0]
    for c in cores[1:]:
        if v.shape[-1]!=c.shape[0]:raise ValidationError("incompatible bond")
        v=np.tensordot(v,c,axes=1)
    return v[...,0]

def kron_apply(factors,vector,*,max_entries=2**20):
    """Apply Kronecker product to vector without constructing the full matrix."""
    fs=[np.asarray(f,complex) for f in factors]
    if not fs or any(f.ndim!=2 or not f.size or not np.isfinite(f).all() for f in fs):raise ValidationError("invalid factors")
    import math
    sizes=[f.shape[1] for f in fs];a=np.asarray(vector,complex)
    if math.prod(sizes)!=a.size:raise ValidationError("dimension mismatch")
    if math.prod(sizes)>max_entries:raise ResourceLimitExceeded("tensor budget")
    a=a.reshape(sizes)
    for axis,f in enumerate(fs):
        sizes[axis]=f.shape[0]
        if math.prod(sizes)>max_entries:raise ResourceLimitExceeded("tensor budget")
        a=np.moveaxis(np.tensordot(f,a,axes=(1,axis)),0,axis)
    return a.reshape(-1)

def kron_entry(factors,row,col):
    """Random access to a Kronecker product with arbitrarily wide dimensions."""
    import math
    fs=[np.asarray(f,complex) for f in factors]
    if not fs or any(f.ndim!=2 or not f.size or not np.isfinite(f).all() for f in fs):raise ValidationError("invalid factors")
    if not 0<=row<math.prod(f.shape[0] for f in fs) or not 0<=col<math.prod(f.shape[1] for f in fs):raise ValidationError("coordinate out of bounds")
    v=1+0j
    for f in reversed(fs):
        row,i=divmod(row,f.shape[0]);col,j=divmod(col,f.shape[1]);v*=f[i,j]
    return complex(v)

def tucker(array,ranks,*,max_entries=1<<18):
    """HOSVD truncated Tucker decomposition with measured reconstruction residual."""
    a=np.asarray(array,complex);ranks=tuple(ranks)
    if not a.size or a.size>max_entries or not 1<=a.ndim<=8 or len(ranks)!=a.ndim or any(type(r)!=int or not 1<=r<=d for r,d in zip(ranks,a.shape)) or not np.isfinite(a).all():raise ValidationError("invalid bounded Tucker input")
    factors=[]
    for axis,r in enumerate(ranks):
        u,_,_=np.linalg.svd(np.moveaxis(a,axis,0).reshape(a.shape[axis],-1),full_matrices=False)
        if r>u.shape[1]:raise ValidationError("rank exceeds unfolding dimensions")
        factors.append(u[:,:r])
    core=a
    for axis,u in enumerate(factors):core=np.moveaxis(np.tensordot(u.conj().T,core,axes=(1,axis)),0,axis)
    approx=tucker_reconstruct(core,factors,max_entries=max_entries)
    return core,factors,{"stored_entries":core.size+sum(u.size for u in factors),"residual_frobenius":float(np.linalg.norm(a-approx))}

def tucker_reconstruct(core,factors,*,max_entries=1<<18):
    a=np.asarray(core,complex);factors=[np.asarray(u,complex) for u in factors]
    import math
    if len(factors)!=a.ndim or any(u.ndim!=2 or u.shape[1]!=a.shape[j] for j,u in enumerate(factors)):raise ValidationError("invalid Tucker decomposition")
    if math.prod(u.shape[0] for u in factors)>max_entries:raise ResourceLimitExceeded("Tucker expansion budget")
    for axis,u in enumerate(factors):a=np.moveaxis(np.tensordot(u,a,axes=(1,axis)),0,axis)
    return a

def circulant_matvec(first_column,vector):
    a=np.asarray(first_column,complex);v=np.asarray(vector,complex)
    if a.ndim!=1 or a.shape!=v.shape or not 1<=a.size<=1<<20 or not np.isfinite(a).all() or not np.isfinite(v).all():raise ValidationError("invalid circulant vector")
    return np.fft.ifft(np.fft.fft(a)*np.fft.fft(v))

def toeplitz_matvec(first_column,first_row,vector):
    a,b,v=map(lambda x:np.asarray(x,complex),(first_column,first_row,vector))
    if a.ndim!=1 or b.ndim!=1 or not a.size or not b.size or b.shape!=v.shape or a[0]!=b[0] or a.size+b.size>1<<20 or not all(np.isfinite(x).all() for x in (a,b,v)):raise ValidationError("invalid Toeplitz vectors")
    embedding=np.r_[a,b[:0:-1]];padded=np.r_[v,np.zeros(len(a)-1)]
    return np.fft.ifft(np.fft.fft(embedding)*np.fft.fft(padded))[:len(a)]
