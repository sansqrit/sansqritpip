"""Small CSS construction and decoding research references over GF(2)."""
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded

def binary_matrix(x):
    a=np.asarray(x)
    if a.ndim!=2 or min(a.shape)<1 or a.size>1_000_000 or not np.isin(a,[0,1]).all():raise ValidationError("bounded binary matrix required")
    return a.astype(np.uint8)

def solve_gf2(a,b):
    a=binary_matrix(a);rhs=np.asarray(b)
    if rhs.shape!=(len(a),) or not np.isin(rhs,[0,1]).all():raise ValidationError("invalid syndrome")
    r=np.column_stack([a,rhs.astype(np.uint8)]);m,n=a.shape;rank=0;piv=[]
    for j in range(n):
        rows=np.flatnonzero(r[rank:,j])
        if not len(rows):continue
        t=rank+rows[0];r[[rank,t]]=r[[t,rank]]
        for i in np.flatnonzero(r[:,j]):
            if i!=rank:r[i]^=r[rank]
        piv.append(j);rank+=1
        if rank==m:break
    if np.any((r[:,:n].sum(1)==0)&(r[:,n]!=0)):return None
    x=np.zeros(n,np.uint8)
    for i,j in enumerate(piv):x[j]=r[i,n]
    return {"solution":x,"rank":rank,"nullity":n-rank}

def hypergraph_product(h1,h2):
    h1=binary_matrix(h1);h2=binary_matrix(h2);r1,n1=h1.shape;r2,n2=h2.shape;n=n1*n2+r1*r2
    if n>1024 or (r1*n2+n1*r2)*n>4_000_000:raise ResourceLimitExceeded("CSS product budget")
    x=np.c_[np.kron(h1,np.eye(n2,dtype=np.uint8)),np.kron(np.eye(r1,dtype=np.uint8),h2.T)]
    z=np.c_[np.kron(np.eye(n1,dtype=np.uint8),h2),np.kron(h1.T,np.eye(r2,dtype=np.uint8))]
    if np.any((x@z.T)%2):raise ValidationError("CSS commutation failed")
    rx=solve_gf2(x,np.zeros(len(x),np.uint8))["rank"];rz=solve_gf2(z,np.zeros(len(z),np.uint8))["rank"]
    return {"hx":x,"hz":z,"physical_qubits":n,"logical_qubits":n-rx-rz,"method":"hypergraph-product CSS check construction; no distance certification"}

def erasure_decode(checks,syndrome,erasures):
    h=binary_matrix(checks);s=np.asarray(syndrome);e=list(erasures)
    if s.shape!=(len(h),) or not np.isin(s,[0,1]).all() or not e or len(set(e))!=len(e) or any(type(j)!=int or not 0<=j<h.shape[1] for j in e):raise ValidationError("invalid erasure positions")
    sol=solve_gf2(h[:,e],s);out=np.zeros(h.shape[1],np.uint8)
    if sol is None:return {"success":False,"ambiguous":True,"correction":None}
    out[e]=sol["solution"]
    return {"success":True,"ambiguous":sol["nullity"]>0,"correction":out,"rank":sol["rank"],"method":"restricted erasure syndrome solve; ambiguity not silently resolved as unique"}

def belief_propagation(checks,syndrome,probabilities,*,iterations=50):
    h=binary_matrix(checks);m,n=h.shape;s=np.asarray(syndrome);p=np.asarray(probabilities,float)
    if s.shape!=(m,) or not np.isin(s,[0,1]).all() or p.shape!=(n,) or not np.isfinite(p).all() or np.any(p<=0) or np.any(p>=1) or not 1<=iterations<=200:raise ValidationError("invalid binary BP parameters")
    if h.size*iterations>10_000_000:raise ResourceLimitExceeded("BP work budget")
    prior=np.log((1-p)/p);q=h*prior;r=np.zeros_like(q);est=np.zeros(n,np.uint8)
    for t in range(iterations):
        for i in range(m):
            js=np.flatnonzero(h[i])
            for j in js:
                other=js[js!=j];v=(-1 if s[i] else 1)*np.prod(np.tanh(q[i,other]/2))
                r[i,j]=2*np.arctanh(np.clip(v,-1+1e-12,1-1e-12))
        total=prior+r.sum(0);est=(total<0).astype(np.uint8)
        if np.array_equal((h@est)%2,s):return {"converged":True,"correction":est,"iterations":t+1}
        q=h*(total-r)
    return {"converged":False,"correction":est,"iterations":iterations,"method":"sum-product binary Tanner reference, not a general quantum logical decoder"}
