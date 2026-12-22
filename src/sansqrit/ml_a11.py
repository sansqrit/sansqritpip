"""Execution-backed overlap kernel and leakage-controlled held-out comparisons."""
from __future__ import annotations
import time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .qml_a9 import ShotExecutor,local_executor
from .ml_a10 import PreprocessingGraph,KernelPSD,binary_metrics
from .qml import angle_map

def shot_kernel(circuits,other=None,*,executor=None,shots=256,seed=0,max_circuits=2000,max_total_shots=1_000_000):
    """Estimate fidelity by executing inverse-composition circuits and counting |0...0>.

    The caller provides any authorized external ShotExecutor. For the symmetric
    train matrix, diagonal is known exactly; all other entries execute once.
    """
    a=list(circuits);b=a if other is None else list(other);symmetric=other is None
    if not a or not b or len(a)*len(b)>10000 or type(shots)!=int or shots<2:raise ResourceLimitExceeded("kernel resource bounds")
    width=a[0].n_qubits
    if any(c.n_qubits!=width or c.n_clbits or not c.is_bound() or any(not i.is_gate or i.condition for i in c) for c in a+b):raise ValidationError("same-width bound unitary preparation required")
    indices=[(i,j) for i in range(len(a)) for j in range(len(b)) if not symmetric or j>i]
    if len(indices)>max_circuits or len(indices)*shots>max_total_shots:raise ResourceLimitExceeded("kernel execution and total shot budget")
    executor=executor or local_executor()
    if not isinstance(executor,ShotExecutor):raise ValidationError("explicit ShotExecutor required")
    # Build and validate all circuit shapes before initiating any calls.
    inv=[c.inverse() for c in b]
    pairs=[]
    for i,j in indices:
        c=a[i].compose(inv[j]);executor.capability.validate(c,shots=shots);pairs.append(c)
    k=np.eye(len(a)) if symmetric else np.zeros((len(a),len(b)));se=np.zeros_like(k)
    for index,((i,j),c) in enumerate(zip(indices,pairs)):
        counts=executor.run(c,shots,seed+index);v=counts.get("0"*width,0)/shots
        k[i,j]=v;se[i,j]=np.sqrt(v*(1-v)/(shots-1))
        if symmetric:k[j,i]=v;se[j,i]=se[i,j]
    return {"kernel":k,"standard_errors":se,"circuits":len(indices),"shots":len(indices)*shots,"capability":executor.capability.snapshot(),"seed":seed,"mode":"actual shot-executor circuit runs (local simulation by default)"}
def classification_comparison(X,y,*,shots=128,seed=0,max_total_shots=1_000_000):
    """Stratified 60/20/20 split, tuned same ridge family, held-out metrics.
    Uses sampled overlap kernels versus RBF classical kernels; no hardware claim.
    """
    x=np.asarray(X,float);y=np.asarray(y)
    if x.ndim!=2 or not 10<=len(x)<=64 or not 1<=x.shape[1]<=6 or y.shape!=(len(x),) or not np.isin(y,[0,1]).all():raise ValidationError("bounded binary dataset required")
    rng=np.random.default_rng(seed);splits=[[],[],[]]
    for cls in (0,1):
        ix=rng.permutation(np.flatnonzero(y==cls))
        if len(ix)<5:raise ValidationError("each class needs >=5 samples")
        n=max(1,len(ix)//5)
        for bucket,part in zip(splits,(ix[:-2*n],ix[-2*n:-n],ix[-n:])):bucket.extend(part.tolist())
    train,val,test=[np.asarray(s,dtype=int) for s in splits]
    prep=PreprocessingGraph().fit(x,train_indices=train);z=prep.transform(x)
    circuits=[angle_map(row) for row in z]
    ct=[circuits[i] for i in train];others=[circuits[i] for i in np.r_[val,test]]
    needed=(len(ct)*(len(ct)-1)//2+len(ct)*len(others))*shots
    if needed>max_total_shots:raise ResourceLimitExceeded("total train/test shot budget")
    t=time.perf_counter();q1=shot_kernel(ct,shots=shots,seed=seed,max_total_shots=max_total_shots)
    q2=shot_kernel(others,ct,shots=shots,seed=seed+q1["circuits"],max_total_shots=max_total_shots-q1["shots"]);psd=KernelPSD().fit(q1["kernel"])
    qtrain=psd.train_kernel();qcross=psd.cross_kernel(q2["kernel"]);qtime=time.perf_counter()-t
    def fit(K,L):
        best=None
        for reg in (.01,.1,1.):
            pred=np.clip(L@np.linalg.solve(K+reg*np.eye(len(train)),y[train]),0,1);score=float(np.mean((pred[:len(val)]-y[val])**2))
            if best is None or score<best[0]:best=(score,reg,pred)
        return best
    q=fit(qtrain,qcross);t=time.perf_counter();best=None
    for gamma in (.1,1.,10.):
        a=z[train];b=z[np.r_[val,test]]
        k=np.exp(-gamma*np.sum((a[:,None,:]-a[None,:,:])**2,axis=2));l=np.exp(-gamma*np.sum((b[:,None,:]-a[None,:,:])**2,axis=2))
        result=fit(k,l)
        if best is None or result[0]<best[0]:best=(*result,gamma)
    ctime=time.perf_counter()-t
    qp=q[2][len(val):];cp=best[2][len(val):]
    return {"quantum":binary_metrics(y[test],qp),"classical":binary_metrics(y[test],cp),"train":train.tolist(),"validation":val.tolist(),"test":test.tolist(),"quantum_reg":q[1],"classical_reg":best[1],"classical_gamma":best[3],"quantum_seconds_kernel":qtime,"classical_seconds_fit_and_kernel":ctime,"shots":q1["shots"]+q2["shots"],"circuits":q1["circuits"]+q2["circuits"],"seed":seed,"mode":"local circuit sampling vs RBF, no quantum advantage assertion"}
