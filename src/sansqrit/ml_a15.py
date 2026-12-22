"""Train-only Nyström quantum features and reproducible held-out evaluation."""
from __future__ import annotations
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .ml_a10 import fidelity_kernel,PreprocessingGraph,binary_metrics
from .ml_a11 import shot_kernel
from .qml import angle_map

class NystromQuantum:
    """Seeded train landmark selection; PSD projection of the landmark Gram.
    Approximation is not a certified bound on unseen data.
    """
    def __init__(self,landmarks,*,seed=0,shots=None,eigen_cutoff=1e-8):
        if type(landmarks)!=int or not 1<=landmarks<=64 or not 0<eigen_cutoff<1:raise ValidationError("invalid landmark/cutoff")
        if shots is not None and (type(shots)!=int or not 2<=shots<=4096):raise ValidationError("invalid shots")
        self.landmarks=landmarks;self.seed=seed;self.shots=shots;self.eigen_cutoff=eigen_cutoff
        self.fitted=False
    def fit(self,circuits):
        a=list(circuits)
        if not self.landmarks<=len(a)<=128:raise ResourceLimitExceeded("training circuit limit")
        self.indices=np.sort(np.random.default_rng(self.seed).choice(len(a),size=self.landmarks,replace=False))
        self._landmarks=[a[i].copy() for i in self.indices]
        r=fidelity_kernel(self._landmarks) if self.shots is None else shot_kernel(self._landmarks,shots=self.shots,seed=self.seed)
        w=(r["kernel"]+r["kernel"].T)/2;vals,vec=np.linalg.eigh(w);keep=vals>self.eigen_cutoff
        if not np.any(keep):raise ValidationError("empty positive spectrum")
        self.factor=vec[:,keep]/np.sqrt(vals[keep]);self.eigenvalues=vals
        self.fit_pairs=self.landmarks*(self.landmarks-1)//2;self.fit_shots=0 if self.shots is None else r["shots"]
        self.fitted=True;return self
    def transform(self,circuits,*,seed_offset=10000):
        if not self.fitted:raise ValidationError("fit landmarks first")
        a=list(circuits)
        if not a or len(a)*self.landmarks>8192:raise ResourceLimitExceeded("feature pair budget")
        r=fidelity_kernel(a,self._landmarks) if self.shots is None else shot_kernel(a,self._landmarks,shots=self.shots,seed=self.seed+seed_offset,max_circuits=8192,max_total_shots=2_000_000)
        z=r["kernel"]@self.factor
        return {"features":z,"pairs":len(a)*self.landmarks,"shots":0 if self.shots is None else r["shots"],"rank":z.shape[1],"landmark_indices":self.indices.copy()}

def heldout_nystrom(X,y,*,landmarks=4,seed=0,shots=None):
    """Seeded stratified training/test split, train-only scaling and landmarks;
    compare same ridge regularization on approximated/exact fidelity and RBF.
    """
    x=np.asarray(X,float);y=np.asarray(y)
    if x.ndim!=2 or not 12<=len(x)<=64 or not 1<=x.shape[1]<=6 or not np.isfinite(x).all() or y.shape!=(len(x),) or not np.isin(y,[0,1]).all():raise ValidationError("bounded binary dataset")
    rng=np.random.default_rng(seed);tr=[];te=[]
    for cls in (0,1):
        v=rng.permutation(np.flatnonzero(y==cls))
        if len(v)<6:raise ValidationError("each class needs six rows")
        n=max(2,len(v)//4);tr.extend(v[n:]);te.extend(v[:n])
    tr=np.asarray(tr);te=np.asarray(te)
    prep=PreprocessingGraph().fit(x,train_indices=tr);z=prep.transform(x)
    a=[angle_map(z[i]) for i in tr];b=[angle_map(z[i]) for i in te]
    model=NystromQuantum(landmarks,seed=seed,shots=shots).fit(a)
    u=model.transform(a,seed_offset=10000);v=model.transform(b,seed_offset=20000)
    approx=u["features"]@u["features"].T;cross=v["features"]@u["features"].T
    exact=fidelity_kernel(a)["kernel"];ref=fidelity_kernel(b,a)["kernel"]
    def rbf(x,y):
        return np.exp(-np.sum((x[:,None,:]-y[None,:,:])**2,axis=2)/x.shape[1])
    def score(k,t):
        pred=np.clip(t@np.linalg.solve(k+.1*np.eye(len(k)),y[tr]),0,1)
        return binary_metrics(y[te],pred)
    return {"train_indices":tr.tolist(),"test_indices":te.tolist(),"landmark_global_indices":tr[model.indices].tolist(),
            "approx_metrics":score(approx,cross),"exact_metrics":score(exact,ref),"classical_rbf_metrics":score(rbf(z[tr],z[tr]),rbf(z[te],z[tr])),
            "train_relative_error":float(np.linalg.norm(approx-exact)/max(np.linalg.norm(exact),1e-15)),
            "cross_relative_error":float(np.linalg.norm(cross-ref)/max(np.linalg.norm(ref),1e-15)),
            "approx_pairs":model.fit_pairs+u["pairs"]+v["pairs"],"approx_shots":model.fit_shots+u["shots"]+v["shots"],
            "reference_pairs":len(tr)**2+len(tr)*len(te),"seed":seed,"scope":"fixed ridge penalty, local seeded reference; not tuned production benchmark"}
