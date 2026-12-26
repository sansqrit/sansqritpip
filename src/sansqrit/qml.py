"""Bounded quantum ML evaluation against a leakage-controlled classical baseline."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .errors import ValidationError, ResourceLimitExceeded
from .quantum.variational import zz_feature_map
from .emulator import Emulator

@dataclass
class KernelExperiment:
    quantum_accuracy: float
    classical_accuracy: float
    quantum_confusion: list[list[int]]
    classical_confusion: list[list[int]]
    train_indices: list[int]
    test_indices: list[int]
    quantum_predictions: list
    classical_predictions: list
    classes: list
    metadata: dict

def kernel_experiment(X,y,*,test_fraction=.25,seed=0,reg=.01,reps=1,max_samples=256,max_features=10):
    """Binary quantum fidelity kernel ridge vs RBF kernel ridge, one stratified holdout.

    Standardization is fit on train only. Results are educational, not a quantum
    advantage test; both methods execute on classical hardware.
    """
    X=np.asarray(X,dtype=float);y=np.asarray(y)
    if X.ndim!=2 or y.ndim!=1 or len(y)!=len(X) or not np.isfinite(X).all() or X.shape[1]<1:
        raise ValidationError("finite rectangular features and aligned labels required")
    if len(X)>max_samples or X.shape[1]>max_features or max_features>12:
        raise ResourceLimitExceeded("quantum kernel experiment exceeds configured budget")
    if not 0<test_fraction<1 or reg<=0 or not 1<=reps<=10:
        raise ValidationError("invalid holdout or kernel settings")
    classes=np.unique(y)
    if len(classes)!=2:raise ValidationError("binary labels required")
    rng=np.random.default_rng(seed);train=[];test=[]
    for cls in classes:
        idx=np.flatnonzero(y==cls);rng.shuffle(idx)
        if len(idx)<2:raise ValidationError("each class must have two samples")
        k=max(1,min(len(idx)-1,round(len(idx)*test_fraction)))
        test.extend(idx[:k]);train.extend(idx[k:])
    train=np.asarray(sorted(train));test=np.asarray(sorted(test))
    mu=X[train].mean(0);scale=X[train].std(0);scale[scale==0]=1
    Z=(X-mu)/scale
    t=(y[train]==classes[1]).astype(float)*2-1
    em=Emulator(max_dense_bytes=64*1024**2)
    fm=zz_feature_map(X.shape[1],reps)
    states=np.stack([em.state(fm(z),backend="dense")[0] for z in Z])
    qtrain=np.abs(states[train].conj()@states[train].T)**2
    qtest=np.abs(states[test].conj()@states[train].T)**2
    def rbf(A,B):
        d=((A[:,None,:]-B[None,:,:])**2).sum(2);return np.exp(-d/max(1,X.shape[1]))
    def predict(K,L):
        return classes[(L@np.linalg.solve(K+reg*np.eye(len(train)),t)>=0).astype(int)]
    qp=predict(qtrain,qtest);cp=predict(rbf(Z[train],Z[train]),rbf(Z[test],Z[train]))
    def confusion(p):return [[int(sum((y[test]==a)&(p==b))) for b in classes] for a in classes]
    return KernelExperiment(float(np.mean(qp==y[test])),float(np.mean(cp==y[test])),confusion(qp),confusion(cp),train.tolist(),test.tolist(),qp.tolist(),cp.tolist(),classes.tolist(),{"seed":seed,"reps":reps,"regularization":reg,"maturity":"educational","baseline":"RBF kernel ridge","hardware":"classical simulator","split":"stratified train-only preprocessing"})

class QuantumKernelModel:
    """Bounded fidelity kernel ridge classifier or regressor with explicit train-only fitting."""
    def __init__(self, *, task="classification",reg=.01,reps=1,max_samples=256,max_features=10):
        if task not in {"classification","regression"} or not np.isfinite(reg) or reg<=0 or not isinstance(reps,int) or not 1<=reps<=10 or not 1<=max_features<=12 or not 1<=max_samples<=1024:
            raise ValidationError("invalid model configuration")
        self.task=task;self.reg=reg;self.reps=reps;self.max_samples=max_samples;self.max_features=max_features
    def _x(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or min(X.shape)<1 or len(X)>self.max_samples or X.shape[1]>self.max_features or not np.isfinite(X).all():raise ValidationError("invalid or oversized feature matrix")
        return X
    def _encode(self,X):
        if X.shape[1]!=len(self.mean_):raise ValidationError("feature count mismatch")
        fm=zz_feature_map(X.shape[1],self.reps);em=Emulator(max_dense_bytes=64*1024**2)
        return np.stack([em.state(fm(z),backend="dense")[0] for z in (X-self.mean_)/self.scale_])
    def fit(self,X,y):
        X=self._x(X);y=np.asarray(y)
        if y.ndim!=1 or len(y)!=len(X):raise ValidationError("labels mismatch")
        self.mean_=X.mean(0);self.scale_=X.std(0);self.scale_[self.scale_==0]=1
        if self.task=="classification":
            self.classes_,indices=np.unique(y,return_inverse=True)
            if len(self.classes_)<2:raise ValidationError("at least two classes required")
            target=np.eye(len(self.classes_))[indices]
        else:
            target=np.asarray(y,float)
            if not np.isfinite(target).all():raise ValidationError("nonfinite targets")
        self.states_=self._encode(X)
        K=np.abs(self.states_.conj()@self.states_.T)**2
        self.alpha_=np.linalg.solve(K+self.reg*np.eye(len(K)),target)
        return self
    def predict(self,X):
        if not hasattr(self,"alpha_"):raise ValidationError("fit model first")
        Z=self._encode(self._x(X));scores=np.abs(Z.conj()@self.states_.T)**2@self.alpha_
        return self.classes_[np.argmax(scores,axis=1)] if self.task=="classification" else scores

def angle_map(values,*,reps=1):
    """Reuploaded Ry angles interleaved with nearest-neighbor entanglement."""
    from .quantum.circuit_ir import CircuitIR
    v=np.asarray(values,float)
    if v.ndim!=1 or not 1<=len(v)<=500 or not np.isfinite(v).all() or not isinstance(reps,int) or not 1<=reps<=100:raise ValidationError("invalid angle map")
    c=CircuitIR(len(v))
    for _ in range(reps):
        for q,a in enumerate(v):c.ry(float(a),q)
        for q in range(len(v)-1):c.cx(q,q+1)
    return c

def time_windows(values,window,horizon=1):
    """Chronological supervised windows; split by time before fitting preprocessing."""
    v=np.asarray(values,float)
    if v.ndim not in {1,2} or not np.isfinite(v).all() or not isinstance(window,int) or not isinstance(horizon,int) or min(window,horizon)<1 or len(v)<window+horizon or len(v)*window>2_000_000:raise ValidationError("invalid time windows")
    return np.stack([v[i:i+window] for i in range(len(v)-window-horizon+1)]),v[window+horizon-1:].copy()

def project_kernel_psd(matrix,tolerance=1e-10):
    """PSD projection for a symmetric finite Gram matrix; reports correction size."""
    a=np.asarray(matrix,float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or len(a)>2048 or not np.isfinite(a).all() or not np.allclose(a,a.T):raise ValidationError("expected symmetric bounded Gram matrix")
    eig,vec=np.linalg.eigh(a);result=(vec*np.maximum(eig,0))@vec.T
    return {"matrix":result,"min_eigenvalue":float(eig[0]),"negative_count":int((eig<-tolerance).sum()),"correction_norm":float(np.linalg.norm(result-a))}
