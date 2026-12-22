"""Leakage-safe preprocessing, consistent PSD projection and shot-kernel metrics."""
from dataclasses import dataclass
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .ml_tools import Standardizer,split_indices
from .quantum.simulator import StatevectorSimulator
from .qml_a9 import ShotExecutor

class PreprocessingGraph:
    """Train-only median imputation followed by optional standardization."""
    def fit(self,data,*,train_indices):
        x=np.asarray(data,float);idx=np.asarray(train_indices)
        if x.ndim!=2 or not x.size or np.isinf(x).any() or idx.ndim!=1 or not len(idx) or not np.issubdtype(idx.dtype,np.integer) or len(set(idx))!=len(idx) or np.any(idx<0) or np.any(idx>=len(x)):raise ValidationError("invalid training data or indices")
        train=x[idx]
        if np.any(np.isnan(train).all(0)):raise ValidationError("training column all missing")
        self.median=np.nanmedian(train,axis=0);self.scale=Standardizer().fit(np.where(np.isnan(train),self.median,train));return self
    def transform(self,data):
        x=np.asarray(data,float)
        if not hasattr(self,"median") or x.ndim!=2 or x.shape[1]!=len(self.median) or np.isinf(x).any():raise ValidationError("invalid or unfitted preprocessing data")
        return self.scale.transform(np.where(np.isnan(x),self.median,x))
    def to_dict(self):return {"schema":"sansqrit.preprocessing/1","median":self.median.tolist(),"standardizer":self.scale.to_dict()}
    @classmethod
    def from_dict(cls,d):
        if d.get("schema")!="sansqrit.preprocessing/1":raise ValidationError("invalid preprocessing schema")
        x=cls();x.median=np.asarray(d["median"],float);x.scale=Standardizer.from_dict(d["standardizer"])
        if x.median.shape!=x.scale.mean.shape or not np.isfinite(x.median).all():raise ValidationError("invalid median")
        return x
def temporal_group_split(times,groups,*,validation=.2,test=.2):
    # Strict groups must not straddle time split. No row silently dropped.
    t=np.asarray(times);g=np.asarray(groups)
    if t.ndim!=1 or g.shape!=t.shape or len(t)<3 or not np.issubdtype(t.dtype,np.number) or not np.isfinite(t).all():raise ValidationError("invalid timestamps/groups")
    order=np.argsort(t,kind="stable");parts=split_indices(len(t),validation=validation,test=test,temporal=True);r={k:order[v] for k,v in parts.items()}
    for a,b in (("train","validation"),("validation","test")):
        if t[r[a]].max()>=t[r[b]].min():raise ValidationError("equal timestamps straddle split")
    if any(set(g[r[a]])&set(g[r[b]]) for a,b in (("train","validation"),("validation","test"),("train","test"))):raise ValidationError("group leakage across temporal split")
    return r

class KernelPSD:
    """Train eigen-space clipping; apply the same positive projection to cross kernel."""
    def fit(self,train,tol=1e-10):
        k=np.asarray(train,float)
        if k.ndim!=2 or k.shape[0]!=k.shape[1] or not len(k) or len(k)>1024 or not np.isfinite(k).all() or not np.allclose(k,k.T) or tol<=0:raise ValidationError("invalid training kernel")
        s,u=np.linalg.eigh(k);mask=s>tol
        if not mask.any():raise ValidationError("zero positive eigenspace")
        self.before=s;self.after=np.maximum(s,0);self.v=u[:,mask];self.s=s[mask];return self
    def train_kernel(self):
        return (self.v*self.s)@self.v.T
    def cross_kernel(self,cross):
        a=np.asarray(cross,float)
        if a.ndim!=2 or a.shape[1]!=len(self.before) or not np.isfinite(a).all():raise ValidationError("invalid cross kernel")
        return (a@self.v)@self.v.T

def fidelity_kernel(circuits,other=None,*,shots=None,seed=0):
    a=list(circuits);b=a if other is None else list(other)
    if not a or not b or len(a)*len(b)>10000:raise ResourceLimitExceeded("kernel pair budget")
    n=a[0].n_qubits
    if n>12 or any(c.n_qubits!=n or not c.is_bound() or any(i.name in ("measure","reset") or i.condition for i in c) for c in a+b):raise ValidationError("static bound same-width circuits required")
    sim=StatevectorSimulator(max_qubits=12);A=np.stack([sim.statevector(c) for c in a]);B=A if other is None else np.stack([sim.statevector(c) for c in b]);K=np.clip(abs(A.conj()@B.T)**2,0,1)
    if shots is None:return {"kernel":K,"standard_errors":np.zeros_like(K),"shots":None,"mode":"exact"}
    if type(shots)!=int or not 2<=shots<=1000000:raise ValidationError("invalid shot budget")
    rng=np.random.default_rng(seed)
    if other is None:
        est=np.eye(len(a))
        for i in range(len(a)):
            for j in range(i+1,len(a)):est[i,j]=est[j,i]=rng.binomial(shots,K[i,j])/shots
    else:est=rng.binomial(shots,K)/shots
    return {"kernel":est,"standard_errors":np.sqrt(est*(1-est)/(shots-1)),"shots":shots,"mode":"binomial fidelity sampling reference, not circuit execution"}

def binary_metrics(actual,scores,threshold=.5):
    y=np.asarray(actual);s=np.asarray(scores,float)
    if y.ndim!=1 or s.shape!=y.shape or not np.isin(y,[0,1]).all() or not np.isfinite(s).all() or np.any(s<0) or np.any(s>1) or not 0<=threshold<=1 or len(np.unique(y))!=2:raise ValidationError("binary labels and probability scores required")
    pred=s>=threshold;tp=np.sum(pred&(y==1));fp=np.sum(pred&(y==0));fn=np.sum(~pred&(y==1));tn=np.sum(~pred&(y==0))
    from scipy.stats import rankdata
    n1=np.sum(y);n0=len(y)-n1;auc=(rankdata(s)[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
    return {"accuracy":float((tp+tn)/len(y)),"f1":float(2*tp/max(1,2*tp+fp+fn)),"auc":float(auc),"brier":float(np.mean((s-y)**2)),"confusion":[[int(tn),int(fp)],[int(fn),int(tp)]]}
def regression_metrics(actual,predictions):
    a=np.asarray(actual,float);p=np.asarray(predictions,float)
    if a.ndim!=1 or not len(a) or p.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(p).all():raise ValidationError("invalid regression arrays")
    d=p-a;return {"mae":float(np.mean(abs(d))),"rmse":float(np.sqrt(np.mean(d*d))),"mean_error":float(d.mean()),"n":len(a)}

def drift_alert(reference,current,*,threshold=2.0,backend="offline-reference",version="1"):
    from .qml_a9 import drift_report
    if not np.isfinite(threshold) or threshold<=0 or not backend or not version:raise ValidationError("invalid drift configuration")
    r=drift_report(reference,current);shift=r["standardized_shift"];r.update({"threshold":threshold,"alert":bool(np.any(abs(shift)>threshold)),"flagged_features":np.flatnonzero(abs(shift)>threshold).tolist(),"backend":backend,"version":version});return r
def adaptive_z(executor,c,qubits,*,half_width=.15,alpha=.05,batch=100,max_shots=10000,seed=0):
    """Use independent shot batches and union-bound Hoeffding checkpoint confidence."""
    from .ml_tools import adaptive_expectation
    qs=tuple(qubits)
    if len(set(qs))!=len(qs) or any(type(q)!=int or not 0<=q<c.n_qubits for q in qs):raise ValidationError("invalid observable support")
    calls=0
    def sample(n):
        nonlocal calls
        counts=executor.run(c,n,seed+calls);calls+=1
        return np.array([(-1)**sum(int(k[-q-1]) for q in qs) for k,v in counts.items() for _ in range(v)])
    r=adaptive_expectation(sample,half_width=half_width,alpha=alpha,batch=batch,max_shots=max_shots);r["calls"]=calls;return r
def gradient_batch(executor,builder,parameter_rows,*,qubits,shots=1024,seed=0):
    from .qml_a9 import parameter_shift
    rows=np.asarray(parameter_rows,float)
    if rows.ndim!=2 or not 1<=len(rows)<=128 or not 1<=rows.shape[1]<=128 or not np.isfinite(rows).all():raise ValidationError("invalid gradient batch")
    results=[parameter_shift(executor,builder,row,qubits=qubits,shots=shots,seed=seed+i*2*rows.shape[1]) for i,row in enumerate(rows)]
    return {"gradients":np.stack([r["gradient"] for r in results]),"standard_errors":[r["standard_errors"] for r in results],"shots":sum(r["shots"] for r in results),"circuits":sum(r["circuits"] for r in results)}
