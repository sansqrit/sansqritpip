"""Reproducible leakage-resistant dataset splits and bounded kernel approximation."""
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded

def split_indices(n,*,validation=.2,test=.2,seed=0,groups=None,temporal=False):
    if type(n)!=int or n<3 or not 0<validation<1 or not 0<test<1 or validation+test>=1:raise ValidationError("invalid split")
    if temporal and groups is not None:raise ValidationError("combined temporal/group splitting requires explicit policy")
    rng=np.random.default_rng(seed)
    if groups is not None:
        g=np.asarray(groups)
        if g.shape!=(n,):raise ValidationError("group count mismatch")
        units=rng.permutation(np.unique(g))
        if len(units)<3:raise ValidationError("need at least three groups")
        index=lambda u:np.flatnonzero(np.isin(g,u))
    else:
        units=np.arange(n) if temporal else rng.permutation(n);index=lambda u:np.asarray(u,int)
    N=len(units);nt=max(1,round(test*N));nv=max(1,round(validation*N))
    if nt+nv>=N:raise ValidationError("empty training split")
    return {"train":index(units[:N-nt-nv]),"validation":index(units[N-nt-nv:N-nt]),"test":index(units[N-nt:])}

class Standardizer:
    def fit(self,X):
        a=np.asarray(X,float)
        if a.ndim!=2 or not a.size or not np.isfinite(a).all():raise ValidationError("finite feature matrix")
        self.mean=a.mean(0);s=a.std(0);self.scale=np.where(s>0,s,1.);return self
    def transform(self,X):
        a=np.asarray(X,float)
        if not hasattr(self,"mean") or a.ndim!=2 or a.shape[1]!=len(self.mean) or not np.isfinite(a).all():raise ValidationError("invalid features or unfitted")
        return (a-self.mean)/self.scale
    def to_dict(self):return {"mean":self.mean.tolist(),"scale":self.scale.tolist()}
    @classmethod
    def from_dict(cls,d):
        x=cls();x.mean=np.asarray(d["mean"],float);x.scale=np.asarray(d["scale"],float)
        if x.mean.ndim!=1 or x.mean.shape!=x.scale.shape or not np.isfinite(x.mean).all() or not np.isfinite(x.scale).all() or np.any(x.scale<=0):raise ValidationError("invalid standardizer")
        return x

def nystrom_features(cross,landmark_kernel,*,tolerance=1e-10):
    """Feature approximation C W^(-1/2), same landmark mapping for held-out rows."""
    a,w=np.asarray(cross,float),np.asarray(landmark_kernel,float)
    if w.ndim!=2 or w.shape[0]!=w.shape[1] or a.ndim!=2 or a.shape[1]!=len(w) or not np.isfinite(a).all() or not np.isfinite(w).all() or not np.allclose(w,w.T) or not np.isfinite(tolerance) or tolerance<=0:raise ValidationError("invalid Nystrom inputs")
    if len(w)>256 or a.size>1000000:raise ResourceLimitExceeded("Nystrom budget")
    vals,vec=np.linalg.eigh(w)
    if vals.min()<-tolerance:raise ValidationError("landmark kernel not PSD")
    good=vals>tolerance
    if not np.any(good):raise ValidationError("landmark rank zero")
    return a@(vec[:,good]/np.sqrt(vals[good]))

def amplitude_circuit(values,*,max_qubits=5):
    from .quantum.textbook import state_preparation_unitary
    from .quantum.circuit_ir import CircuitIR
    v=np.asarray(values,complex)
    if v.ndim!=1 or not np.isfinite(v).all() or not v.size or np.linalg.norm(v)==0:raise ValidationError("finite nonzero amplitude vector")
    n=v.size.bit_length()-1
    if 1<<n!=v.size or n<1 or n>min(5,max_qubits):raise ResourceLimitExceeded("amplitude prep dimension must be a supported power of two")
    return CircuitIR(n).append("unitary",tuple(reversed(range(n))),matrix=state_preparation_unitary(v))

def projected_features(circuits,observables,*,max_circuits=256):
    """Exact local Pauli expectation feature map, bounded statevector."""
    from .quantum.simulator import StatevectorSimulator
    from .quantum.observables import PauliSum
    circuits=list(circuits);obs=list(observables)
    if not circuits or len(circuits)>max_circuits or not obs or len(obs)>256:raise ResourceLimitExceeded("projected kernel budget")
    n=circuits[0].n_qubits
    if n>12 or any(c.n_qubits!=n or not c.is_bound() or any(not i.is_gate or i.condition for i in c) for c in circuits) or any(not isinstance(o,PauliSum) or o.n_qubits!=n for o in obs):raise ValidationError("incompatible projected feature inputs")
    sim=StatevectorSimulator(max_qubits=12);out=[]
    for c in circuits:
        v=sim.statevector(c);out.append([o.expectation(v) for o in obs])
    return np.asarray(out)

def projected_kernel(x,y=None,*,gamma=1.0):
    a=np.asarray(x,float);b=a if y is None else np.asarray(y,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(gamma) or gamma<=0:raise ValidationError("invalid projected kernel")
    if len(a)*len(b)>1_000_000:raise ResourceLimitExceeded("kernel size budget")
    d=np.maximum(0,np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*a@b.T)
    return np.exp(-gamma*d)

def kernel_alignment(kernel,labels):
    """Centered kernel-target alignment for caller-provided training labels."""
    k=np.asarray(kernel,float);y=np.asarray(labels,float)
    if k.ndim!=2 or k.shape[0]!=k.shape[1] or y.shape!=(len(k),) or not np.isfinite(k).all() or not np.isfinite(y).all() or not np.allclose(k,k.T):raise ValidationError("invalid alignment input")
    if len(k)>1024:raise ResourceLimitExceeded("alignment budget")
    q=k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean();z=y-y.mean();t=np.outer(z,z);den=np.linalg.norm(q)*np.linalg.norm(t)
    if not den:raise ValidationError("degenerate kernel or labels")
    return float(np.sum(q*t)/den)

def adaptive_expectation(sample,*,half_width=.05,alpha=.05,batch=100,max_shots=10000):
    """Bounded +/-1 expectation estimation using union-bound Hoeffding checkpoints."""
    if not callable(sample) or not 0<half_width<1 or not 0<alpha<1 or type(batch)!=int or type(max_shots)!=int or not 1<=batch<=max_shots<=1000000:raise ValidationError("invalid shot budget")
    checks=(max_shots+batch-1)//batch;n=0;total=0.
    while n<max_shots:
        take=min(batch,max_shots-n);a=np.asarray(sample(take),float)
        if a.shape!=(take,) or not np.isin(a,[-1,1]).all():raise ValidationError("sampler must return +/-1 outcomes")
        total+=a.sum();n+=take
        radius=np.sqrt(2*np.log(2*checks/alpha)/n)
        if radius<=half_width:break
    return {"expectation":float(total/n),"shots":n,"half_width_bound":float(radius),"target_met":bool(radius<=half_width),"confidence":1-alpha,"assumption":"independent identically distributed +/-1 samples"}

def projected_experiment(features,labels,*,seed=0,gamma=1.,ridge=.01):
    """Binary projected quantum kernel vs linear ridge baseline on same split.
    Fixed hyperparameters; no fit on test data. Exact local circuit simulation.
    """
    from .quantum import PauliSum
    from .qml import angle_map
    X=np.asarray(features,float);y=np.asarray(labels)
    if X.ndim!=2 or not 10<=len(X)<=128 or not 1<=X.shape[1]<=8 or y.shape!=(len(X),) or not np.isfinite(X).all() or len(np.unique(y))!=2 or not np.isfinite(ridge) or ridge<=0:raise ValidationError("invalid binary projected QML fixture")
    parts=split_indices(len(X),seed=seed);train=parts["train"];test=parts["test"]
    classes=np.unique(y)
    if len(np.unique(y[train]))!=2:raise ValidationError("training split lacks a class")
    scale=Standardizer().fit(X[train]);Z=scale.transform(X)
    n=X.shape[1];obs=[PauliSum(n,{"I"*(n-1-q)+"Z"+"I"*q:1}) for q in range(n)]
    z=projected_features([angle_map(row) for row in Z],obs);target=np.where(y==classes[1],1.,-1.)
    k=projected_kernel(z[train],gamma=gamma);cross=projected_kernel(z[test],z[train],gamma=gamma)
    qt=cross@np.linalg.solve(k+ridge*np.eye(len(train)),target[train])
    tr=np.c_[np.ones(len(train)),Z[train]];te=np.c_[np.ones(len(test)),Z[test]]
    base=te@np.linalg.solve(tr.T@tr+ridge*np.eye(tr.shape[1]),tr.T@target[train])
    return {"projected_accuracy":float(np.mean((qt>=0)==(target[test]>=0))),"linear_baseline_accuracy":float(np.mean((base>=0)==(target[test]>=0))),"split":{k:v.tolist() for k,v in parts.items()},"circuit_evaluations":len(Z),"qubits":n,"seed":seed,"gamma":gamma,"ridge":ridge,"mode":"exact statevector; fixed hyperparameters; no advantage claim"}
