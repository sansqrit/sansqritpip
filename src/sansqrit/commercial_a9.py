"""Reproducible bounded commercial benchmark, including classical comparator."""
from time import perf_counter
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.variational import qaoa_maxcut
from .qml import kernel_experiment

def maxcut_benchmark(n,edges,*,seed=0,shots=1024,maxiter=40):
    if type(n)!=int or not 2<=n<=14:raise ResourceLimitExceeded("benchmark limited to 2..14 nodes")
    edges=[tuple(e) for e in edges]
    if not edges or any(len(e) not in (2,3) or not all(type(q)==int and 0<=q<n for q in e[:2]) or e[0]==e[1] or (len(e)==3 and (not np.isfinite(e[2]) or e[2]<0)) for e in edges):raise ValidationError("invalid weighted graph")
    def score(k):return sum((e[2] if len(e)==3 else 1) for e in edges if (k>>e[0]&1)!=(k>>e[1]&1))
    t=perf_counter();best=max(range(1<<n),key=score);opt=score(best);classical_time=perf_counter()-t
    t=perf_counter();r=qaoa_maxcut(n,edges,seed=seed,shots=shots,maxiter=maxiter);elapsed=perf_counter()-t
    return {'workload':'weighted graph partitioning','classical_objective':opt,'classical_seconds':classical_time,'classical_bits':format(best,f'0{n}b'),'qaoa_result':r,'qaoa_seconds':elapsed,'seed':seed,'shots':shots,'execution':'classical simulation, not hardware advantage'}

def classification_benchmark(X,y,*,seed=0):
    t=perf_counter();r=kernel_experiment(X,y,seed=seed);seconds=perf_counter()-t
    return {'quantum_accuracy':r.quantum_accuracy,'classical_accuracy':r.classical_accuracy,'delta':r.quantum_accuracy-r.classical_accuracy,'train_rows':len(r.train_indices),'test_rows':len(r.test_indices),'elapsed_seconds':seconds,'seed':seed,'execution':'classical simulation, held-out comparison'}

def paired_evaluation(actual,baseline,candidate):
    a=np.asarray(actual,float);b=np.asarray(baseline,float);c=np.asarray(candidate,float)
    if a.ndim!=1 or not len(a) or a.shape!=b.shape or a.shape!=c.shape or not np.isfinite([a,b,c]).all():raise ValidationError("aligned finite evaluation arrays required")
    eb=abs(a-b);ec=abs(a-c);delta=eb-ec
    return {'baseline_mae':float(eb.mean()),'candidate_mae':float(ec.mean()),'paired_improvement':float(delta.mean()),'paired_standard_error':float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else None,'n':len(a)}
