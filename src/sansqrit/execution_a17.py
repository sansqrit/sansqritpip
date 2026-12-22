"""Resource-checked local sampler/observer, reproducible snapshots and async jobs.
No credential use, provider network submission, or hard thread interruption.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from threading import RLock,Event
from uuid import uuid4
from copy import deepcopy
import hashlib,json,time,math,platform
import numpy as np
import scipy
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from .emulator import Emulator
from .backend_a12 import preflight,backend_manifest
from .compiler import _copy_validated
from .compiler_a10 import digest
from .resource_a13 import support_report
from .quantum.observables import PauliSum
from .quantum.primitives import Estimator

def _sha(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def checked_preflight(c,*,backend="auto",shots=1024,emulator=None,return_amplitudes=False):
    em=emulator or Emulator();c=_copy_validated(c)
    r=preflight(em,c,backend=backend,shots=shots,return_amplitudes=return_amplitudes)
    # Gate-size bounds for actual underlying kernels. Sparse multi-control
    # direct path avoids building their dense matrix. Dynamic uses reference.
    for i in c:
        if not i.is_gate:continue
        k=len(i.qubits);entries=1<<(2*k)
        if backend in ("dd","gpu") and (k>5 or entries>em.engine.max_block_entries):raise ResourceLimitExceeded("backend local block bound")
        if backend in ("dense","sparse") and not r["dynamic"] and entries>em.engine.max_block_entries:
            if not (backend=="sparse" and i.name in ("MCX","MCZ","C3X","C4X")):raise ResourceLimitExceeded("matrix backend block bound")
        if r["dynamic"] and k>8:raise ResourceLimitExceeded("checked dynamic local block width")
    if backend=="factor":
        s=support_report(c)
        if max(len(x["qubits"]) for x in s["components"])>14 or sum(16*(1<<len(x["qubits"])) for x in s["components"])>em.max_dense_bytes:raise ResourceLimitExceeded("conservative factor component bound")
        if c.n_qubits*shots>10_000_000:raise ResourceLimitExceeded("factor sampling bound")
    if backend=="gpu":
        from .gpu_typed import available
        if not available():raise FeatureNotAvailableError("compatible CUDA device unavailable")
    r["capability_snapshot"]=next(d for d in backend_manifest() if d["backend"]==backend)
    return r

def select_method(c,*,shots=1024,emulator=None,allow_approximate=False):
    """Use structural upper bounds and explicit admissibility, not a speed promise."""
    em=emulator or Emulator();c=_copy_validated(c);priority=[]
    if em._dynamic(c):priority=["dense"]
    else:
        structural=support_report(c)
        if all(not i.is_gate or len(i.qubits)==1 or i.name=="SWAP" for i in c):priority.append("product")
        if all(not i.is_gate or i.name in {"I","X","Y","Z","H","S","Sdg","CNOT","CZ","SWAP"} for i in c):priority.append("stabilizer")
        if structural["peak_support_upper_bound"]<=em.max_support:priority.append("sparse")
        priority+=["factor","dense","dd"]
        if allow_approximate:priority.append("mps")
    records=[]
    for name in priority:
        try:records.append({"backend":name,"eligible":True,"preflight":checked_preflight(c,backend=name,shots=shots,emulator=em)})
        except (ValidationError,FeatureNotAvailableError,ResourceLimitExceeded) as e:records.append({"backend":name,"eligible":False,"reason":str(e)})
    selected=next((x["backend"] for x in records if x["eligible"]),None)
    if selected is None:raise ResourceLimitExceeded("no eligible checked backend")
    return {"selected":selected,"candidates":records,"scope":"structural eligibility heuristic; not a measured crossover or guaranteed dynamic work bound"}

def sample(c,*,backend="auto",shots=1024,seed=0,max_latency=None,emulator=None):
    em=emulator or Emulator();c=_copy_validated(c)
    if type(seed)!=int or seed<0 or max_latency is not None and (not math.isfinite(max_latency) or max_latency<=0):raise ValidationError("sample settings")
    b=select_method(c,shots=shots,emulator=em)["selected"] if backend=="auto" else backend
    p=checked_preflight(c,backend=b,shots=shots,emulator=em)
    t=time.perf_counter();r=em.run(c,backend=b,shots=shots,seed=seed);elapsed=time.perf_counter()-t
    return {"counts":r.counts,"backend":r.backend,"requested":backend,"selected":b,"exact_representation":r.exact,"shots":shots,"seed":seed,"seconds":elapsed,"latency_budget":max_latency,"latency_within_budget":None if max_latency is None else elapsed<=max_latency,"provider_charge":0.0,"scope":"no remote provider charge; local compute and energy not priced; latency is measured post-run","preflight":p}

def observe(c,o,*,shots=None,seed=0,emulator=None):
    em=emulator or Emulator();c=_copy_validated(c)
    if not isinstance(o,PauliSum) or o.n_qubits!=c.n_qubits or any(not i.is_gate or i.condition for i in c):raise ValidationError("bound static circuit and matching Pauli observable")
    if c.n_qubits>min(12,em._dense_limit()) or len(o.terms)>256:raise ResourceLimitExceeded("observer dense/term bound")
    checked_preflight(c,backend="dense",shots=1 if shots is None else shots,emulator=em)
    r=Estimator(seed=seed).run(c,o,shots=shots);groups=len(o.qubitwise_commuting_groups())
    return {"value":r.values[0],"standard_error":r.std_errors[0],"shots_per_group":shots,"total_measurements":0 if shots is None else groups*shots,"groups":groups,"exact":r.exact,"scope":"dense Pauli estimator; sample error not hardware noise uncertainty"}

def batch_sample(circuits,*,shots=1024,seed=0,workers=2,backend="auto",max_circuits=128):
    from itertools import islice
    circs=list(islice(iter(circuits),max_circuits+1))
    if type(workers)!=int or not 1<=workers<=8 or not 1<=len(circs)<=max_circuits or type(seed)!=int or seed<0:raise ValidationError("batch bound")
    # Independent seeds per input preserve order and batch/sequential equivalence.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(sample,c,shots=shots,seed=seed+j,backend=backend) for j,c in enumerate(circs)]
        return [f.result() for f in fs]

def lock_experiment(c,*,backend="auto",shots=1024,seed=0):
    from . import __version__
    c=_copy_validated(c);result=sample(c,backend=backend,shots=shots,seed=seed)
    body={"schema":"sansqrit.lock/1","package":__version__,"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"platform":platform.system(),"machine":platform.machine(),"circuit":c.to_dict(),"circuit_digest":digest(c),"backend":result["selected"],"shots":shots,"seed":seed,"expected_counts":result["counts"]}
    return {"body":body,"sha256":_sha(body)}
def replay_lock(record,*,strict_environment=True):
    from . import __version__
    from .quantum.circuit_ir import CircuitIR
    b=record["body"]
    if _sha(b)!=record["sha256"] or b.get("schema")!="sansqrit.lock/1":raise ValidationError("lock integrity")
    match=(b["package"],b["python"],b["numpy"],b["scipy"],b["platform"],b["machine"])==(__version__,platform.python_version(),np.__version__,scipy.__version__,platform.system(),platform.machine())
    if strict_environment and not match:raise ValidationError("lock environment mismatch")
    c=CircuitIR.from_dict(b["circuit"])
    if digest(c)!=b["circuit_digest"]:raise ValidationError("lock circuit digest")
    r=sample(c,backend=b["backend"],shots=b["shots"],seed=b["seed"])
    return {"matches":r["counts"]==b["expected_counts"],"environment_matches":match,"expected":b["expected_counts"],"actual":r["counts"]}

class LocalJobs:
    """Thread-based job API with submitted/running/succeeded/failed/cancelled states.
    Running cancellation is cooperative: request recorded and completed result discarded.
    Not an OS resource sandbox or remote provider manager.
    """
    def __init__(self,*,workers=2,max_jobs=128,executor=None):
        if type(workers)!=int or not 1<=workers<=8 or type(max_jobs)!=int or not 1<=max_jobs<=10000:raise ValidationError("job limits")
        self.pool=ThreadPoolExecutor(max_workers=workers);self.max_jobs=max_jobs;self._run=executor or sample;self._lock=RLock();self._jobs={};self.closed=False
    def submit(self,c,*,backend="auto",shots=1024,seed=0):
        c=_copy_validated(c);checked_preflight(c,backend=backend,shots=shots)
        with self._lock:
            if self.closed or len(self._jobs)>=self.max_jobs:raise ResourceLimitExceeded("job admission limit")
            key=uuid4().hex;self._jobs[key]={"id":key,"state":"submitted","history":["submitted"],"cancel_requested":False,"result":None,"error":None}
            def run():
                with self._lock:
                    j=self._jobs[key]
                    if j["cancel_requested"]:return
                    self._state(j,"running")
                try:r=self._run(c,backend=backend,shots=shots,seed=seed)
                except Exception as e:
                    with self._lock:
                        if j["cancel_requested"]:self._state(j,"cancelled")
                        else:j["error"]={"type":type(e).__name__};self._state(j,"failed")
                else:
                    with self._lock:
                        if j["cancel_requested"]:self._state(j,"cancelled")
                        else:j["result"]=r;self._state(j,"succeeded")
            self._jobs[key]["future"]=self.pool.submit(run)
            return key
    def _state(self,j,s):j["state"]=s;j["history"].append(s)
    def get(self,key):
        with self._lock:return deepcopy({k:v for k,v in self._jobs[key].items() if k!="future"})
    def cancel(self,key):
        with self._lock:
            j=self._jobs[key]
            if j["state"] in ("succeeded","failed","cancelled"):return self.get(key)
            j["cancel_requested"]=True
            if j["state"]=="submitted":
                j["future"].cancel();self._state(j,"cancelled")
            return self.get(key)
    def wait(self,key,timeout=None):
        with self._lock:f=self._jobs[key]["future"]
        from concurrent.futures import CancelledError
        try:f.result(timeout=timeout)
        except CancelledError:pass
        return self.get(key)
    def close(self):
        with self._lock:self.closed=True
        self.pool.shutdown(wait=True)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def adaptive_observe(c,o,*,total_shots=4096,pilot_shots=32,seed=0):
    """Bounded CPU adaptive independent-Pauli shot allocation. Pilot is
    excluded from final estimate to avoid adaptive stopping bias.
    Each term receives >=2 final shots; pilot variability sets allocation.
    """
    from .quantum.simulator import StatevectorSimulator
    c=_copy_validated(c)
    if not isinstance(o,PauliSum) or o.n_qubits!=c.n_qubits or not 1<=len(o.terms)<=128 or not c.is_bound() or any(not i.is_gate or i.condition for i in c):raise ValidationError("bound static circuit and finite observable")
    if c.n_qubits>10 or any(not math.isfinite(v) for v in o.terms.values()):raise ResourceLimitExceeded("adaptive estimator bounds")
    k=len(o.terms)
    if type(total_shots)!=int or type(pilot_shots)!=int or not 2<=pilot_shots<=4096 or not k*(pilot_shots+2)<=total_shots<=1_000_000 or type(seed)!=int or seed<0:raise ValidationError("adaptive shot budget")
    checked_preflight(c,backend="dense",shots=1)
    psi=StatevectorSimulator(max_qubits=10).statevector(c)
    rng=np.random.default_rng(seed);labels=sorted(o.terms)
    coeff=np.array([o.terms[k] for k in labels])
    means=np.array([PauliSum(c.n_qubits,{k:1.}).expectation(psi) for k in labels])
    prob=np.clip((1+means)/2,0,1)
    pilot=rng.binomial(pilot_shots,prob);pilot_means=2*pilot/pilot_shots-1
    # Nonzero variance floor keeps under-sampled terms represented.
    score=np.abs(coeff)*np.sqrt(np.maximum(1-pilot_means**2,1/pilot_shots))
    score/=score.sum()
    spare=total_shots-k*(pilot_shots+2)
    frac=score*spare;alloc=np.floor(frac).astype(int)+2
    for j in np.argsort(-(frac-np.floor(frac)),kind="stable")[:spare-int(np.floor(frac).sum())]:alloc[j]+=1
    final=rng.binomial(alloc,prob);estimate=2*final/alloc-1
    var=np.maximum(0.,1-estimate**2)/(alloc-1)
    return {"value":float(coeff@estimate),"standard_error":float(np.sqrt((coeff**2)@var)),"ideal_reference":float(coeff@means),"pilot_shots":pilot_shots*k,"final_shots":int(alloc.sum()),"total_shots":total_shots,"allocation":dict(zip(labels,map(int,alloc))),"scope":"independent simulated Pauli measurements; pilot excluded, no hardware or training advantage claim"}
