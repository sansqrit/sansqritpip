"""Explicit local capability checks and immutable, reproducible experiment records."""
from __future__ import annotations
from contextlib import closing
from dataclasses import asdict
import hashlib,json,sqlite3,math,platform
from importlib import metadata
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from .compiler_a10 import digest
from .quantum.circuit_ir import CircuitIR

BACKENDS={
"auto":("auto dispatch",True,True,None),
"dense":("statevector or trajectory",True,True,None),
"sparse":("sparse state",False,True,None),
"product":("separable factors",False,False,None),
"factor":("connected factors",False,False,None),
"dd":("weighted decision diagram",False,False,None),
"stabilizer":("Clifford tableau",False,False,None),
"mps":("truncated MPS; no certified error bound",False,False,None),
"gpu":("CuPy statevector",False,False,"cupy"),
}
def backend_manifest():
    return [{"backend":name,"representation":v[0],"dynamic_sampling":v[1],"expanded_amplitudes":v[2],"optional_dependency":v[3],"exact":name!="mps"} for name,v in BACKENDS.items()]

def preflight(emulator,c,*,backend="auto",shots=1024,return_amplitudes=False):
    emulator._validate(c)
    if backend not in BACKENDS:raise ValidationError("unsupported backend")
    if type(shots)!=int or not 0<shots<=emulator.max_shots:raise ValidationError("shots outside budget")
    dynamic=emulator._dynamic(c);rep,dyn,amps,dep=BACKENDS[backend]
    if dynamic and (not dyn or return_amplitudes):raise FeatureNotAvailableError("backend cannot execute requested dynamics")
    if return_amplitudes and not amps:raise FeatureNotAvailableError("backend cannot return expanded amplitudes")
    n=c.n_qubits
    if (backend=="dense" or dynamic) and n>emulator._dense_limit():raise ResourceLimitExceeded("dense memory preflight refused")
    gates=[i for i in c if i.is_gate]
    if backend=="product" and (any(len(i.qubits)!=1 and i.name!="SWAP" for i in gates) or n*shots>10_000_000):raise FeatureNotAvailableError("product eligibility/work bound")
    if backend=="stabilizer":
        if any(i.name not in {"I","X","Y","Z","H","S","Sdg","CNOT","CZ","SWAP"} for i in gates):raise FeatureNotAvailableError("unsupported non-Clifford gate")
        if shots*n*n>50_000_000:raise ResourceLimitExceeded("stabilizer work budget")
    if backend=="mps":
        b=emulator.max_bond_dim
        if any(len(i.qubits)>2 for i in gates):raise FeatureNotAvailableError("MPS accepts one/two-wire blocks")
        if 32*n*b*b>emulator.max_dense_bytes or shots*n*n*b*b>100_000_000:raise ResourceLimitExceeded("MPS work/memory bound")
    if backend=="gpu":
        from importlib.util import find_spec
        if find_spec("cupy") is None:raise FeatureNotAvailableError("CuPy unavailable")
        if n>emulator._dense_limit():raise ResourceLimitExceeded("GPU memory budget")
    return {"circuit_digest":digest(c),"backend":backend,"representation":rep,"qubits":n,"operations":len(c),"shots":shots,"dynamic":dynamic,"dense_scratch_estimate_bytes":64*(1<<n),"limits":{k:getattr(emulator,k) for k in ("max_qubits","max_support","max_dense_bytes","max_shots","max_operations","max_bond_dim","mps_cutoff")},"scope":"static eligibility; not a guarantee of memory, support, runtime, hardware availability or accuracy"}

def _json(d):
    return json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False)
def _hash(d):return hashlib.sha256(_json(d).encode()).hexdigest()
def environment():
    result={"python":platform.python_version(),"platform":platform.platform()}
    for pkg in ("sansqrit","numpy","scipy","cupy"):
        try:result[pkg]=metadata.version(pkg)
        except metadata.PackageNotFoundError:result[pkg]=None
    return result

class ExperimentStore:
    """Local content-addressed SQLite records; explicit seed and bounded payloads."""
    def __init__(self,path,*,max_payload=4<<20,max_records=10000):
        if not 1<=max_payload<=64<<20 or not 1<=max_records<=100000:raise ValidationError("invalid store limits")
        self.path=str(path);self.max_payload=max_payload;self.max_records=max_records
        with closing(sqlite3.connect(self.path)) as db, db:db.execute("CREATE TABLE IF NOT EXISTS experiments (digest TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    def record(self,emulator,c,*,backend="auto",shots=1024,seed=0):
        if type(seed)!=int or seed<0:raise ValidationError("explicit nonnegative seed required")
        report=preflight(emulator,c,backend=backend,shots=shots)
        result=emulator.run(c,backend=backend,shots=shots,seed=seed)
        data={"schema":"sansqrit.experiment/1","circuit":c.to_dict(),"preflight":report,"environment":environment(),"seed":seed,"result":{"backend":result.backend,"exact":result.exact,"counts":result.counts}}
        payload=_json(data);key=_hash(data)
        if len(payload.encode())>self.max_payload:raise ResourceLimitExceeded("record payload budget")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM experiments WHERE digest=?",(key,)).fetchone() and db.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]>=self.max_records:raise ResourceLimitExceeded("record count budget")
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,payload))
        return key
    def load(self,key):
        with closing(sqlite3.connect(self.path)) as db, db:
            row=db.execute("SELECT length(CAST(payload AS BLOB)), CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END FROM experiments WHERE digest=?",(self.max_payload,key)).fetchone()
        if row is None:raise KeyError(key)
        if row[0]>self.max_payload:raise ResourceLimitExceeded("record payload budget")
        data=json.loads(row[1])
        if _hash(data)!=key:raise ValidationError("experiment integrity failure")
        return data
    def replay(self,key,*,strict_environment=True):
        from .emulator import Emulator
        d=self.load(key)
        if strict_environment and d["environment"]!=environment():raise ValidationError("environment mismatch")
        p=d["preflight"];c=CircuitIR.from_dict(d["circuit"])
        if digest(c)!=p["circuit_digest"]:raise ValidationError("circuit digest mismatch")
        r=Emulator(**p["limits"]).run(c,backend=p["backend"],shots=p["shots"],seed=d["seed"])
        observed={"backend":r.backend,"exact":r.exact,"counts":r.counts}
        return {"digest":key,"matches":observed==d["result"],"observed":observed,"expected":d["result"],"scope":"seeded local replay, not cross-platform guarantee"}
