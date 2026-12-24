"""Scoped additional research/administrative workflows, with explicitly stated baselines."""
import math,os,shutil,subprocess,tempfile,time,hmac
from pathlib import Path
import numpy as np
from ..errors import ValidationError,FeatureNotAvailableError
from ..contracts import ExecutionMode,Maturity,ResourceEstimate
from ..registry import DecisionFunction,register
from ..evidence import Check
from ..solvers.base import SolveOutcome
from ._common import manifest,spec,make_plan,assemble
from ..science_experiments import energy_experiment,discrete_expectation
from ..quantum import CircuitIR,PauliSum,Parameter,bb84,vqd

def market_var(d,seed):
    x=np.asarray(d["losses"],float);p=np.asarray(d["probability"],float);q=float(d["confidence"])
    if x.ndim!=1 or p.shape!=x.shape or not 1<=len(x)<=16 or not np.isfinite(x).all() or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1) or not 0<q<1:raise ValidationError("invalid finite loss distribution")
    p=p/p.sum();order=np.argsort(x);xx=x[order];cdf=np.cumsum(p[order]);true=float(xx[min(len(xx)-1,np.searchsorted(cdf,q))])
    thresholds=np.unique(x);est=[]
    for a in thresholds:est.append(discrete_expectation((x<=a).astype(float),p,seed=seed,shots=400)["estimate"])
    # Enforce monotone estimated CDF; exact endpoint known from finite support.
    curve=np.maximum.accumulate(est);curve[-1]=1.;value=float(thresholds[min(len(thresholds)-1,np.searchsorted(curve,q))])
    return {"estimate":value,"reference":true,"thresholds":thresholds.tolist(),"estimated_cdf":curve.tolist(),"confidence":q,"method":"finite-scenario quantile with amplitude-estimated CDF; finite-shot error and monotone correction"}

def reserves(d,seed):
    raw=d["cumulative_triangle"];n=len(raw)
    if not 2<=n<=30 or any(len(row)!=n-i for i,row in enumerate(raw)):raise ValidationError("expected fully observed upper-left cumulative triangle as ragged rows")
    a=[np.asarray(row,float) for row in raw]
    if any(not np.isfinite(row).all() or np.any(row<=0) or np.any(np.diff(row)<0) for row in a):raise ValidationError("positive nondecreasing cumulative triangle required")
    factors=[sum(a[i][j+1] for i in range(n-j-1))/sum(a[i][j] for i in range(n-j-1)) for j in range(n-1)]
    ult=[float(row[-1]*math.prod(factors[len(row)-1:])) for row in a]
    reserve=[x-float(row[-1]) for x,row in zip(ult,a)]
    return {"estimate":sum(reserve),"reference":None,"development_factors":factors,"ultimate":ult,"reserve_by_origin":reserve,"method":"deterministic classical chain ladder; no tail factor/inflation or uncertainty model"}

def barrier(d,seed):
    a=energy_experiment(d["reactant_terms"],seed=seed);b=energy_experiment(d["transition_terms"],seed=seed)
    return {"estimate":b["variational_energy"]-a["variational_energy"],"reference":b["exact_energy"]-a["exact_energy"],"reactant":a,"transition":b,"method":"difference of independently supplied Hamiltonian ground energies; no transition-state geometry search"}

def excited(d,seed):
    h=PauliSum.from_dict(d["terms"])
    if not 1<=h.n_qubits<=3 or len(h.terms)>64 or not all(np.isfinite(v) for v in h.terms.values()):raise ValidationError("bounded Hermitian Pauli model required")
    c=CircuitIR(h.n_qubits)
    for l in range(2):
        for q in range(h.n_qubits):c.ry(Parameter(f"t{l}_{q}"),q)
        if l==0:
            for q in range(h.n_qubits-1):c.cx(q,q+1)
    penalty=max(1.,4*sum(abs(v) for v in h.terms.values())+1)
    r=vqd(h,c,states=2,penalty=penalty,restarts=2,seed=seed,maxiter=60)
    return {"estimate":r["states"][1]["energy"],"reference":float(r["exact_reference"][1]),"details":r,"method":"two-state variational deflation against exact eigenvalues; overlaps reported"}

def network(d,seed):
    p=np.asarray(d["link_probability"],float);swap=float(d["swap_probability"]);rounds=d["rounds"];trials=d["trials"]
    if p.ndim!=1 or not 1<=len(p)<=50 or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or not 0<=swap<=1 or type(rounds)!=int or not 1<=rounds<=10000 or type(trials)!=int or not 1<=trials<=100000:raise ValidationError("invalid link simulation")
    prob=(1-(1-p)**rounds);rng=np.random.default_rng(seed)
    connected=np.ones(trials,bool)
    for x in prob:connected &= rng.random(trials)<x
    connected &= rng.random(trials)<swap**max(0,len(p)-1)
    return {"estimate":float(connected.mean()),"reference":float(np.prod(prob)*swap**max(0,len(p)-1)),"successes":int(connected.sum()),"trials":trials,"method":"independent link attempts within a fixed round window and ideal stored links; no decoherence or network hardware"}

def inventory(d,seed):
    rows=d["inventory"]
    if not isinstance(rows,list) or len(rows)>10000 or any(not isinstance(x,dict) or not isinstance(x.get("asset"),str) or not isinstance(x.get("algorithm"),str) for x in rows):raise ValidationError("asset and algorithm text rows required")
    classifications=[]
    for r in rows:
        a=r["algorithm"].upper().replace("_","-")
        category="review"
        if any(a.startswith(x) for x in ("RSA","ECDSA","ECDH","DSA","DH-","X25519","X448","ED25519","ED448")):category="classical-public-key"
        elif any(a.startswith(x) for x in ("ML-KEM","ML-DSA","SLH-DSA")):category="pqc-labelled"
        elif a.startswith(("AES","SHA","HMAC")):category="symmetric-or-hash"
        classifications.append({"asset":r["asset"],"algorithm":r["algorithm"],"classification":category})
    return {"estimate":sum(x["classification"]=="classical-public-key" for x in classifications),"reference":None,"classification":classifications,"method":"metadata-only heuristic inventory; not a scanner or assertion of security"}

def kem(d,seed):
    algorithm=d["algorithm"]
    if algorithm not in ("ML-KEM-512","ML-KEM-768","ML-KEM-1024"):raise ValidationError("allowed local experiment: ML-KEM-512/768/1024")
    exe=shutil.which("openssl")
    if not exe:raise FeatureNotAvailableError("OpenSSL ML-KEM backend unavailable")
    def call(args):
        try:
            return subprocess.run([exe,*args],check=True,capture_output=True,timeout=15).stdout
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:raise FeatureNotAvailableError("local OpenSSL ML-KEM operation unavailable") from e
    version=call(["version"]).decode(errors="replace").strip()
    with tempfile.TemporaryDirectory(prefix="sansqrit-kem-") as root:
        p=lambda n:str(Path(root)/n)
        call(["genpkey","-algorithm",algorithm,"-out",p("private.pem")])
        call(["pkey","-in",p("private.pem"),"-pubout","-out",p("public.pem")])
        call(["pkeyutl","-encap","-pubin","-inkey",p("public.pem"),"-out",p("cipher"),"-secret",p("s1")])
        call(["pkeyutl","-decap","-inkey",p("private.pem"),"-in",p("cipher"),"-secret",p("s2")])
        s1=Path(p("s1")).read_bytes();s2=Path(p("s2")).read_bytes();match=hmac.compare_digest(s1,s2)
        return {"estimate":int(match),"reference":1,"matches":match,"ciphertext_bytes":Path(p("cipher")).stat().st_size,"shared_secret_bytes":len(s1),"backend":version,"method":"local OpenSSL self-round-trip with ephemeral test key; not cross-vendor interoperability or security audit"}

def qkd(d,seed):
    length=d["pulses"];eve=d["intercept_resend"]
    if type(length)!=int or not 10<=length<=10000 or type(eve)!=bool:raise ValidationError("invalid teaching-channel settings")
    r=bb84(length,eavesdropper=eve,seed=seed)
    # Do not expose simulated keys; this is not a key distribution system.
    return {"estimate":float(r.answer),"reference":.25 if eve else 0.,"sifted":r.details["sifted_length"],"errors":r.details["errors"],"method":"BB84 statevector intercept-resend teaching model; no secure key extraction or field deployment"}

MODELS=[
("finance.market_risk_var","IND-004","Discrete synthetic loss CDF quantile experiment",market_var,["losses","probability","confidence"],True),
("insurance.reserve_estimation","IND-013","Classical chain ladder baseline on supplied cumulative triangle",reserves,["cumulative_triangle"],False),
("chemistry.reaction_barriers","IND-015","Relative small Hamiltonian ground-energy experiment",barrier,["reactant_terms","transition_terms"],True),
("chemistry.excited_states","IND-019","Variational deflation on small supplied Hamiltonian",excited,["terms"],True),
("telecom.quantum_network_planning","IND-080","Independent-link network probability model",network,["link_probability","swap_probability","rounds","trials"],False),
("security.cryptographic_inventory","IND-099","Metadata-only cryptographic inventory",inventory,["inventory"],False),
("security.pqc_interoperability","IND-101","Local OpenSSL ML-KEM encapsulation/decapsulation smoke test",kem,["algorithm"],False),
("security.qkd_protocol_evaluation","IND-102","Educational BB84 channel evaluation",qkd,["pulses","intercept_resend"],True),
]
class Special(DecisionFunction):
    def __init__(self,name,rid,scope,fn,fields,sim):
        self.fn=fn;self.fields=fields;self.mode=ExecutionMode.SIMULATOR if sim else ExecutionMode.CLASSICAL
        self.manifest=manifest(name,scope,scope,domain=name.split(".")[0],inputs=[spec(k,"caller data") for k in fields],outputs=["estimate","reference","diagnostics"],solvers=["local-reference"],register_ids=[rid],keywords=name.replace(".","_").split("_"),example=f'sq.describe("{name}")',limitations="Scoped educational model; no enterprise/clinical/financial/security certification or hardware advantage",maturity=Maturity.EDUCATIONAL,modes=(self.mode,))
        self.manifest.default_mode=self.mode
    def validate(self,d):
        if set(self.fields)!=set(d):raise ValidationError("required model fields differ")
        return d
    def takes_time_limit(self,options):
        return False
    def plan(self,d,request):
        if request.time_limit is not None:raise ValidationError("bounded reference model has no enforced wall time; omit time_limit")
        if request.compare_quantum and self.mode==ExecutionMode.CLASSICAL:raise ValidationError("quantum comparison unavailable for this classical reference")
        return make_plan(self.manifest,request,solver="local-reference",baseline=None,resources=ResourceEstimate(memory_bytes=32<<20,representation="bounded reference"),reasons=["local scoped reference"])
    def execute(self,d,request,plan):
        t=time.perf_counter();r=self.fn(d,request.seed if request.seed is not None else 0);q=float(r["estimate"]);b=r.get("reference")
        valid=np.isfinite(q) and (b is None or np.isfinite(b)) and r.get("matches",True)
        out=SolveOutcome("local-reference","feasible",objective=q,runtime=time.perf_counter()-t)
        # Reports retain reference metric, no invented baseline runtime.
        result=assemble(self.manifest,plan,outcome=out,solution=r,objective=q,checks=[Check("finite result and expected smoke-test invariants",bool(valid))],sense="min",report=r,executed_mode=self.mode,maturity=Maturity.EDUCATIONAL.value)
        result.passport.baseline_objective=b
        result.passport.verdict="Scoped reference experiment; see report and stated assumptions. No production or quantum advantage certification."
        return result
for m in MODELS:register(Special(*m))
