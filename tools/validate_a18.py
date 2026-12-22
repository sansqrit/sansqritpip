"""Reproducible end-to-end Alpha 18 numerical acceptance evidence."""
import json,sys,os,time,resource,subprocess,tracemalloc,platform,statistics
from pathlib import Path
import numpy as np,scipy
from sansqrit import __version__
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.matrix_a9 import Expr,matrix,expression_stats
from sansqrit.matrix_a10 import parameter
from sansqrit.matrix_a18 import NumericSession
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter,sin
from sansqrit.quantum.simulator import StatevectorSimulator
from sansqrit.quantum.observables import PauliSum
from sansqrit.qml_a14 import expectation_gradient
from sansqrit.science_a18 import prepare_state,verify_arithmetic,teleport_report
from sansqrit.compiler_a18 import optimize_phase_regions,verified_gradient_compile
from sansqrit.tensor_a18 import TensorSession

def rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
def timed(fn):
    before=rss_bytes();tracemalloc.start();start=time.perf_counter()
    try:
        r=fn();elapsed=time.perf_counter()-start;peak=tracemalloc.get_traced_memory()[1]
    finally:tracemalloc.stop()
    return r,{"seconds":elapsed,"python_peak_traced_bytes":peak,"process_peak_rss_bytes":rss_bytes(),"peak_rss_before_bytes":before}
def dist(a):return {"median":float(np.median(a)),"p95":float(np.percentile(a,95))}
def worker(policy):
    rng=np.random.default_rng(2026);n=64
    A,B,C=[rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)) for i in range(3)]
    a,b,c=[parameter(k,(n,n)) for k in "ABC"];fixed=Expr("matmul",(n,n),(a,b));root=Expr("matmul",(n,n),(fixed,c))
    vals={"A":A,"B":B,"C":C}
    times=[];binding=[];evaltimes=[];work=[];misses=[];hits=[];errs=[];base=[]
    def run():
        with NumericSession(policy=policy,max_bytes=1<<20,max_entries=64) as session:
            for _ in range(7):
                start=time.perf_counter();r=session.evaluate(root,vals);times.append(time.perf_counter()-start)
                binding.append(r["binding_seconds"]);evaltimes.append(r["evaluation_seconds"]);work.append(r["work"]);misses.append(r["misses"]);hits.append(r["hits"])
                t=time.perf_counter();ref=A@B@C;base.append(time.perf_counter()-t)
                errs.append(float(np.max(np.abs(r["value"]-ref))))
            changed={**vals,"C":C+.13}
            rr=session.evaluate(root,changed);err=float(np.max(np.abs(rr["value"]-A@B@(C+.13))))
            return {"changed_binding":{"misses":rr["misses"],"hits":rr["hits"],"work":rr["work"],"error":err},"stats":session.stats()}
    r,met=timed(run)
    assert max(errs)<1e-9 and r["changed_binding"]["error"]<1e-9
    theta=Parameter("theta");circuit=CircuitIR(4)
    for q in range(4):circuit.ry(theta*theta,q)
    for q in range(3):circuit.cx(q,q+1)
    plan=MatrixEngine().circuit_expression(circuit)
    o=PauliSum(4,{"ZZZZ":1}).to_matrix()
    def pqc():
        with NumericSession(policy=policy) as session:
            rows=[]
            for v in [.2]*5+[.4]:
                start=time.perf_counter();r=plan.run(session,{theta:v},observable=o)
                ref=expectation_gradient(circuit,{theta:v},o)["expectation"]
                error=abs(r["expectation"]-ref)
                assert error<1e-10
                rows.append({"binding":v,"seconds":time.perf_counter()-start,"hits":r["report"]["hits"],"misses":r["report"]["misses"],"work":r["report"]["work"],"error":error})
            return {"rows":rows,"stats":session.stats()}
    pr,pm=timed(pqc)
    return {"pqc_cache_on_off":{**pr,**pm},"policy":policy,"shape":[n,n],"cold_seconds":times[0],"warm_seconds":dist(times[1:]),"warm_binding_seconds":dist(binding[1:]),"warm_evaluation_seconds":dist(evaltimes[1:]),"all_seconds":dist(times),"numpy_recompute_seconds":dist(base),"work":work,"hits":hits,"misses":misses,"hit_rate":sum(hits)/(sum(hits)+sum(misses)),"max_error":max(errs),**r,**met}
def main(out):
    rng=np.random.default_rng(12);engine=MatrixEngine()
    report={"version":__version__,"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"platform":platform.platform(),"scope":"local CPU only; process high-water RSS includes imports, native BLAS and interpreter. Timed traced invocation includes lookup, binding, and result; no universal performance claim."}
    report["matrix_cache"]=[]
    for policy in ("disabled","lru","work_priority"):
        r=subprocess.run([sys.executable,__file__,"--worker",policy],capture_output=True,text=True,check=True)
        report["matrix_cache"].append(json.loads(r.stdout))
    assert report["matrix_cache"][1]["changed_binding"]["misses"]==2
    report["pqc"]=[]
    for n in range(2,7):
        p=Parameter("theta");c=CircuitIR(n)
        for q in range(n):c.ry(p*p+sin(p),q)
        for q in range(n-1):c.cx(q,q+1)
        o=PauliSum(n,{"Z"*n:1,"X"*n:.1}).to_matrix()
        plan,setup=timed(lambda:engine.circuit_expression(c));v={p:.39};ref,base=timed(lambda:expectation_gradient(c,v,o))
        def go():
            with engine.numeric_session() as s:
                r=s.evaluate(plan.expression,plan.bindings(v)[0]);warm=s.evaluate(plan.expression,plan.bindings(v)[0])
                a=plan.run(s,v,observable=o,wrt=p);b=plan.run(s,{p:.53},observable=o,wrt=p)
                ref2=expectation_gradient(c,{p:.53},o)
                assert abs(a["gradient"]-ref["gradient"][0])<1e-9 and abs(b["gradient"]-ref2["gradient"][0])<1e-9
                return {"warm_handle_same":r["handle"] is warm["handle"],"warm_work":warm["work"],"gradient":a["gradient"],"reference_gradient":float(ref["gradient"][0]),"expectation_error":abs(a["expectation"]-ref["expectation"]),"updated_gradient_error":abs(b["gradient"]-ref2["gradient"][0]),"cache_stats":s.stats()}
        r,mt=timed(go);report["pqc"].append({"qubits":n,"expression":expression_stats(plan.expression),"setup":setup,"matrix":mt,"native":base,**r})
    report["tensor"]=[]
    for n in range(2,7):
        c=CircuitIR(n)
        for q in range(n):c.ry(float(rng.normal()),q).rz(float(rng.normal()),q)
        for q in range(n-1):c.cx(q,q+1)
        o=PauliSum(n,{"Z"*n:1,"Y"+"X"*(n-1):.5})
        psi,base=timed(lambda:StatevectorSimulator(max_qubits=6).statevector(c))
        s,setup=timed(lambda:TensorSession(c))
        def go():
            r=s.expectation(o);m=s.marginal({n-1:1,0:0});b=s.sample(2048,seed=4)
            ref=sum(abs(x)**2 for i,x in enumerate(psi) if (i>>(n-1)&1) and not (i&1))
            tv=float(sum(abs(abs(x)**2-b["counts"].get(format(i,f"0{n}b"),0)/2048) for i,x in enumerate(psi))/2)
            err=abs(r["value"]-o.expectation(psi));me=abs(m["value"]-ref)
            assert err<1e-9 and me<1e-9 and tv<.16
            return {"expectation_error":err,"marginal_error":me,"sample_tv":tv,"shots":2048}
        r,mt=timed(go)
        report["tensor"].append({"qubits":n,"network":s.report(),"setup":setup,"tensor_query":mt,"dense_reference":base,"dense_vector_bytes":psi.nbytes,**r})
    s=TensorSession(CircuitIR(500).x(499).h(0),max_elements=16,max_live_elements=8192)
    report["structured_500"]={"marginal":s.marginal({499:1,0:0}),"expectation":s.expectation(PauliSum(500,{"Z"+"I"*498+"X":1})),"network":s.report()}
    report["state_prep"]=[]
    for n in range(1,9):
        v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v[::4]=0;v/=np.linalg.norm(v)
        r,mt=timed(lambda:prepare_state(v));report["state_prep"].append({"qubits":n,**{k:v for k,v in r.items() if k!="circuit"},**mt})
    report["arithmetic"]=[verify_arithmetic(n,op) for op in ("add","subtract","multiply","less_than") for n in range(1,5)]
    v=np.array([np.sqrt(.3),1j*np.sqrt(.7)]);r=teleport_report(v,shots=4096,seed=4);report["teleportation"]={k:v for k,v in r.items() if k!="circuit"}
    report["phase"]=[]
    for k in range(12):
        c=CircuitIR(4,global_phase=.23).h(0)
        for j in range(12):
            a,b=map(int,rng.choice(4,2,replace=False));c.cx(a,b).rz(float(rng.normal()),b).rz(float(rng.normal()),b).cx(a,b)
        c.h(1);r=optimize_phase_regions(c);report["phase"].append({k:v for k,v in r.items() if k!="circuit"})
    p=Parameter("t");c=CircuitIR(1).rx(p*p,0).rx(sin(p),0)
    r=verified_gradient_compile(c,{p:.4},np.diag([1,-1]));report["gradient_compile"]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in r.items() if k!="circuit"}
    Path(out).write_text(json.dumps(report,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    print("Alpha 18 benchmark evidence validated")
if __name__=="__main__":
    if sys.argv[1]=="--worker":print(json.dumps(worker(sys.argv[2])))
    else:main(sys.argv[1])
