"""Reproducible synthetic A15 evidence. Timings are CPU-local, no speed claims."""
import json,time,tempfile,sys,os,tracemalloc
import numpy as np
from sansqrit.matrix_a9 import *
from sansqrit.matrix_a15 import CoordinateQuery
from sansqrit.matrix_a10 import selected
from sansqrit.compiler_a15 import PersistentTemplates,linear_superopt,defer_measurements
from sansqrit.compiler import compile_circuit,CompilerTarget
from sansqrit.quantum import CircuitIR,Parameter
from sansqrit.quantum.simulator import equivalent,StatevectorSimulator
from sansqrit.tensor_a15 import optimized_amplitude
from sansqrit.emulator import Emulator
from sansqrit.science_a15 import verify_adder,bb84,e91
from sansqrit.ml_a15 import heldout_nystrom
from sansqrit.noise_a15 import timed_density
def timing(fn,n=5):
    t=[];v=None
    for _ in range(n):
        start=time.perf_counter();v=fn();t.append(time.perf_counter()-start)
    return v,{"median_seconds":float(np.median(t)),"p95_seconds":float(np.percentile(t,95)),"repeats":n}
def main(path):
    rng=np.random.default_rng(15);report={"seed":15,"scope":"synthetic local CPU; time varies; traced Python peak is not RSS"}
    report["coordinates"]=[]
    for n in (3,6,10,100,500):
        a=kron(identity(1<<(n-1)),matrix([[0,1],[1,0]]));b=kron(identity(1<<(n-1)),diagonal([1,1j]));op=multiply(a,b)
        pos=[(0,1),(1,0),((1<<n)-2,(1<<n)-1),(0,0)]
        q=CoordinateQuery();r,cold=timing(lambda:CoordinateQuery().query(op,pos));tracemalloc.start();CoordinateQuery().query(op,pos);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        q.query(op,pos);w,warm=timing(lambda:q.query(op,pos))
        expected=[1j,1,1j,0];assert list(r["values"].values())==expected
        old=None
        if n<=10:
            oldv,old=timing(lambda:selected(op,pos));assert oldv["values"]==r["values"]
        report["coordinates"].append({"width":n,"cold":cold,"warm":warm,"work":r["work"],"warm_hits":w["hits"],"cache_entries":w["cache_entries"],"traced_python_peak_bytes":peak,"old_selected_timing":old})
    report["linear"]=[]
    for n in (2,3,4):
        for k in range(10):
            c=CircuitIR(n)
            for _ in range(20):
                a,b=map(int,rng.choice(n,2,replace=False));c.cx(a,b)
            r=linear_superopt(c);report["linear"].append({"width":n,"before":len(c),"after":len(r["circuit"]),"verified":r["reference_verified"],"seconds":r["seconds"],"depth_before":c.depth(),"depth_after":r["circuit"].depth()})
    with tempfile.TemporaryDirectory() as d:
        p=Parameter("angle");c=CircuitIR(4)
        for k in range(20):c.rx(p*k,0).cx(0,3).rz(p*p,3)
        t=CompilerTarget(coupling=((0,1),(1,2),(2,3)));rows=[[float(v)] for v in np.linspace(.1,1,10)]
        target=lambda: [compile_circuit(c,target=t,bindings=v).circuit for v in rows]
        ref,base=timing(target,3)
        s=PersistentTemplates(d+"/t.db");r,cold=timing(lambda:s.bind(c,rows[0],target=t,verify=False),1)
        obs,warm=timing(lambda:s.sweep(c,rows,target=t,verify=False),3)
        assert all(equivalent(a,b,up_to_global_phase=False) for a,b in zip(ref,obs))
        report["compiler_cache"]={"baseline_sweep":base,"cold_one":cold,"warm_sweep":warm,"cache":s.stats(),"sqlite_bytes":os.path.getsize(d+"/t.db"),"verified":True}
    report["tensors"]=[]
    for n in (3,4,5):
        for _ in range(5):
            c=CircuitIR(n)
            for q in range(n):c.ry(float(rng.random()),q)
            for j in range(8):
                a,b=map(int,rng.choice(n,2,replace=False));c.cx(a,b)
            basis=int(rng.integers(1<<n));r=optimized_amplitude(c,basis,trials=4,seed=15)
            ref=StatevectorSimulator().statevector(c)[basis]
            report["tensors"].append({"width":n,"selected":r["selected"],"baseline":r["candidates"][0],"best_work":r["plan"].work,"best_peak_live":r["plan"].peak_live_elements,"max_error":float(abs(r["result"].amplitude-ref)),"planner_seconds":r["planner_seconds"]})
    e=Emulator(max_dense_bytes=8<<20);report["large_states"]=[]
    for kind in ("GHZ","product","line_graph"):
        n=500;c=CircuitIR(n)
        if kind=="GHZ":
            c.h(0)
            for q in range(n-1):c.cx(q,q+1)
            bases=[0,(1<<n)-1,1];obs=[{0:"Z",499:"Z"},{q:"X" for q in range(n)}];exp=[2**-.5,2**-.5,0]
        else:
            for q in range(n):c.h(q)
            if kind=="line_graph":
                for q in range(n-1):c.cz(q,q+1)
            bases=[0,3];obs=[{0:"X",499:"X"} if kind=="product" else {0:"X",1:"Z"}];exp=[2**(-n/2),(-1 if kind=="line_graph" else 1)*2**(-n/2)]
        r,t=timing(lambda:e.selected_state(c,bases,obs),3);a=[v["amplitude"] for v in r["amplitudes"]];np.testing.assert_allclose(a,exp,rtol=1e-10,atol=0)
        report["large_states"].append({"kind":kind,"width":n,"queries":len(bases)+len(obs),"max_relative_amplitude_error":float(max(abs(x-y)/abs(y) if y else abs(x) for x,y in zip(a,exp))),"max_observable_error":float(max(abs(x["expectation"]-1) for x in r["expectations"])),"peak_tensor_elements":r["peak_tensor_elements"],"modeled_work":r["estimated_multiplications"],"timing":t})
    report["adder"]=[verify_adder(n) for n in range(1,6)]
    report["bb84"]=[bb84(40000,intercept_probability=p,channel_bitflip=q,seed=15) for p,q in [(0,0),(1,0),(.4,.1)]]
    report["e91"]=[e91(40000,visibility=v,seed=15) for v in (1.,.5,0.)]
    report["deferral"]=[]
    for v in (0,1):
        c=CircuitIR(2,1).h(0).measure(0,0).x(1,condition=(0,v));start=time.perf_counter();r=defer_measurements(c)
        report["deferral"].append({"condition":v,"verified":r["reference_verified"],"before":len(c),"after":len(r["circuit"]),"depth_before":c.depth(),"depth_after":r["circuit"].depth(),"seconds":time.perf_counter()-start})
    report["idle"]=[]
    for t in (.1,.5,1,2,4):
        c=CircuitIR(2).x(0).h(1);r=timed_density(c,{"X":0,"H":t},{0:(1.,2.),1:(1.,2.)})
        p1=sum(v for k,v in r["probabilities"].items() if k[-1]=="1")
        report["idle"].append({"seconds":t,"p_excited":p1,"analytic":float(np.exp(-t)),"error":abs(p1-np.exp(-t))})
    x=rng.normal(size=(32,2));y=np.array([0]*16+[1]*16);x[y==1]+=1
    report["qml"]=[heldout_nystrom(x,y,landmarks=4,seed=s) for s in (15,16,17)]
    open(path,"w").write(json.dumps(report,indent=2))
if __name__=="__main__":main(sys.argv[1])
