"""Reproducible numerical/storage/stream/protocol acceptance evidence."""
import json,pathlib,sys,tempfile,time,tracemalloc,subprocess
import numpy as np
from sansqrit import MatrixEngine,SparseMatrix
from sansqrit.matrix_a20 import storage_benchmark
from sansqrit.quantum.matrices import gate_matrix
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.simulator import StatevectorSimulator
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.parameters import Parameter
from sansqrit.qml_a20 import *
from sansqrit.stream_a20 import *
from sansqrit.network_a20 import *
from sansqrit.qec_a20 import *
from sansqrit.control_a20 import *
from sansqrit.cutting_a20 import cut_observable

def measure(fn):
    tracemalloc.start();t=time.perf_counter()
    try:r=fn();return r,{"seconds":time.perf_counter()-t,"python_traced_peak_bytes":tracemalloc.get_traced_memory()[1]}
    finally:tracemalloc.stop()

def run():
    rng=np.random.default_rng(42);engine=MatrixEngine()
    with tempfile.TemporaryDirectory() as path:
        matrix=storage_benchmark(path);store=engine.sparse_chunk_store(pathlib.Path(path)/"wide.db",chunk_entries=32)
        d=1<<500;idx=int.from_bytes(rng.bytes(63),"big")%d
        a=SparseMatrix.from_entries((d,d),{(0,0):1,(0,d-1):2,(idx,idx):7,(d-1,0):1})
        b=SparseMatrix.from_entries((d,d),{(0,0):3,(d-1,0):4,(idx,idx):8})
        l,r=store.put(a),store.put(b);ps=[(0,0),(idx,idx),(d-1,0),(0,idx)]
        plan,t=measure(lambda:engine.chunk_formula_plan(store,l,r,ps))
        result,cold=measure(lambda:plan.evaluate(store,l,r));a2=store.put(SparseMatrix.from_entries(a.shape,{(0,0):3,(0,d-1):5,(idx,idx):9,(d-1,0):2}))
        changed,warm=measure(lambda:plan.evaluate(store,a2,r))
        assert list(result.values())==[11,56,3,0] and list(changed.values())==[29,72,6,0]
        matrix["formula"]={"coordinates":[[str(i),str(j)] for i,j in ps],"terms":[[str(x) for x in term] for term in plan.terms],"first":[v.real for v in result.values()],"rebind":[v.real for v in changed.values()],"plan":t,"cold":cold,"changed_binding":warm,"storage":store.stats()}
        def ghz():
            s=engine.implicit_gate(500,(499,),gate_matrix("H",(),1)).apply({0:1});peak=len(s)
            for q in range(499):
                s=engine.implicit_gate(500,(499,q),gate_matrix("CNOT",(),2)).apply(s,max_support=2);peak=max(peak,len(s))
            return {"width":500,"gate_recipes":{"H":1,"CNOT":499},"peak_support":peak,"output_indices":[str(i) for i in s],"norm":sum(abs(v)**2 for v in s.values())}
        rr,t=measure(ghz);matrix["structured_ghz"]={**rr,**t}
        p=pathlib.Path(path)/"cdc.db";cdc=SQLiteCDC(p,max_event_bytes=128,max_pending_bytes=4096,max_pending_events=25)
        batch=[{"event_id":str(i),"op":"upsert","id":str(i),"row":{"quantity":i}} for i in range(25)]
        _,burst=measure(lambda:cdc.write(batch));before=cdc.stats()
        try:cdc.write([{"event_id":"extra","op":"upsert","id":"extra","row":{"quantity":26}}]);raise AssertionError("quota failure")
        except ResourceLimitExceeded:pass
        crash_code="from sansqrit.stream_a20 import SQLiteCDC; import os,sys; SQLiteCDC(sys.argv[1]).consume(_after_apply=lambda seq:os._exit(37))"
        child=subprocess.run([sys.executable,"-c",crash_code,str(p)],timeout=20);assert child.returncode==37
        after_crash=cdc.stats();assert cdc.snapshot()=={} and after_crash==before
        replay,rt=measure(lambda:cdc.consume());assert replay["processed"]==25
        cdc.write(batch);assert cdc.consume()["processed"]==0
        stream={"burst":burst,"before_crash":before,"child_exit":child.returncode,"after_crash":after_crash,"replay":replay,"replay_resources":rt,"outbox_count":len(cdc.read_outbox()),"mirror_rows":len(cdc.snapshot()),"duplicate_replay_processed":0}
    qml={"sparse_prep":[{k:v for k,v in sparse_preparation(w,{0:.5,3:.5j,(1<<w)-1:np.sqrt(.5)}).items() if k!="circuit"} for w in (3,6,24,32)]}
    train=rng.choice(4,1500,p=[.45,.05,.07,.43]);test=rng.choice(4,600,p=[.45,.05,.07,.43])
    qml["born"]=[born_train(train,test,seed=s) for s in (1,2,3)]
    qml["forecast"]=forecast_backtest(np.sin(np.arange(100)/7)+.05*rng.normal(size=100),train_end=50,validation_end=75)
    qml["adaptive"]=adaptive_study();qml["adaptive_budget_failure"]=adaptive_study(seeds=(1,),half_width=.001,max_shots=128)
    qml["batch"]=gradient_benchmark();qml["variance"]=gradient_variance_study()
    qml["adjoint"]=[]
    for n in (2,3,4,5):
        p=Parameter("p");q=Parameter("q");c=CircuitIR(n).ry(p,0).rx(q,1).cx(0,1).rz(p+q,1)
        r=verified_adjoint(c,PauliSum(n,{"I"*(n-2)+"ZZ":1}),{p:rng.normal(),q:rng.normal()});r["gradient"]=r["gradient"].tolist();qml["adjoint"].append(r)
    qml["feature_maps"]=[]
    for kind in ("angle","iqp"):
        for reps in (1,2,3):
            c=feature_map([.3,.7,-.4],kind=kind,reps=reps);d=feature_map([.31,.5,.9],kind=kind,reps=reps)
            qml["feature_maps"].append({"kind":kind,"reps":reps,"depth":c.depth(),"gates":len(c),"pair_fidelity":float(abs(np.vdot(c.statevector(),d.statevector()))**2)})
    network=QuantumNetwork([Link("a","b",1,.001,.9),Link("b","c",1,.001,.8),Link("a","c",1,.1,.99)])
    n=teleport_link([.6,.8j],network,"a","c",trials=4000,seed=5)
    def summary(r):return {k:v for k,v in r.items() if k not in ("sampled_pauli_errors","successful_visibility","circuit")}
    protocols={"teleport":summary(n),"memory_and_loss":summary(QuantumNetwork([Link("a","b",.4,.001,.95,.004),Link("b","c",.6,.002,.9,.004)],swap_chance=.8).distribute("a","c",trials=3000,seed=7,max_attempts=10,max_cycles=6)),"bb84":bb84_link(sent=40000),"cluster":summary(cluster_teleport([.6,.8j])),"graphs":[graph_stabilizers(4,g) for g in ([(0,1),(1,2),(2,3)],[(0,1),(0,2),(0,3)],list(__import__("itertools").combinations(range(4),2)))]}
    qec={}
    for gate in ("X","Z","S","Sdg","H","CNOT","CZ","SWAP"):
        n=2 if gate in ("CNOT","CZ","SWAP") else 1;c=CircuitIR(n).append(gate,tuple(range(n)));qec[gate]={"compile":verify_steane(c),"faults":transversal_faults(c)}
    qec["syndrome"]={name:syndrome_extraction(name) for name in ("steane7","five_qubit")}
    cuts=[]
    for n in (4,6,8):
        c=CircuitIR(n)
        for i in range(n):c.ry(.21+.17*i,i)
        c.cx(n//2-1,n//2).h(n-1).rz(.2,0)
        for word in ("Z"*n,"Y"+"I"*(n-2)+"X"):
            r,cut=measure(lambda:cut_observable(c,word,range(n//2),shots=4096,seed=4))
            _,dense=measure(lambda:PauliSum(n,{word:1}).expectation(StatevectorSimulator(max_qubits=8).statevector(c)))
            cuts.append({**r,"word":word,"width":n,"cut_resources":cut,"dense_resources":dense,"dense_state_bytes":16*(1<<n),"largest_fragment_state_bytes":16*(1<<(n//2))})
    from sansqrit.heisenberg_a20 import observable_query
    queries=[]
    for connected in (False,True):
        c=CircuitIR(8)
        for q in range(8):c.ry(.2+.08*q,q).rz(.37,q)
        if connected:
            for q in range(7):c.cx(q,q+1)
        o=PauliSum(8,{"Z"+"I"*7:1})
        r,t=measure(lambda:observable_query(c,o))
        ref,rt=measure(lambda:o.expectation(StatevectorSimulator(max_qubits=8).statevector(c)))
        approx=observable_query(c,o,max_terms=2,approximate=True)
        queries.append({"connected":connected,"query":r,"query_resources":t,"dense_reference":ref,"dense_resources":rt,"approximate":approx,"exact_error":abs(r["expectation"]-ref),"approximate_error":abs(approx["expectation"]-ref)})
    d=CircuitIR(500)
    for q in range(500):d.ry(.2,q)
    r,t=measure(lambda:observable_query(d,PauliSum(500,{"I"*499+"Z":1})))
    queries.append({"width":500,"query":r,"resources":t,"analytic_error":abs(r["expectation"]-np.cos(.2))})
    controls={"echo":echo_experiment(1.3,2,.05),"grape":[grape_benchmark(seed=s) for s in (1,3)],"drag":drag_experiment(),"adiabatic":[adiabatic_experiment(-X,-Z,t) for t in (1,5,15)]}
    return {"matrix":matrix,"stream":stream,"qml":qml,"protocols":protocols,"qec":qec,"cuts":cuts,"heisenberg":queries,"control":controls}
if __name__=="__main__":
    result=run();pathlib.Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False));print("A20 evidence generated")
