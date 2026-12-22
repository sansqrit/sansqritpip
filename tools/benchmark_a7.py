"""Measured lookup and compile-template benchmark, not SDK performance claims."""
import json,platform,time,statistics
import numpy as np
from sansqrit.matrix_engine import MatrixEngine,SparseMatrix
from sansqrit.compiler_a7 import CircuitTemplates
from sansqrit.quantum import CircuitIR,Parameter
from sansqrit.compiler import compile_circuit
def timed(f,n=21):
    samples=[]
    for _ in range(n):
        t=time.perf_counter_ns();f();samples.append((time.perf_counter_ns()-t)/1e6)
    return {"median_ms":statistics.median(samples),"repetitions":n,"min_ms":min(samples),"max_ms":max(samples)}
def main():
    rng=np.random.default_rng(9);a=SparseMatrix.from_dense(rng.choice([1,-1,1j,-1j],(48,48)));b=SparseMatrix.from_dense(rng.choice([1,-1,1j,-1j],(48,48)));av=np.array([x[2] for x in a.entries]);bv=np.array([x[2] for x in b.entries]);eng=MatrixEngine();plan=eng.plan(a,b)
    t=time.perf_counter();p=plan.prepare_palette(av,bv);prep=(time.perf_counter()-t)*1000
    _,v=p.bind();_,ref=plan.bind_values(av,bv,method="numpy");assert np.allclose(v,ref)
    c= CircuitIR(4);x=Parameter("t")
    for i in range(50):c.rx(x,i%4)
    cache=CircuitTemplates();cache.compile(c)
    data={"platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,
      "scalar_palette":{**p.stats(),"prepare_ms_single":prep,"numpy_bind":timed(lambda:plan.bind_values(av,bv,method="numpy")),"palette_bind":timed(p.bind),"palette_checked_slots":timed(lambda:p.bind_slots(av,bv)),"max_error":float(np.max(np.abs(v-ref)))},
      "compiler":{"operations":len(c),"cold":timed(lambda:compile_circuit(c)),"warm_template":timed(lambda:cache.compile(c)),"stats":cache.stats()},
      "limitations":"Synthetic repeated-value workload, one host. Palette binding excludes preparation; checked-slots includes identity verification. Template timing excludes exact equivalence verification; no hardware/SDK comparison."}
    print(json.dumps(data,indent=2))
if __name__=="__main__":main()
