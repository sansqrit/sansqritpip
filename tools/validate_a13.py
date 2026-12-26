"""Seeded matrix plan benchmark, not a general speedup or hardware claim."""
import json,time,tempfile,tracemalloc
import numpy as np
from sansqrit.matrix_engine import SparseMatrix,MatrixEngine
from sansqrit.matrix_a13 import SelectedFormulaStore,multiply_sparse_chain
from sansqrit.matrix_a12 import selected_plan,matrix_chain_plan
from sansqrit.compiler_a13 import CompileCache
from sansqrit.quantum.circuit_ir import CircuitIR
def measure(fn):
    tracemalloc.start();t=time.perf_counter();r=fn();elapsed=time.perf_counter()-t;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return r,{"seconds":elapsed,"python_allocation_peak_bytes":peak}
def run():
    rows=[];rng=np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as d:
        for density in (.02,.15,.45):
            X=rng.normal(size=(64,64))*(rng.random((64,64))<density);Y=rng.normal(size=(64,64))*(rng.random((64,64))<density)
            a,b=map(SparseMatrix.from_dense,(X,Y));positions=[(i,i) for i in range(64)];store=SelectedFormulaStore(d+f"/plan-{density}.sqlite")
            plan,cold=measure(lambda:store.plan(a,b,positions));_,warm=measure(lambda:store.plan(a,b,positions));values,bind=measure(lambda:plan.evaluate(a,b))
            baseline,full=measure(lambda:X@Y)
            np.testing.assert_allclose(list(values.values()),np.diag(baseline),atol=1e-10)
            rows.append({"density":density,"input_nnz":[a.nnz,b.nnz],"selected":len(positions),"terms":len(plan.terms),"cold":cold,"warm":warm,"rebind":bind,"numpy_full":full,"verified":True,"stats":store.stats})
    cache=CompileCache();c=CircuitIR(4).h(0).cx(0,1).cx(1,2).cx(2,3)
    a,cold=measure(lambda:cache.compile(c,verify=True));b,warm=measure(lambda:cache.compile(c,verify=True))
    return {"selected_benchmarks":rows,"compiler_cache":{"cold":cold,"warm":warm,"verified":a.manifest()==b.manifest(),"stats":cache.stats()},"scope":"single seeded host, tracemalloc Python allocations only; dense BLAS and persistent validated lookup have different overheads"}
if __name__=="__main__": print(json.dumps(run(),indent=2))
