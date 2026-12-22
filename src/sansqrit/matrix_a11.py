"""Reproducible cold/warm matrix engine benchmark with identical complex128 inputs."""
from __future__ import annotations
import time,tracemalloc,platform
import numpy as np
from .matrix_engine import MatrixEngine,SparseMatrix
from .errors import ValidationError

def benchmark_matrix(*,size=24,density=0.2,repeats=5,seed=0):
    """Includes conversion costs separately; no generic speedup claim.

    Python tracemalloc captures tracked allocations, not complete native RSS.
    Every run checks numeric values against dense BLAS, including changed bindings.
    """
    import scipy
    from . import __version__
    if type(size)!=int or not 2<=size<=64 or not 0<density<=1 or type(repeats)!=int or not 1<=repeats<=20:raise ValidationError("benchmark budget")
    rng=np.random.default_rng(seed)
    def mat():
        mask=rng.random((size,size))<density
        return (rng.normal(size=mask.shape)+1j*rng.normal(size=mask.shape))*mask
    A,B=mat(),mat();a,b=SparseMatrix.from_dense(A),SparseMatrix.from_dense(B)
    engine=MatrixEngine(max_terms=max(250000,size**3+size**2))
    samples={}
    def measure(label,fn,ref):
        tracemalloc.start()
        try:
            t=time.perf_counter();r=fn();dt=time.perf_counter()-t;_,peak=tracemalloc.get_traced_memory()
        finally:tracemalloc.stop()
        out=r.to_dense() if isinstance(r,SparseMatrix) else r
        err=float(np.max(np.abs(out-ref)))
        if not np.allclose(out,ref,rtol=1e-10,atol=1e-10):raise ValidationError("matrix benchmark mismatch: "+label)
        samples.setdefault(label,[]).append({"seconds":dt,"tracked_peak_bytes":peak,"max_abs_error":err})
    ref=A@B
    measure("formula_cold",lambda:engine.multiply(a,b),ref)
    for i in range(repeats):
        # Preserve sparsity patterns; change complex values in each repeat.
        x=A*(i+2+0.1j);y=B*(0.5-0.03j*i);xx=SparseMatrix.from_dense(x);yy=SparseMatrix.from_dense(y);target=x@y
        measure("formula_warm",lambda:engine.multiply(xx,yy),target)
        measure("numpy_blas",lambda:x@y,target)
        measure("scipy_csr_including_conversion",lambda:engine.multiply_adaptive(xx,yy,method="csr")[0],target)
        measure("matrix_dense_including_conversion",lambda:engine.multiply_adaptive(xx,yy,method="dense")[0],target)
    return {"schema":"sansqrit.matrix-benchmark/1","version":__version__,"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"dtype":"complex128","size":size,"requested_density":density,"left_nnz":a.nnz,"right_nnz":b.nnz,"seed":seed,"repeats":repeats,"cache":engine.stats,"samples":samples,"scope":"bounded local CPU; tracked Python allocations, not peak process RSS; BLAS preconverted arrays, other paths as labeled"}

def benchmark_fusion(c,*,repeats=3):
    from .compiler import compile_circuit
    from .emulator import Emulator
    from .quantum.simulator import circuit_unitary
    from .compiler_a10 import digest
    if c.n_qubits>6 or c.n_clbits or not c.is_bound() or any(not i.is_gate or i.condition for i in c) or not 1<=repeats<=20:raise ValidationError("fusion reference budget")
    engine=MatrixEngine();ref=circuit_unitary(c,max_qubits=6);runs=[]
    for fused in (False,True):
        for _ in range(repeats):
            t=time.perf_counter();x=compile_circuit(c,engine=engine,fuse=fused);compile_s=time.perf_counter()-t
            t=time.perf_counter();state,_=Emulator(engine=engine).state(x.circuit,backend="dense");eval_s=time.perf_counter()-t
            if not np.allclose(ref,circuit_unitary(x.circuit,max_qubits=6),atol=1e-9) or not np.allclose(state,ref[:,0]):raise ValidationError("fusion semantics mismatch")
            runs.append({"fused":fused,"compile_seconds":compile_s,"evaluation_seconds":eval_s,"operations":len(x.circuit)})
    return {"fingerprint":digest(c),"runs":runs,"cache":engine.stats,"verified":True}

def inspect_plan(engine,a,b,*,max_terms=10000):
    """Inspectable symbolic output terms, slot coefficients and evaluated results."""
    p=engine.plan(a,b)
    if len(p.terms)>max_terms:raise ValidationError("inspection term limit")
    result=engine.multiply(a,b)
    def val(z):return [float(z.real),float(z.imag)]
    return {"fingerprint":p.fingerprint(),"left_shape":a.shape,"right_shape":b.shape,
            "terms":[{"output":[i,j],"left_slot":x,"right_slot":y,"left_value":val(a.entries[x][2]),"right_value":val(b.entries[y][2]),"product":val(a.entries[x][2]*b.entries[y][2])} for i,j,x,y in p.terms],
            "result":[{"coordinate":[i,j],"value":val(v)} for i,j,v in result.entries],"cache":dict(engine.stats)}
