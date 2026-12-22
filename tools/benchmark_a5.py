"""Deterministic workload-specific Alpha 5 benchmark; no universal scaling claim."""
import json,platform,time,statistics
import numpy as np
import sansqrit as sq
from sansqrit.matrix_codec import encode_matrix,decode_matrix
from sansqrit.matrix_engine import encode_matrix as old_encode

def bench(fn,n=11):
    times=[]
    for _ in range(n):
        t=time.perf_counter();fn();times.append((time.perf_counter()-t)*1000)
    return {"median_ms":statistics.median(times),"p95_ms":float(np.percentile(times,95)),"repetitions":n}

def main():
    c=sq.CircuitIR(500)
    for q in range(0,500,2):c.h(q).cx(q,q+1)
    r=sq.Emulator().run(c,shots=20,seed=1)
    A=sq.SparseMatrix.from_entries((1024,1024),{(i,i):complex((-1)**i) for i in range(1024)})
    rng=np.random.default_rng(1);B=sq.SparseMatrix.from_entries((1024,1024),{(i,i):complex(v) for i,v in enumerate(rng.normal(size=1024)+1j*rng.normal(size=1024))})
    cases=[]
    for tag,M in [("duplicate_diagonal",A),("random_diagonal",B)]:
        encoded=encode_matrix(M);assert decode_matrix(encoded)==M
        cases.append({"fixture":tag,"entries":M.nnz,"smx5_bytes":len(encoded),"previous_codec_bytes":len(old_encode(M)),"raw_coo_with_int64_coordinates_bytes":M.nnz*32,"encode":bench(lambda:encode_matrix(M)),"decode":bench(lambda:decode_matrix(encoded))})
    dag=sq.AmplitudeDAG.uniform(500)
    print(json.dumps({"platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,"factor_500":{"shots":20,"blocks":r.metadata["blocks"],"stored_amplitudes":r.metadata["stored_amplitudes"],"numeric_payload_bytes":r.metadata["stored_amplitudes"]*16,"all_pair_correlations":all(all(k[i]==k[i+1] for i in range(0,500,2)) for k in r.counts),"run":bench(lambda:sq.Emulator().run(c,shots=20,seed=1))},"uniform_dag":{"nodes":len(dag.nodes),"norm_squared":dag.norm_squared()},"codec":cases,"limitations":"Single machine, synthetic matrices; raw COO excludes metadata and Python objects. Factor memory counts only numeric factors, not RSS. No GPU, no generic 500-qubit claim."},indent=2))
if __name__=="__main__":main()
