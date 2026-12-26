"""Repeatable Alpha 6 benchmark; optional 500-wire cluster run (~seconds)."""
import json,platform,time,statistics,tracemalloc
import numpy as np
import sansqrit as sq
from sansqrit.weighted_dd import DDManager,circuit_state,encode_dd,decode_dd
from sansqrit.quantum import StatevectorSimulator
from sansqrit.errors import FeatureNotAvailableError

def timed(fn,repetitions=11):
    vals=[]
    for _ in range(repetitions):
        t=time.perf_counter();fn();vals.append((time.perf_counter()-t)*1000)
    return {"median_ms":statistics.median(vals),"p95_ms":float(np.percentile(vals,95)),"repetitions":repetitions}

def main():
    rng=np.random.default_rng(6)
    a=rng.normal(size=(96,96))+1j*rng.normal(size=(96,96));b=rng.normal(size=(96,96))+1j*rng.normal(size=(96,96))
    a[rng.random(a.shape)<.90]=0;b[rng.random(b.shape)<.90]=0
    sa,sb=map(sq.SparseMatrix.from_dense,(a,b));eng=sq.MatrixEngine();p=eng.plan(sa,sb);av=np.array([x[2] for x in sa.entries]);bv=np.array([x[2] for x in sb.entries]);co,v=p.bind_values(av,bv,method="numpy")
    native={"terms":len(p.terms),"output_slots":len(co),"numpy_bind":timed(lambda:p.bind_values(av,bv,method="numpy"),31),"numpy_max_error":float(np.max(abs(v-np.array([(a@b)[i,j] for i,j in co]))))}
    try:
        _,x=p.bind_values(av,bv,method="cpp");native["cpp_bind"]=timed(lambda:p.bind_values(av,bv,method="cpp"),31);native["cpp_numpy_max_error"]=float(np.max(abs(x-v)))
    except FeatureNotAvailableError:native["cpp_bind"]=None
    m=DDManager();d=m.identity(500);r=d@d;data=encode_dd(r);assert decode_dd(data).entry((1<<500)-1,(1<<500)-1)==1
    # 500 connected cluster-state circuit; state has 2**500 nonzero amplitudes mathematically.
    c=sq.CircuitIR(500)
    for q in range(500):c.h(q)
    for q in range(499):c.cz(q,q+1)
    t=time.perf_counter();s=circuit_state(c);elapsed=(time.perf_counter()-t)*1000
    ids=[0,1,3,7,123456789,(1<<500)-1];expected=2**(-250);err=max(abs(s.entry(i,0)/expected-(-1)**((i&(i>>1)).bit_count()%2)) for i in ids)
    st=encode_dd(s);restored=decode_dd(st);assert max(abs(restored.entry(i,0)-s.entry(i,0)) for i in ids)==0
    shots=timed(lambda:s.manager.sample_column(s,20,seed=2),5)
    # same workload boundary: preconstructed matrices, multiplication only, dense small reference
    a=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16));b=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16));m=DDManager();aa=m.from_dense(a);bb=m.from_dense(b);dd=aa@bb
    small={"random_dimension":16,"dd_nodes_a":aa.node_count,"dd_nodes_b":bb.node_count,"raw_complex_bytes_a":a.nbytes,"dd_encoded_bytes_a":len(encode_dd(aa)),"dd_product":timed(lambda:aa@bb,11),"numpy_product":timed(lambda:a@b,11),"max_error":float(np.max(abs(dd.to_dense()-a@b)))}
    print(json.dumps({"python":platform.python_version(),"platform":platform.platform(),"numpy":np.__version__,"formula_binding":native,"identity_500":{"nodes":r.node_count,"encoded_bytes":len(data)},"cluster_500":{"gates":len(c),"reachable_nodes":s.node_count,"resident_nodes_at_end":len(s.manager.nodes)-1,"state_encoded_bytes":len(st),"construction_ms_single":elapsed,"relative_amplitude_error_selected":float(err),"sample_20":shots},"random_matrix":small,"limitations":"Single host, synthetic workload; one cluster construction; encoded bytes not RSS. Native binding excludes output sparse reconstruction; DD multiplication excludes encoding/materialization. No external SDK/HPC/GPU benchmarks."},indent=2))
if __name__=="__main__":main()
