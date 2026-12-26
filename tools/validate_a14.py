"""Seeded bounded local measurements; no speed/advantage guarantee."""
import json,sys,time,tempfile,os
import numpy as np
from scipy.linalg import toeplitz,circulant
from sansqrit.matrix_a9 import *
from sansqrit.matrix_a10 import encode_expression
from sansqrit.matrix_a14 import *
from sansqrit.compiler_a14 import route_candidates
from sansqrit.quantum import CircuitIR
from sansqrit.qec_a14 import distance,degenerate_decoder
from sansqrit.noise_a14 import trajectories
from sansqrit.noise_a11 import exact_noisy,NoiseModel
from sansqrit.quantum.information import amplitude_damping
def timed(fn,n=5):
    t=[];r=None
    for _ in range(n):
        start=time.perf_counter();r=fn();t.append(time.perf_counter()-start)
    return r,{"median_seconds":float(np.median(t)),"p95_seconds":float(np.percentile(t,95)),"repeats":n}
def main(path):
    rng=np.random.default_rng(14);report={"seed":14,"scope":"local CPU, synthetic inputs, logical/storage model not peak RSS"}
    report["routing"]=[]
    for n in (3,4,5):
        for _ in range(5):
            c=CircuitIR(n).h(0)
            for _ in range(12):
                a,b=map(int,rng.choice(n,2,replace=False));c.cx(a,b)
            r=route_candidates(c,[(i,i+1) for i in range(n-1)])
            report["routing"].append({"wires":n,"baseline":r["candidates"][0]["metrics"],"selected":r["selected"]["metrics"],"method":r["selected"]["name"],"exact_verified":r["selected"]["exact_verified"]})
    report["fft"]=[]
    for n in (64,256,1024):
        a=rng.normal(size=n)+1j*rng.normal(size=n);b=a.copy();v=rng.normal(size=n)+1j*rng.normal(size=n)
        for kind,dense_fn,op_fn in [("circulant",lambda:circulant(a),lambda:FFTMatvec(a)),("toeplitz",lambda:toeplitz(a,b),lambda:FFTMatvec(a,b))]:
            d,dt=timed(dense_fn);o,ot=timed(op_fn);y,dy=timed(lambda:d@v);z,oz=timed(lambda:o.apply(v))
            report["fft"].append({"kind":kind,"n":n,"dense_setup":dt,"fft_setup":ot,"dense_apply":dy,"fft_apply":oz,"max_error":float(np.max(abs(y-z))),**o.report()})
    a=matrix(rng.normal(size=(4,4)));root=kron(a,a);roots=[add(root,diagonal(np.full(16,i))) for i in range(1,21)]
    with tempfile.TemporaryDirectory() as d:
        p=d+"/dag.db";s=MerkleExpressionStore(p)
        raw,rt=timed(lambda:[encode_expression(e) for e in roots])
        start=time.perf_counter();stats=[s.put(e) for e in roots];write=time.perf_counter()-start
        start=time.perf_counter();assert all(s.get(e.digest).digest==e.digest for e in roots);read=time.perf_counter()-start
        report["merkle"]={"roots":len(roots),"independent_serialized_bytes":sum(map(len,raw)),"shared_node_payload_bytes":stats[-1]["logical_bytes"],"sqlite_file_bytes":os.path.getsize(p),"independent_encode":rt,"persistent_write_seconds":write,"persistent_read_seconds":read,"roundtrip":True}
    report["qec"]=[]
    for code in ("five_qubit","steane","shor"):
        r=distance(code);d=degenerate_decoder(code,.1)
        report["qec"].append({"code":code,"distance":r,"failure_probability":d["failure_probability"],"decoder_build_seconds":d["build_seconds"],"errors":d["enumerated_errors"]})
    c=CircuitIR(1).x(0);m=NoiseModel(calibration_id="synthetic",gate_channels={"X":amplitude_damping(.3)})
    exact=exact_noisy(c,m)["probabilities"];report["trajectory"]=[]
    for shots in (1000,5000,20000):
        r=trajectories(c,m,shots=shots,seed=14)
        report["trajectory"].append({**r,"reference":exact,"max_error":max(abs(r["counts"].get(k,0)/shots-v) for k,v in exact.items())})
    open(path,"w").write(json.dumps(report,indent=2))
if __name__=="__main__":main(sys.argv[1])
