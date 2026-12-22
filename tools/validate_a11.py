"""Reproduce Alpha 11 evidence without external credentials or optional hardware."""
import json,sys,pathlib
import numpy as np
from sansqrit import __version__
from sansqrit.compiler_a11 import fixture_report,differential_fuzz,profile_execution
from sansqrit.matrix_a11 import benchmark_matrix,benchmark_fusion
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.circuit_ir import bell_circuit
from sansqrit.ml_a11 import classification_comparison
from sansqrit.noise_a11 import NoiseModel,exact_noisy,sample_noisy,calibrate_readout
from sansqrit.quantum.advanced import mitigate_readout
from sansqrit.business_a11 import minimal_conflict,rolling_solve
from sansqrit.problem.ir import ProblemIR
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tests"))
from test_a11_development import fixture_cases
def jsonify(x):
    if isinstance(x,np.ndarray):
        return {"real":x.real.tolist(),"imag":x.imag.tolist()} if np.iscomplexobj(x) else x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def main(path):
    a=np.array([[.9,.1],[.1,.9]]);m=NoiseModel(calibration_id="synthetic-v1",readout={0:a,1:a})
    c=bell_circuit();res=exact_noisy(c,m);p=np.array([res["probabilities"].get(format(i,"02b"),0) for i in range(4)])
    mitigated=mitigate_readout(p,np.kron(a,a));ideal=np.array([.5,0,0,.5])
    calib=calibrate_readout({i:sample_noisy(CircuitIR(1).x(0) if i else CircuitIR(1),NoiseModel(calibration_id="synthetic-v1",readout={0:a}),shots=10000,seed=17+i)["counts"] for i in (0,1)})
    x=np.array([[i/10,(-1)**i] for i in range(30)]);y=np.arange(30)%2
    conflict=ProblemIR();conflict.add_variable("x",ub=2);conflict.add_constraint("lower",{"x":1},">=",1);conflict.add_constraint("upper",{"x":1},"<=",0);conflict.add_constraint("redundant",{"x":1},"<=",2)
    roll=ProblemIR(sense="max");roll.add_variables(["a","b"],vtype="binary");roll.set_objective({"a":10,"b":5});roll.add_constraint("cap",{"a":1,"b":1},"<=",1)
    _,prof=profile_execution(c,shots=512,seed=9)
    r={"version":__version__,"matrix_benchmarks":[benchmark_matrix(size=16,density=.1),benchmark_matrix(size=24,density=.8)],"fusion":benchmark_fusion(CircuitIR(2).h(0).rz(.5,0).rx(.2,0).cx(0,1)),"roundtrip":fixture_report(fixture_cases(),("sqir","sq","qasm2","qasm3","svg")),"fuzz":differential_fuzz(cases=100),"profile":prof,"readout":{"calibration":calib,"observed":p,"mitigated":mitigated,"unmitigated_l2":float(np.linalg.norm(p-ideal)),"mitigated_l2":float(np.linalg.norm(mitigated["probabilities"]-ideal))},"qml":classification_comparison(x,y,shots=128),"conflict":minimal_conflict(conflict),"rolling":rolling_solve(roll,{"a":0,"b":1},frozen=["b"])}
    pathlib.Path(path).write_text(json.dumps(r,default=jsonify,indent=2,allow_nan=False))
    print("Round-trip",r["roundtrip"]["counts"],"fuzz",r["fuzz"]["passed"],"/",r["fuzz"]["cases"],"qml shots",r["qml"]["shots"],"mitigation",r["readout"]["unmitigated_l2"],"->",r["readout"]["mitigated_l2"])
    assert r["fuzz"]["passed"]==r["fuzz"]["cases"] and not r["roundtrip"]["counts"].get("failed",0)
if __name__=="__main__":main(sys.argv[1])
