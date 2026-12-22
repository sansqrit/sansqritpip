"""Run independently reproducible acceptance experiments and emit evidence."""
import json,sys,pathlib
import numpy as np
from sansqrit.quantum.circuit_ir import CircuitIR,bell_circuit
from sansqrit.quantum.observables import PauliSum
from sansqrit.information_a19 import *
from sansqrit.qec_a19 import *
from sansqrit.dynamics_a19 import dynamics_reference,spectroscopy_benchmark,rabi_ramsey
from sansqrit.models_a19 import QuditCircuit,fock_convergence,fourier,shift

def experiments():
    v=np.array([1,0,0,1])/np.sqrt(2);rho=.8*np.outer(v,v)+.2*np.eye(4)/4
    X=np.array([[0,1],[1,0]]);Z=np.diag([1,-1]);c=bell_circuit()
    shadows={}
    for width in (2,3,4,5,6):
        circuit=CircuitIR(width).h(0)
        for q in range(1,width):circuit.cx(0,q)
        words=["X"*width,"Z"+"I"*(width-2)+"Z","I"*(width-1)+"Z"]
        shadows[str(width)]=shadow_experiment(circuit,words,shots=8192,seeds=(3,5,7))
    qec={c:stabilizer_benchmark(c,.04,trials=4000,seed=42) for c in ('five_qubit','steane7','shor9')}
    reps=[repetition_benchmark(d,.12,trials=4000,seed=41+d) for d in (3,5,7)]
    qc=QuditCircuit((2,3,5)).append(fourier(3),(1,)).append(shift(5),(2,))
    mixed={"resources":qc.resources(),"nonzero_probabilities":(abs(qc.statevector())**2)[abs(qc.statevector())>1e-10].tolist(),
           "sample_counts":[[list(k),n] for k,n in qc.sample(4096,17).items()]}
    return {
      "information":{"mixed":information_experiment(rho,np.eye(4)/4,shots=8192,seeds=(1,3,5,7,9)),
                     "povm":povm_sample(v,[np.outer(v,v),np.eye(4)-np.outer(v,v)],shots=4096),
                     "state_discrimination":discrimination_experiment([1,0],[2**-.5,2**-.5]),
                     "chsh":chsh_experiment(v,[Z,X,(Z+X)/np.sqrt(2),(Z-X)/np.sqrt(2)]),
                     "qfi":pure_qfi_pauli(v,"ZI"),"grouping":grouped_expectation(c,PauliSum(2,{"ZZ":1,"ZI":.2,"XX":.3})),
                     "shadows":shadows},
      "error_correction":{"stabilizer":qec,"repetition":reps,"distance":repetition_distance(.12,1000,.01),
                          "matching":matching_benchmark(7,.12,trials=1000,seed=42),"decoder_comparison":compare_decoders(5,.12,trials=1200,seed=5)},
      "dynamics":{"analytic":dynamics_reference(),"spectroscopy":spectroscopy_benchmark(),"rabi_ramsey":rabi_ramsey([0,.0005,.001,.002,.003,.004],drive_rad_per_second=1000,detuning_rad_per_second=300,pulse_seconds=np.pi/2000)},
      "models":{"qudit":mixed,"fock":fock_convergence()}}
if __name__=="__main__":
    result=experiments();pathlib.Path(sys.argv[1]).write_text(json.dumps(result,indent=2));print("A19 acceptance evidence generated")
