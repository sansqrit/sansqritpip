"""Scoped research comparisons against independent dense state/unitary references."""
import json,sys,time,tracemalloc
import numpy as np
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.matrices import pauli_string_matrix
from sansqrit.compiler_a9 import pauli_propagate,zx_local
from sansqrit.tensor_a8 import lightcone,local_expectation,cut_amplitude,operator_schmidt
from sansqrit.decision_diagram import AmplitudeDAG
from sansqrit.research_a16 import ordered_dd
from sansqrit.quantum.simulator import instruction_matrix

def measure(f):
    tracemalloc.start();t=time.perf_counter()
    try:v=f()
    finally:
        sec=time.perf_counter()-t;peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    return v,{"seconds":sec,"python_peak_traced_bytes":peak}

def main():
    rows=[]
    for n in (3,4,5,6):
        c=CircuitIR(n).h(0).cx(0,1).h(n-1).h(n-1)
        if n>3:c.h(2).cx(2,3)
        o=PauliSum.single(n,{0:"Z",1:"Z"});p,ref=measure(c.statevector);U,unit=measure(c.unitary_matrix)
        measured,pa=measure(lambda:pauli_propagate(c,"Z"+"I"*(n-1)))
        np.testing.assert_allclose(measured[0]*pauli_string_matrix(measured[1][::-1]),U@pauli_string_matrix(("Z"+"I"*(n-1))[::-1])@U.conj().T,atol=1e-10)
        lc,lt=measure(lambda:local_expectation(c,{0:"Z",1:"Z"}));assert abs(lc-o.expectation(p))<1e-10
        cut,ct=measure(lambda:cut_amplitude(c,list(range(0,n,2)),0));assert abs(cut["amplitude"]-p[0])<1e-10
        dag,dt=measure(lambda:AmplitudeDAG.from_dense(p));np.testing.assert_allclose([dag.amplitude(i) for i in range(len(p))],p,atol=1e-10)
        dd,ddt=measure(lambda:ordered_dd(c));np.testing.assert_allclose([dd["amplitude"](k) for k in range(len(p))],p,atol=1e-10)
        z,zt=measure(lambda:zx_local(c));np.testing.assert_allclose(z.unitary_matrix(),U,atol=1e-10)
        m=instruction_matrix(c.instructions[1]);f,ft=measure(lambda:operator_schmidt(m));np.testing.assert_allclose(sum(np.kron(a,b) for a,b in f),m,atol=1e-10)
        rows.append({"width":n,"operations":len(c),"dense_state":{**ref,"bytes":p.nbytes},"dense_unitary":{**unit,"bytes":U.nbytes},"pauli":{**pa,"word_length":n},"lightcone":{**lt,"active_wires":lightcone(c,[0,1])[0].n_qubits},"cut":{**ct,"branches":cut["branches"],"cuts":cut["cuts"]},"amplitude_dag":{**dt,"nodes":len(dag.nodes),"construction_requires_dense_input":True},"ordered_dd":{**ddt,"winner":dd["winner"],"candidates":dd["candidates"]},"zx_local":{**zt,"before":len(c),"after":len(z)},"schmidt":{**ft,"rank":len(f)},"verified":True})
    print(json.dumps({"rows":rows,"scope":"small structured CPU fixtures; Python allocation trace not RSS; operator-Schmidt/cutting selected amplitudes only; ZX-inspired rewrites not general ZX calculus"},indent=2))
if __name__=="__main__":main()
