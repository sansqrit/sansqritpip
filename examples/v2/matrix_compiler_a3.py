from sansqrit import (SparseMatrix, MatrixEngine, CircuitIR, CompilerTarget,
                     compile_circuit, Emulator, kernel_experiment)
from sansqrit.quantum import ghz_circuit

a=SparseMatrix.from_dense([[1,2],[3,4]])
b=SparseMatrix.from_dense([[5,6],[7,8]])
e=MatrixEngine()
print(e.plan(a,b).formulas())
print(e.multiply(a,b).to_dense())
c=CircuitIR(3).h(0).cx(0,2)
compiled=compile_circuit(c,target=CompilerTarget(((0,1),(1,2))),verify=True)
print(compiled.passes,compiled.run(shots=20,seed=7).counts)
print(Emulator().run(ghz_circuit(500),shots=8,seed=7).metadata)
print(kernel_experiment([[0],[1],[2],[3],[4],[5]],[0,0,0,1,1,1]))
