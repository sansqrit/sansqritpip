"""A40: verified closures. Tests are in tests/test_a40_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


add("AR-199", "pathsum_a40.PathSum pathsum_a40.prove_equal", "Circuits as sums over paths; equality for all inputs and named angles, on 60 qubits. Some pairs stay unknown; numbers are never guessed. Checked against matrices.")
add("AR-197", "smt_a40.smt_equal smt_a40.to_smtlib smt_a40.run_smtlib", "Equality of bit-and-phase circuits with a solver of our own and proofs checked by other code; agrees with Z3. 32-bit adders proved in 11 s. No Hadamard gates.")
add("AR-012", "zx_a40.ZXGraph zx_a40.zx_optimize zx_a40.zx_equal", "ZX graphs with phase gadgets and circuit extraction, exact on small circuits. T counts fall; two-qubit gates and depth often rise, several times in some cases.")
add("AR-013", "zh_a40.ZHDiagram", "ZH diagrams with exact amplitudes, checked against matrices and vectors; 60 qubits and 100 gates in 0.06 s. Only shallow circuits tried. No circuit extraction.")
add("AR-003", "stabilizer_train_a40.StabilizerTrain", "Clifford circuit applied to a tensor train: expectations, measurement and sampling, checked against vectors; 300 qubits with 32 T gates at bond 1. Cost grows with T gates.")
add("AR-200", "hoare_a40.verify_triple hoare_a40.weakest_precondition hoare_a40.Assertion", "Weakest preconditions for programs with measurements, branches and bounded loops, loop invariants and expected cost. Floating point, at most 6 qubits and 8 bits.")
add("AR-203", "reversible_lang_a40.ReversibleProgram", "Janus-like language: runs both ways, inverts and compiles to X, CNOT and Toffoli with clean helpers. from-loops and recursion run but have no circuit.")
add("V2-113", "oracle_a40.Oracle oracle_a40.Var oracle_a40.table_oracle", "Oracles from formulas or truth tables; all inputs checked for value, clean helper wires and phase kickback; search simulated. Formula sizes are limited.")
