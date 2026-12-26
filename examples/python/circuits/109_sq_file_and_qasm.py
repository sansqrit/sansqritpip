"""Run a .sq file from disk and export its gates as OpenQASM.
The exported text imports back with the same gate counts.
"""
from pathlib import Path
from sansqrit import CircuitIR, run_file

Path("kickback.sq").write_text("""
simulate(2) {
    X(1)
    H(0)
    H(1)
    CNOT(0, 1)
    H(0)
    p = probabilities()
    export_qasm3("kickback.qasm")
}
""", encoding="utf-8")
env = run_file("kickback.sq")
circuit = CircuitIR.from_qasm(Path("kickback.qasm").read_text(encoding="utf-8"))

assert all(bits.endswith("1") for bits, p in env["p"].items() if p > 1e-12)
assert circuit.count_ops() == {"X": 1, "H": 3, "CNOT": 1}
print(env["p"])
