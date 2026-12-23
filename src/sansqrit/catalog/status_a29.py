"""A29: verified closures only. Tests are in tests/test_a29_*.py, measurements in docs/STRUCTURE_RESULTS.md."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a if not a.startswith("tools/") else a for a in apis.split()], note)


# ---- exchange with other compilers
add("CMP-123", "qir_a29.to_qir qir_a29.check_qir qir_a29.verify_qir qir_a29.qir_bitcode", "Text and bitcode for gates followed by measurements. LLVM verifies both, the reader checks the profile, and the distributions are exact. Branches are refused.")
add("CMP-124", "qir_a29.to_qir qir_a29.from_qir qir_a29.QirProgram", "Measurement in the middle, reset and forward branches on measured bits. Exact against the block graph and sampled by Microsoft's simulator. Loops that wait for measurements are refused.")
add("CG-011", "bridges_a29.run_qir qir_a29.from_qir qir_a29.lower_gates", "Checked text runs on the QIR simulator of Microsoft's QDK and gives the exact distribution within chance. Unknown instructions, wrong types and other control flow raise an error first.")
add("CMP-127", "mlir_a29.to_mlir mlir_a29.check_mlir mlir_a29.lower_mlir mlir_a29.run_mlir", "Text in the qc dialect of MQT Core 4. Its verifier accepts it, its compiler lowers it to QIR, and both agree with the exact result. Loops that wait for a measurement are refused.")
add("CMP-122", "bridges_a29.to_pytket bridges_a29.from_pytket bridges_a29.pytket_report", "All 44 gates have the same matrix in both directions, global phase included. pytket's own predicates report gate set, connections, size and conditions.")
add("CMP-129", "bridges_a29.to_pyzx bridges_a29.from_pyzx", "Circuits of gates in both directions, equal up to the global phase that PyZX does not record. Measurements, resets and conditions are refused.")
add("CMP-074", "bridges_a29.zx_simplify bridges_a29.SimplifiedCircuit", "PyZX simplifies each stretch of gates; the result is checked with matrices or by MQT QCEC, otherwise nothing is changed. Measurements, resets and conditions stay as they were.")
add("CMP-138", "bridges_a29.check_equivalence bridges_a29.EquivalenceReport", "MQT QCEC with decision diagrams, ZX calculus and random inputs. Equal, different and undecided within the time limit are told apart in tests. A global phase is not compared.")
add("CMP-125", "bridges_a29.to_qsharp bridges_a29.run_qsharp", "Source with branches and bounded loops. Microsoft's Q# compiler accepts it and its simulator gives the exact distribution within chance. Usage statistics of that package are switched off unless you set them.")
add("CMP-119", "pulse_a29.to_braket_qasm pulse_a29.check_braket_qasm pulse_a29.run_braket_qasm pulse_a29.BraketProfile", "Profile taken from the device's own description. Same state as Braket's simulator for all gates. Fourteen unsupported inputs are refused before anything is submitted. No paid device was used.")
add("CMP-133", "pulse_a29.to_openpulse pulse_a29.from_openpulse pulse_a29.PulseSet pulse_a29.PulseProfile", "Frames, five kinds of waveforms and calibrations for standard gates; the OpenPulse reference parser reads them back unchanged. Gates without a calibration and pulses outside the limits are refused. No device was used.")
# ---- compressed states and matrices
add("MS-019", "weighted_dd.DDManager structures_a29.NearManager tools/structure_report.py", "Six kinds of matrices, random ones included, against dense, sparse and MQT's diagrams: same node counts as MQT and exact entries. Random matrices take more memory than dense.")
add("MS-020", "structures_a29.NearManager structures_a29.apply_diagram tools/structure_report.py", "Products are exact within 1e-9 and compared with dense, CSR and MQT DDSIM in time and memory. MQT is much faster; dense wins for unstructured matrices.")
add("CG-036", "structures_a29.circuit_diagram structures_a29.sift structures_a29.OrderedDiagram", "Levels are exchanged in place while the circuit runs; every bit keeps its meaning. Nodes, memory and time against a fixed order for six circuits, with a node limit. It pays only when the order matters.")
add("MS-022", "structures_a29.Train tools/structure_report.py", "States and matrices as tensor trains: number of tensors, bond, fidelity, time and bytes against dense arrays, with a bound on the error that the measured distance never exceeds.")
add("ME-067", "tools/structure_report.py", "Five workloads at 12 to 500 qubits on four representations: amplitudes, nodes, bond or bytes, exactness and time for each, and which ones reach a limit.")
add("LUT-09", "matrix_engine.MatrixEngine.multiply_adaptive tools/structure_report.py", "Time and peak memory of all five ways to multiply six kinds of matrices, the automatic choice and how much slower it is than the fastest.")
add("MS-023", "sampler_a29.StabilizerState", "Stored tableaus with a checksum. All 256 expectations of random four-qubit states and their samples agree with the full vector. Other gates are refused by name.")
add("CG-027", "sampler_a29.frame_sample sampler_a29.SampleTable sampler_a29.PauliNoise sampler_a29.stim_text", "One reference run, then 64 shots at a time. Agrees with the exact noisy distribution, with measurement, reset and conditions, and with Stim. Time and memory are in the results; Stim is faster for larger codes.")
add("CMP-099", "sampler_a29.frame_sample sampler_a29.SampleTable.parity", "Syndromes of the repetition code: silent without errors, right for a known error, with the calculated rate for wrong readings, and equal to Stim's within chance. Non-Clifford gates are refused.")
