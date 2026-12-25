"""A43: verified closures. Tests are in tests/test_a43_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


add("AR-176", "science_a43.model_report science_a43.ising_to_qubo science_a43.truncate_qubo", "QUBO and Ising forms agree on every point of small models; optimum to 24 variables, resources and a bound for rounding. Larger models get resources only.")
add("AR-177", "science_a43.ising_energy science_a43.ising_to_qubo science_a43.model_report", "Ising energies and the conversion both ways checked on all spin settings of small models; exact ground states to 24 spins.")
add("AR-293", "science_a43.schwinger_study science_a43.schwinger_circuit science_a43.schwinger_hamiltonian", "Lattice Schwinger model to 10 sites by Trotter circuits against the matrix exponential, with gate counts. Ideal simulation; one model, not a general physics library.")
add("AR-298", "science_a43.robust_pulse_study", "Optimised two-axis pulse against a square pulse over a range of detunings, with cost. Two-level model without decay, leakage or rise times; not for a device as it is.")
add("AR-300", "symbolic_a43.symbolic_unitary symbolic_a43.prove_equivalent symbolic_a43.symbolic_expectation symbolic_a43.check_numeric", "SymPy matrices, identities and expectation values to 4 qubits, checked against numbers. A False identity answer means not shown.")
add("AR-301", "science_a43.sensing_study", "Fisher information of single and GHZ probes with dephasing against the textbook formulas, and a seeded parity experiment. Ideal preparation and readout.")
add("CMP-056", "lowering_a43.route_moves", "Qubits placed on a validated movable-atom grid to shorten travel, moves replayed and checked; unvalidated profiles refused. Search by swaps, not optimal; no device.")
add("CMP-093", "lowering_a43.lower_to_waveforms lowering_a43.lower_analog", "Gate circuits and neutral-atom programs sampled into waveforms only for a declared profile, with amplitude, overlap and step checks. No pulse is run.")
add("CMP-121", "lowering_a43.to_quilt lowering_a43.check_quilt", "Quil-T text for calibrated gates, parsed by pyQuil 4; a written subset with sampled waveforms. No Quil-T compiler or device was used.")
add("CMP-100", "cluster_a43.plan_distribution cluster_a43.run_mpi", "State vector on 2 or 4 MPI ranks equal to one process; traffic per rank as planned and peak array memory traced. One computer; not tested between machines.")
add("V2-086", "cluster_a43.run_tasks cluster_a43.run_mpi", "Sweep and sparse work on Dask, Ray and MPI workers gives the serial result; time and bytes reported. One computer; workers were slower than serial at this size.")
add("DATA-011", "sources_a43.read_delta sources_a43.read_iceberg", "Delta and Iceberg tables read at a pinned version with the same checksum after later writes. Local files and a SQLite catalog; no cloud storage was used.")
add("DATA-016", "sources_a43.read_kuzu", "Node keys and edge weights read unchanged from a Kuzu database opened read-only. One embedded database, no longer developed upstream; no server databases.")
add("DATA-017", "sources_a43.extract_fields sources_a43.confirm sources_a43.document_text", "Label and value lines from text, HTML and Word with every doubt listed; values need confirmation by a person. No PDF, images or tables of free layout.")
add("REV-030", "market_a43.build_package market_a43.verify_package market_a43.publish market_a43.install", "Ed25519-signed packages; unsigned, changed, unknown-signer and unsafe ones are refused before writing. A local folder index; no hosted market, revocation or review.")
