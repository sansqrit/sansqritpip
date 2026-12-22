"""Alpha 8 evidence-scoped status changes."""
P="partial";A="available"
CHANGES={}
def add(ids,state,api,note):
    for i in ids.split():CHANGES[i]=(state,["sansqrit."+x for x in api.split()],note)
add("AR-007 CG-014 CG-015 V2-078",P,"tensor_a8.selected_amplitude Emulator.amplitude","Exact selected amplitudes via greedy edge contraction, individual tensor bound and estimated operations; no arbitrary large state or sampling, global memory calibration pending.")
add("AR-016",P,"tensor_a8.lightcone Emulator.expectation","Exact backward causal cone for local Pauli observables; dense reduced-state bound, arbitrary observable and noise cones pending.")
add("AR-019",P,"tensor_a8.operator_schmidt","Two-qubit operator Schmidt SVD with tolerance; general tensor decomposition pending.")
add("AR-020 V2-083",P,"tensor_a8.cut_amplitude","Exact bipartition selected amplitude reconstruction with reported cut count and branch overhead; observable shot reconstruction and uncertainty pending.")
add("AR-086",A,"qec_a8.toric_code qec_a8.toric_experiment","Periodic square CSS check construction, rank/commutation and all single faults tested on d=3,4; perfect-syndrome X-error experiment with Wilson interval, no circuit-level noise.")
add("AR-105 CG-030",P,"qec_a8.graph_matching","Exact cardinality matching on two-endpoint checks via shortest paths and bounded subset DP; weighted, boundary and large graph decoder pending.")
add("AR-124",P,"qec_a8.toric_experiment","Seeded perfect-syndrome rates and confidence intervals by distance; finite-size scaling and threshold inference pending.")
add("AR-130",P,"dynamics_a8.trajectories","Seeded local CPTP pure-state trajectories; analytic damping/dephasing checks, no continuous stochastic unraveling.")
add("AR-138",A,"dynamics_a8.thermal_channel dynamics_a8.trajectories","Zero-temperature generalized amplitude damping and analytic excited-state decay validated; bounded local channels.")
add("AR-140",P,"dynamics_a8.thermal_channel","Generalized amplitude damping with explicit ground equilibrium fraction; duration/T1/T2 calibration pending.")
add("AR-149",P,"dynamics_a8.spin_echo","Ideal instantaneous X echo cancels constant detuning; finite pulses, multi-qubit scheduling pending.")
add("AR-162 AR-166 AR-168",P,"qudit_a8.QuditState","Bounded mixed-dimensional state propagation with local arbitrary unitary and probabilities; typed compiler/hardware interop pending.")
add("AR-167",A,"qudit_a8.shift qudit_a8.clock","Generalized Weyl shift/clock and commutation tests for dimensions 2,3,7; bounded dimension.")
add("AR-169",P,"qudit_a8.beamsplitter","Truncated two-mode Fock unitary, single-photon 50/50 analytic test; convergence and device model pending.")
add("AR-170",P,"qudit_a8.squeezing","Finite Fock squeezing unitary, parity and vacuum probability checks; cutoff convergence pending.")
add("AR-171",P,"qudit_a8.QuditState qudit_a8.cutoff_population","Fock basis reference with upper-level population warning, no certified truncation error.")
add("AR-181",P,"dynamics_a8.piecewise_evolution","Ordered piecewise-constant Hermitian matrix exponentials; continuous time and adaptive integrator pending.")
add("AR-207",P,"compiler_a8.phase_optimize compile_circuit","Exact numeric CNOT/phase subset resynthesis, all basis columns on randomized four-wire cases, explicit opt-in verified pass; general phase and T-count synthesis pending.")
add("AR-218",P,"compiler_a8.circuit_cost","Additive gate cost and wire depth; classical dependencies and calibration not included.")
