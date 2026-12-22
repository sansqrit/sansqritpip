"""Sansqrit quantum layer: typed circuit IR, symbolic parameters, reference simulator, primitives,
gradients, optimisers and circuit-level algorithms (all answers decoded from samples or exact
expectations, never hardcoded)."""
from .circuit_ir import (INSTRUCTION_SET, SQIR_SCHEMA, CircuitIR, Instruction, bell_circuit, canonical_name, ghz_circuit,
                         qft_circuit)
from .gradients import GradientResult, finite_difference_gradient, parameter_shift_gradient, spsa_gradient
from .observables import PauliSum, h2_hamiltonian_sto3g, maxcut_hamiltonian
from .optimizers import OptimizerResult, OptimizerState, minimize
from .parameters import Parameter, ParameterExpression, ParameterVector, cos, exp, parse_expression, sin, sqrt
from .primitives import Estimator, EstimatorResult, Sampler, SamplerResult, expectation
from .qasm_io import circuit_to_qasm2, circuit_to_qasm3, parse_qasm
from .simulator import StatevectorSimulator, circuit_unitary, equivalent, statevector_from_legacy_engine
from .textbook import (AlgorithmResult, amplitude_estimation, bb84, bernstein_vazirani, deutsch_jozsa, gf2_nullspace,
                       grover_circuit, grover_diffusion, grover_oracle, grover_search, hadamard_test,
                       iterative_phase_estimation, phase_estimation, quantum_counting, simon, simon_oracle,
                       state_preparation_unitary, superdense_coding, swap_test, teleport_state)
from .variational import (ANSATZ_REGISTRY, QAOAResult, QuantumKernelClassifier, VariationalClassifier, VQEResult, get_ansatz,
                          hardware_efficient_ansatz, qaoa, qaoa_ansatz, qaoa_maxcut, quantum_kernel_matrix, real_amplitudes,
                          register_ansatz, vqe, zz_feature_map)

from .information import (partial_trace, entropy, mutual_information, fidelity, concurrence, schmidt,
    kraus_to_choi, choi_to_kraus, apply_channel, process_fidelity, pauli_transfer, povm_probabilities,
    lindblad, negativity, amplitude_damping, pauli_product, operator_product, commutator)
from .derivatives import gradient, jacobian, hessian, quantum_metric, natural_gradient
from .protocols import boolean_oracle, deutsch_jozsa_table, increment, entanglement_swapping, repetition_experiment

from .chemistry import jordan_wigner, hermitian_pauli, active_space, sector_hamiltonian, fci, hubbard_terms, read_xyz, rhf, one_body_terms, molecular_terms
from .research_algorithms import vqd, imaginary_time_reference, block_encoding, symmetry_postselection, maximum_likelihood_amplitude
from .heisenberg import propagate, expectation_zero

from .algorithms_a7 import qsp_response, lcu_block, krylov_ritz, subspace_eigensystem, hhl_demo, adapt_vqe, shor_order_demo
from .info_a7 import renyi_entropy, relative_entropy, holevo, conditional_entropy, logarithmic_negativity, helstrom, quantum_fisher_unitary, chsh, phase_damping, graph_state

__all__ = [n for n in dir() if not n.startswith("_")]
