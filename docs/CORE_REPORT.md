# What the matrix core contributes, and what it does not

Made by `python tools/core_report.py --write` with Sansqrit 2.0.0a31 on Windows AMD64, Python 3.14.3, NumPy 2.5.5, one thread. The numbers are in `core_report.json`.

**No method in this package is new.** Each one is established work, listed below with its source. What Sansqrit adds is one way to call them, limits that are checked before memory is used, and a comparison with a second method. No comparison with a graphics card or a cluster was made.

## Methods and their sources

| Part | Module | Established work | New here |
|---|---|---|---|
| Kernels that use the structure of a gate | `core_a31` | Standard in statevector simulators, for example qsim and Qiskit Aer | None. The parts are found from the matrix instead of a list of gate names |
| Product with a stored plan | `product_a27`, `mkl_a31` | Two-stage sparse products (Gustavson 1978); MKL's `mkl_sparse_sp2m` keeps the plan as well | None |
| Expressions as a graph without duplicates | `expression_a31` | Hash-consing (Ershov 1958) and common subexpressions in compilers | None. Limits on work and memory are part of the call |
| Decision diagrams kept across calls | `cache_a31` | QMDD (Miller and Thornton 2006) and MQT Core | None |
| Cutting a circuit into groups | `partition_a31` | Tensor network contraction with slicing (Markov and Shi 2008) and Schrödinger-Feynman simulation | None |
| Matrix product states and limited bonds | `structures_a29` | Vidal 2003 | None |
| Tableaus for Clifford circuits | `stabilizer` | Aaronson and Gottesman 2004 | None |
| Choice of an engine by forecast bytes | `planner_a31` | Aer's automatic method and cost models of tensor network libraries | None. Every refusal is listed with its reason |

## Gate kernels against the plain loop

| Circuit | Qubits | Plain, s | Structured, s | Faster by | Largest difference |
|---|---|---|---|---|---|
| ansatz | 4 | 0.000467 | 0.000499 | 0.936 | 5.55e-17 |
| Fourier transform | 4 | 0.000308 | 0.000311 | 0.99 | 0 |
| ansatz | 8 | 0.000943 | 0.00117 | 0.804 | 1.57e-16 |
| Fourier transform | 8 | 0.000968 | 0.0011 | 0.88 | 0 |
| ansatz | 12 | 0.00297 | 0.00259 | 1.14 | 1.57e-16 |
| Fourier transform | 12 | 0.00484 | 0.00313 | 1.55 | 0 |
| ansatz | 16 | 0.149 | 0.0296 | 5.03 | 2.3e-16 |
| Fourier transform | 16 | 0.333 | 0.0238 | 14 | 0 |
| ansatz | 20 | 2.84 | 1.13 | 2.51 | 1.11e-16 |
| Fourier transform | 20 | 7.45 | 1.28 | 5.8 | 0 |

The structured kernels were slower in 4 of 10 cases: ansatz on 4, Fourier transform on 4, ansatz on 8, Fourier transform on 8. Below 12 qubits Sansqrit therefore uses the plain loop for gates on one or two qubits.

## Sparse products with the same structure and new values

| Matrices | Engine | Plan, s | New values, s | Pays after | Largest difference |
|---|---|---|---|---|---|
| one-qubit gates, 12 qubits | SciPy | 0 | 0.000545 |  | 0 |
| one-qubit gates, 12 qubits | Sansqrit | 0.00978 | 0.000657 |  | 2.7e-15 |
| one-qubit gates, 12 qubits | Sansqrit, left fixed | 0.0167 | 0.000196 | 48 | 0 |
| one-qubit gates, 12 qubits | MKL | 0.000472 | 0.000601 |  | 2.66e-15 |
| two-qubit gates, 12 qubits | SciPy | 0 | 0.00135 |  | 0 |
| two-qubit gates, 12 qubits | Sansqrit | 0.0134 | 0.00342 |  | 1.99e-15 |
| two-qubit gates, 12 qubits | Sansqrit, left fixed | 0.0129 | 0.000979 | 35 | 0 |
| two-qubit gates, 12 qubits | MKL | 0.000547 | 0.00205 |  | 1.99e-15 |
| band of 9, 4096 rows | SciPy | 0 | 0.00296 |  | 0 |
| band of 9, 4096 rows | Sansqrit | 0.0465 | 0.0128 |  | 7.11e-15 |
| band of 9, 4096 rows | Sansqrit, left fixed | 0.0491 | 0.00591 |  | 0 |
| band of 9, 4096 rows | MKL | 0.00242 | 0.00215 | 3 | 5.33e-15 |
| random 0.2 %, 4096 rows | SciPy | 0 | 0.00595 |  | 0 |
| random 0.2 %, 4096 rows | Sansqrit | 0.0549 | 0.0354 |  | 1.99e-15 |
| random 0.2 %, 4096 rows | Sansqrit, left fixed | 0.14 | 0.0057 | 561 | 0 |
| random 0.2 %, 4096 rows | MKL | 0.00647 | 0.00776 |  | 1.99e-15 |
| random 5 %, 300 rows | SciPy | 0 | 0.00209 |  | 0 |
| random 5 %, 300 rows | Sansqrit | 0.00816 | 0.00326 |  | 3.55e-15 |
| random 5 %, 300 rows | Sansqrit, left fixed | 0.0204 | 0.000486 | 13 | 0 |
| random 5 %, 300 rows | MKL | 0.000847 | 0.00115 | 1 | 1.99e-15 |

MKL was measured in the same run.

## Rows of large expressions

| Qubits | Gates | Nodes | First time, s | Again, s | Additions first | Additions again |
|---|---|---|---|---|---|---|
| 10 | 60 | 23 | 0.0167 | 2.24e-05 | 2520 | 0 |
| 100 | 800 | 117 | 0.804 | 1.88e-05 | 102000 | 0 |
| 500 | 4000 | 517 | 4.82 | 1.49e-05 | 510000 | 0 |

## One state in several forms

| Family | Qubits | Form | Bytes | Seconds | Error | Why not |
|---|---|---|---|---|---|---|
| GHZ | 8 | dense | 20280 | 0.00145 | 0 |  |
| GHZ | 8 | diagram | 72784 | 0.00307 | 0 |  |
| GHZ | 8 | train | 18156 | 0.0547 | 1.55e-15 |  |
| GHZ | 8 | stabilizer | 6184 | 0.0321 | 2.22e-16 |  |
| GHZ | 12 | dense | 200300 | 0.00679 | 0 |  |
| GHZ | 12 | diagram | 216600 | 0.0221 | 0 |  |
| GHZ | 12 | train | 19251 | 0.0204 | 2.44e-15 |  |
| GHZ | 12 | stabilizer | 5808 | 0.000261 | 2.22e-16 |  |
| cluster chain | 8 | dense | 21692 | 0.00805 | 0 |  |
| cluster chain | 8 | diagram | 151240 | 0.00493 | 0 |  |
| cluster chain | 8 | train | 17489 | 0.0451 | 1.8e-16 |  |
| cluster chain | 8 | stabilizer | 5832 | 0.000278 | 1.39e-17 |  |
| cluster chain | 12 | dense | 265628 | 0.00115 | 0 |  |
| cluster chain | 12 | diagram | 331024 | 0.0317 | 0 |  |
| cluster chain | 12 | train | 20006 | 0.00986 | 7.46e-17 |  |
| cluster chain | 12 | stabilizer | 7176 | 0.000414 | 4.34e-19 |  |
| random Clifford | 8 | dense | 21628 | 0.000775 | 0 |  |
| random Clifford | 8 | diagram | 322256 | 0.0424 | 0 |  |
| random Clifford | 8 | train | 61963 | 0.0665 | 5.31e-16 |  |
| random Clifford | 8 | stabilizer | 8832 | 0.00118 | 7.77e-16 |  |
| random Clifford | 12 | dense | 265692 | 0.00394 | 0 |  |
| random Clifford | 12 | diagram | 723912 | 0.0821 | 0 |  |
| random Clifford | 12 | train | 83227 | 0.0673 | 7.36e-18 |  |
| random Clifford | 12 | stabilizer | 12232 | 0.000932 | 0 |  |
| shallow chain | 8 | dense | 21876 | 0.00121 | 1.11e-16 |  |
| shallow chain | 8 | diagram | 2234744 | 0.567 | 2.78e-16 |  |
| shallow chain | 8 | train | 20811 | 0.051 | 4.23e-16 |  |
| shallow chain | 8 | stabilizer |  |  |  | instruction 0 (U3) is not a Clifford gate; use Emulator for this circuit |
| shallow chain | 12 | dense | 265816 | 0.0157 | 1.14e-17 |  |
| shallow chain | 12 | diagram |  |  |  | DD operation work budget |
| shallow chain | 12 | train | 23327 | 0.0607 | 4.45e-16 |  |
| shallow chain | 12 | stabilizer |  |  |  | instruction 0 (U3) is not a Clifford gate; use Emulator for this circuit |
| separate blocks | 8 | dense | 21784 | 0.0147 | 8.99e-17 |  |
| separate blocks | 8 | diagram | 3327728 | 0.561 | 1.42e-16 |  |
| separate blocks | 8 | train | 16988 | 0.0627 | 8.37e-16 |  |
| separate blocks | 8 | stabilizer |  |  |  | instruction 0 (U3) is not a Clifford gate; use Emulator for this circuit |
| separate blocks | 12 | dense | 265852 | 0.0168 | 3.91e-17 |  |
| separate blocks | 12 | diagram |  |  |  | DD operation work budget |
| separate blocks | 12 | train | 18627 | 0.045 | 2.42e-16 |  |
| separate blocks | 12 | stabilizer |  |  |  | instruction 0 (U3) is not a Clifford gate; use Emulator for this circuit |
| arithmetic | 8 | dense | 21692 | 0.00118 | 0 |  |
| arithmetic | 8 | diagram | 128072 | 0.0124 | 5.55e-17 |  |
| arithmetic | 8 | train | 21238 | 0.0185 | 7.77e-16 |  |
| arithmetic | 8 | stabilizer |  |  |  | instruction 2 (Toffoli) is not a Clifford gate; use Emulator for this circuit |
| arithmetic | 12 | dense | 265628 | 0.00453 | 0 |  |
| arithmetic | 12 | diagram | 617840 | 0.0213 | 5.55e-17 |  |
| arithmetic | 12 | train | 24544 | 0.015 | 1.22e-15 |  |
| arithmetic | 12 | stabilizer |  |  |  | instruction 2 (Toffoli) is not a Clifford gate; use Emulator for this circuit |
| Fourier transform of a number | 8 | dense | 21684 | 0.00161 | 5.05e-17 |  |
| Fourier transform of a number | 8 | diagram | 385440 | 0.0149 | 2.94e-17 |  |
| Fourier transform of a number | 8 | train | 21369 | 0.0688 | 1.08e-15 |  |
| Fourier transform of a number | 8 | stabilizer |  |  |  | instruction 4 (CP) is not a Clifford gate; use Emulator for this circuit |
| Fourier transform of a number | 12 | dense | 265716 | 0.0186 | 1.01e-17 |  |
| Fourier transform of a number | 12 | diagram | 970928 | 0.073 | 6.99e-18 |  |
| Fourier transform of a number | 12 | train | 18523 | 0.151 | 6.18e-16 |  |
| Fourier transform of a number | 12 | stabilizer |  |  |  | instruction 7 (CP) is not a Clifford gate; use Emulator for this circuit |
| deep and connected | 8 | dense | 21884 | 0.0182 | 2.12e-16 |  |
| deep and connected | 8 | diagram | 15974407 | 3.12 | 4.52e-16 |  |
| deep and connected | 8 | train | 90731 | 0.397 | 3.32e-15 |  |
| deep and connected | 8 | stabilizer |  |  |  | instruction 0 (U3) is not a Clifford gate; use Emulator for this circuit |
| deep and connected | 12 | dense | 265788 | 0.27 | 6.06e-17 |  |
| deep and connected | 12 | diagram |  |  |  | DD operation work budget |
| deep and connected | 12 | train | 1120676 | 1.45 | 1.43e-15 |  |
| deep and connected | 12 | stabilizer |  |  |  | instruction 0 (U3) is not a Clifford gate; use Emulator for this circuit |

## Largest differences

| Part | Largest difference | Limit |
|---|---|---|
| kernels | 2.3e-16 | 1e-12 |
| products | 7.11e-15 | 1e-12 |
| expressions | 0 | 1e-12 |
| partition | 8.33e-16 | 1e-12 |
| forms | 3.32e-15 | 1e-06 |

`python tools/core_report.py --check` measures again and fails if one of these limits is passed. Times are not checked; they belong to one computer.
