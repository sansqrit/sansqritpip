# Compressed states and matrices: measured results

Written by `tools/structure_report.py` with Sansqrit 2.0.0a29, NumPy 2.5.5, SciPy 1.18.1, Python 3.14.3 on Windows, one thread. MQT DDSIM is included, Stim is included.

Times are medians on one computer and only comparable within a table. "Peak" is what Python and NumPy allocate; the memory of MQT DDSIM and Stim, which are written in C++, is not visible to it. "Limit" means that a set limit stopped the calculation. Nothing here is a claim about other computers or other problems.

## Products of matrices on 6 qubits

A matrix times its conjugate transpose. A decision diagram is small when the matrix repeats itself. For random entries it takes more memory than the plain matrix. The diagrams of MQT DDSIM, written in C++, are much faster than ours, written in Python.

| matrix | entries | nodes | nodes, MQT | dense, ms | CSR, ms | diagram, ms | MQT, ms | dense, peak kB | CSR, peak kB | diagram, peak kB | largest error | largest error, MQT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hadamard on every qubit | 4,096 | 6 | 6 | 0.063 | 1.2 | 0.12 | 0.014 | 65 | 86 | 1 | 7.8e-16 | 1.1e-16 |
| Fourier transform | 4,096 | 1,365 | 1,365 | 0.065 | 1.2 | 2,619 | 78 | 65 | 81 | 13,093 | 3.2e-13 | 4.9e-15 |
| 5x + 3 modulo the size | 64 | 18 | 18 | 0.064 | 0.069 | 1.3 | 0.062 | 65 | 2.6 | 8.9 | 0 | 0 |
| random phases on the diagonal | 64 | 63 | 63 | 0.067 | 0.064 | 0.74 | 0.031 | 65 | 2.6 | 5.1 | 6.8e-13 | 2.2e-16 |
| random, 4 entries per row | 250 | 194 | 194 | 0.064 | 0.079 | 82 | 2.2 | 65 | 20 | 278 | 4.1e-12 | 3.6e-15 |
| random, all entries | 4,096 | 1,365 | 1,365 | 0.067 | 1.1 | 2,503 | 380 | 65 | 81 | 15,619 | 8.8e-11 | 1.1e-13 |

## The order of the qubits in a diagram

"Fixed" keeps the order of the circuit. "Live" reorders the levels while the circuit runs (`circuit_diagram`). The nodes are those of the final state. Reordering pays only when the order matters; otherwise it costs time.

| circuit, qubits | fixed, nodes | live, nodes | DDSIM, nodes | fixed, most nodes | live, most nodes | fixed, ms | live, ms | of which reordering, ms | DDSIM, ms | fixed, peak kB | live, peak kB | largest error, live |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GHZ, 20 | 39 | 39 | 39 | 39 | 39 | 47 | 34 | 0 | 0.12 | 527 | 534 | 0 |
| Fourier transform of one basis state, 20 | 20 | 20 | 20 | 20 | 20 | 408 | 326 | 0 | 1,357 | 5,386 | 3,526 | 1.4e-15 |
| entangled pairs across the middle, 14 | 381 | 21 | 381 | 381 | 117 | 214 | 742 | 663 | 29 | 651 | 7,294 | 1.6e-14 |
| entangled pairs across the middle, 20 | 3,069 | 57 | 3,069 | 3,069 | 98 | 991 | 2,035 | 1,954 | 36 | 5,990 | 25,415 | 4.4e-15 |
| random layers, 8 | 255 | 255 | 255 | 255 | 255 | 316 | 802 | 423 | 3.6 | 877 | 6,228 | 1.4e-13 |

## Tensor trains

"Bound" is what the train itself reports as the largest possible distance to the exact object; "distance" is the measured one. The bound does not count rounding errors, so a distance of about 1e-13 can stand next to a bound of 0.

| object | largest bond allowed | tensors | bond | bytes | bytes, dense | ms | fidelity | distance | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| state: GHZ | 1,024 | 12 | 2 | 1,408 | 65,536 | 8.9 | 1 | 2.7e-15 | 0 |
| state: GHZ | 8 | 12 | 2 | 1,408 | 65,536 | 12 | 1 | 2.7e-15 | 0 |
| state: Fourier transform of one basis state | 1,024 | 12 | 1 | 384 | 65,536 | 161 | 1 | 1.4e-14 | 3.4e-15 |
| state: Fourier transform of one basis state | 8 | 12 | 1 | 384 | 65,536 | 187 | 1 | 1.4e-14 | 3.4e-15 |
| state: local layers, depth 4 | 1,024 | 12 | 4 | 4,736 | 65,536 | 65 | 1 | 3.9e-15 | 0 |
| state: local layers, depth 4 | 8 | 12 | 4 | 4,736 | 65,536 | 76 | 1 | 3.9e-15 | 0 |
| state: local layers, depth 16 | 1,024 | 12 | 64 | 174,720 | 65,536 | 349 | 1 | 2.6e-14 | 0 |
| state: local layers, depth 16 | 8 | 12 | 8 | 14,976 | 65,536 | 217 | 0.89 | 0.33 | 1.4 |
| matrix: Hadamard on every qubit | 1,024 | 7 | 1 | 448 | 262,144 | 4.1 | 1 | 6.7e-13 | 5.6e-13 |
| matrix: Hadamard on every qubit | 8 | 7 | 1 | 448 | 262,144 | 5.6 | 1 | 6.7e-13 | 5.6e-13 |
| matrix: Fourier transform | 1,024 | 7 | 64 | 401,920 | 262,144 | 22 | 1 | 8.6e-14 | 0 |
| matrix: Fourier transform | 8 | 7 | 8 | 16,896 | 262,144 | 12 | 0.082 | 11 | 11 |
| matrix: 5x + 3 modulo the size | 1,024 | 7 | 5 | 5,440 | 262,144 | 9.5 | 1 | 2.3e-14 | 6.2e-14 |
| matrix: 5x + 3 modulo the size | 8 | 7 | 5 | 5,440 | 262,144 | 7.5 | 1 | 2.3e-14 | 6.2e-14 |
| matrix: random phases on the diagonal | 1,024 | 7 | 8 | 9,472 | 262,144 | 6.9 | 1 | 2e-14 | 9.7e-15 |
| matrix: random phases on the diagonal | 8 | 7 | 8 | 9,472 | 262,144 | 7 | 1 | 2e-14 | 9.7e-15 |
| matrix: random, 4 entries per row | 1,024 | 7 | 64 | 401,920 | 262,144 | 34 | 1 | 8.9e-14 | 0 |
| matrix: random, 4 entries per row | 8 | 7 | 8 | 16,896 | 262,144 | 13 | 0.15 | 20 | 20 |
| matrix: random, all entries | 1,024 | 7 | 64 | 401,920 | 262,144 | 28 | 1 | 9.2e-13 | 0 |
| matrix: random, all entries | 8 | 7 | 8 | 16,896 | 262,144 | 13 | 0.08 | 173 | 173 |

## Which way of multiplying?

Every way that can multiply the matrix with itself, and what `multiply_adaptive` chooses among the first three without measuring. "Loss" is the time of its choice divided by that of the fastest of the three.

| matrix | formula, ms | CSR, ms | dense, ms | diagram, ms | train, ms | formula, peak kB | CSR, peak kB | dense, peak kB | diagram, peak kB | train, peak kB | chosen | fastest | loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hadamard on every qubit | limit | 16 | 39 | 0.12 | 3.5 | - | 360 | 1,484 | 1 | 7.5 | dense | csr | 2.4 |
| Fourier transform | limit | 40 | 24 | 3,028 | 1,361 | - | 1,597 | 1,484 | 13,138 | 145,995 | dense | dense | 1 |
| 5x + 3 modulo the size | 0.53 | 0.81 | 0.41 | 7.9 | 9.5 | 16 | 19 | 197 | 7.5 | 235 | csr | dense | 2 |
| random phases on the diagonal | 0.45 | 1.2 | 0.45 | 1.1 | 7.3 | 16 | 19 | 197 | 5.1 | 601 | csr | formula | 2.8 |
| random, 4 entries per row | 6.1 | 7.4 | 6.5 | 106 | 1,129 | 160 | 221 | 247 | 232 | 141,487 | csr | formula | 1.2 |
| random, all entries | limit | 54 | 35 | 5,237 | 1,253 | - | 1,597 | 1,484 | 15,619 | 145,995 | dense | dense | 1 |

## When does a compressed form pay?

A use is one product with a full vector. "Pays" says for how many uses the form takes less time in total than the dense matrix: first when both must be built (cold), then when both are read from storage (warm). A form that is quick to read but slow to use pays for a few uses only. In this run 1 of 14 diagrams and trains pay for any large number of uses when built anew, and 1 when read from storage. `compare_forms` measures the same for your matrix.

| matrix, qubits | form | build, ms | read, ms | use, ms | bytes | peak while building, kB | pays, cold | pays, warm | best for |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hadamard on every qubit, 8 | csr | 61 | 1.7 | 0.13 | 1,311,748 | 4,466 | never | never |  |
| Hadamard on every qubit, 8 | dense | 26 | 0.65 | 0.025 | 1,048,576 | 1,024 | - | - | 1 use, 10,000 uses, 10,000 uses, stored |
| Hadamard on every qubit, 8 | diagram | 793 | 0.07 | 0.26 | 784 | 6,714 | never | 0 to 2 |  |
| Hadamard on every qubit, 8 | train | 60 | 0.08 | 0.13 | 512 | 5,129 | never | 0 to 5 |  |
| Fourier transform, 8 | csr | 76 | 2 | 0.13 | 1,311,748 | 4,466 | never | never |  |
| Fourier transform, 8 | dense | 33 | 0.61 | 0.028 | 1,048,576 | 1,024 | - | - | 1 use, 10,000 uses, 10,000 uses, stored |
| Fourier transform, 8 | diagram | 1,598 | 473 | 2,822 | 2,140,810 | 30,423 | never | never |  |
| Fourier transform, 8 | train | 205 | 13 | 13 | 2,236,928 | 13,688 | never | never |  |
| 5x + 3 modulo the size, 8 | csr | 0.22 | 0.68 | 0.007 | 6,148 | 20 | always | from 2 on | 1 use, 10,000 uses, 10,000 uses, stored |
| 5x + 3 modulo the size, 8 | dense | 0.3 | 0.65 | 0.027 | 1,048,576 | 1,024 | - | - |  |
| 5x + 3 modulo the size, 8 | diagram | 18 | 0.22 | 0.54 | 2,744 | 11 | never | 0 to 0 |  |
| 5x + 3 modulo the size, 8 | train | 35 | 0.094 | 0.21 | 7,040 | 5,129 | never | 0 to 3 |  |
| random phases on the diagonal, 8 | csr | 0.22 | 0.65 | 0.0071 | 6,148 | 20 | always | always | 1 use, 10,000 uses, 10,000 uses, stored |
| random phases on the diagonal, 8 | dense | 0.32 | 0.69 | 0.027 | 1,048,576 | 1,024 | - | - |  |
| random phases on the diagonal, 8 | diagram | 15 | 5.9 | 16 | 24,990 | 126 | never | never |  |
| random phases on the diagonal, 8 | train | 39 | 0.14 | 0.28 | 21,760 | 5,129 | never | 0 to 2 |  |
| random, 4 entries per row, 8 | csr | 0.57 | 0.72 | 0.0081 | 21,348 | 72 | from 4 on | from 5 on | 10,000 uses, 10,000 uses, stored |
| random, 4 entries per row, 8 | dense | 0.51 | 0.64 | 0.025 | 1,048,576 | 1,024 | - | - | 1 use |
| random, 4 entries per row, 8 | diagram | 77 | 14 | 45 | 80,262 | 630 | never | never |  |
| random, 4 entries per row, 8 | train | 182 | 8.8 | 8.2 | 2,163,200 | 13,688 | never | never |  |
| random, all entries, 8 | csr | 59 | 4.1 | 0.13 | 1,311,748 | 4,466 | never | never |  |
| random, all entries, 8 | dense | 20 | 0.67 | 0.026 | 1,048,576 | 1,024 | - | - | 1 use, 10,000 uses, 10,000 uses, stored |
| random, all entries, 8 | diagram | 1,492 | 413 | 2,167 | 2,140,810 | 30,707 | never | never |  |
| random, all entries, 8 | train | 127 | 10 | 13 | 2,236,928 | 13,688 | never | never |  |
| Hadamard on every qubit, 10 | csr | 819 | 19 | 2.4 | 20,975,620 | 69,813 | never | never |  |
| Hadamard on every qubit, 10 | dense | 214 | 9.8 | 1.1 | 16,777,216 | 16,384 | - | - | 1 use |
| Hadamard on every qubit, 10 | diagram | limit | - | - | - | - | - | - | - |
| Hadamard on every qubit, 10 | train | 600 | 0.11 | 0.38 | 2,304 | 81,929 | from 563 on | always | 10,000 uses, 10,000 uses, stored |

## How far does each representation reach?

Limits: 2^16 amplitudes for the full vector; 2,000 nodes and 50,000 steps per product for a diagram in the order of the circuit; bond 64 for a train, without cutting; any width for a tableau, but Clifford gates only. A large width is possible only for circuits with structure.

| workload | qubits | gates | full vector | decision diagram | tensor train | tableau |
|---|---:|---:|---:|---:|---:|---:|
| GHZ | 12 | 12 | exact, 2 amplitudes, 0.79 ms | exact, 23 nodes, 17 ms | exact, bond 2, 11 ms | exact, 103 bytes, 0.38 ms |
| GHZ | 16 | 16 | exact, 2 amplitudes, 59 ms | exact, 31 nodes, 17 ms | exact, bond 2, 17 ms | exact, 108 bytes, 0.45 ms |
| GHZ | 60 | 60 | beyond the limit | exact, 119 nodes, 335 ms | exact, bond 2, 45 ms | exact, 206 bytes, 7.3 ms |
| GHZ | 500 | 500 | beyond the limit | exact, 999 nodes, 22,380 ms | exact, bond 2, 399 ms | exact, 1,426 bytes, 340 ms |
| Fourier transform of one basis state | 12 | 86 | exact, 4,096 amplitudes, 8.3 ms | exact, 12 nodes, 63 ms | exact, bond 1, 108 ms | not a Clifford circuit |
| Fourier transform of one basis state | 16 | 146 | exact, 65,536 amplitudes, 446 ms | exact, 16 nodes, 181 ms | exact, bond 1, 248 ms | not a Clifford circuit |
| Fourier transform of one basis state | 60 | 1,862 | beyond the limit | exact, 60 nodes, 8,769 ms | exact, bond 1, 11,502 ms | not a Clifford circuit |
| entangled pairs across the middle | 12 | 24 | exact, 4,096 amplitudes, 3 ms | exact, 189 nodes, 36 ms | exact, bond 64, 26 ms | not a Clifford circuit |
| entangled pairs across the middle | 16 | 32 | exact, 65,536 amplitudes, 75 ms | exact, 765 nodes, 221 ms | beyond the limit | not a Clifford circuit |
| entangled pairs across the middle | 60 | 120 | beyond the limit | beyond the limit | beyond the limit | not a Clifford circuit |
| entangled pairs across the middle | 500 | 1,000 | beyond the limit | beyond the limit | beyond the limit | not a Clifford circuit |
| local layers, depth 6 | 12 | 105 | exact, 4,096 amplitudes, 9.5 ms | beyond the limit | exact, bond 8, 37 ms | not a Clifford circuit |
| local layers, depth 6 | 16 | 141 | exact, 65,536 amplitudes, 267 ms | beyond the limit | exact, bond 8, 52 ms | not a Clifford circuit |
| local layers, depth 6 | 60 | 537 | beyond the limit | beyond the limit | exact, bond 8, 202 ms | not a Clifford circuit |
| local layers, depth 6 | 500 | 4,497 | beyond the limit | beyond the limit | exact, bond 8, 1,787 ms | not a Clifford circuit |
| random Clifford gates | 12 | 108 | exact, 512 amplitudes, 5.4 ms | exact, 125 nodes, 107 ms | exact, bond 32, 78 ms | exact, 151 bytes, 3.5 ms |
| random Clifford gates | 16 | 144 | exact, 16,384 amplitudes, 219 ms | exact, 325 nodes, 907 ms | beyond the limit | exact, 184 bytes, 2.3 ms |
| random Clifford gates | 60 | 540 | beyond the limit | beyond the limit | beyond the limit | exact, 1,139 bytes, 21 ms |
| random Clifford gates | 500 | 4,500 | beyond the limit | beyond the limit | beyond the limit | exact, 22,189 bytes, 3,697 ms |

## Clifford circuits

Stored tableaus, the expectation of a product of two Pauli operators, and 1000 samples of all qubits:

| qubits | gates | build, ms | stored bytes | bytes of the full vector | expectation, ms | 1000 samples, ms |
|---|---:|---:|---:|---:|---:|---:|
| 10 | 90 | 3.5 | 135 | 2^14 | 0.0041 | 0.39 |
| 100 | 900 | 75 | 2,473 | 2^104 | 0.0037 | 18 |
| 500 | 4,500 | 2,516 | 22,189 | 2^504 | 0.026 | 208 |
| 1,000 | 9,000 | 8,088 | 56,590 | 2^1004 | 0.0024 | 704 |

Repetition code with noise, 200,000 shots (`frame_sample`). For the smallest code (distance 3, one round) the distance to the exact distribution is 0.001; chance alone gives about 0.0011. "Largest difference" compares every measured bit with Stim in standard deviations. Chance alone gives about 3.3 for the largest of 625 bits.

| code | qubits | bits | ms | Stim, ms | peak kB | share of ones | share of ones, Stim | largest difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| distance 3, 3 rounds | 5 | 9 | 7 | 11 | 804 | 0.036 | 0.036 | 1.3 |
| distance 9, 9 rounds | 17 | 81 | 76 | 61 | 4,925 | 0.093 | 0.092 | 2 |
| distance 25, 25 rounds | 49 | 625 | 683 | 568 | 33,435 | 0.2 | 0.2 | 3.6 |
