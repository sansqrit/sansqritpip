# Which compilers keep the meaning of a circuit

Measured with Sansqrit 2.0.0a30, Python 3.14.3 on Windows, one thread. Written by `python tools/compiler_board.py`.

Each compiler gets each circuit of a fixed set. Its output is compared with the input by an exact calculation for every input state and every
measurement result; global phase does not count. "Correct" means that no matrix entry differs by more than 1e-7, "approximate" that the largest
difference is below 1e-4. Nothing is left out, and there is no total: the circuits are few, and which of them matter depends on your work.

The compilers do not all aim at the same thing. Those of this package keep the gate names they are given. Qiskit is asked for RZ, SX, X and CNOT, so
its gate counts are higher where the input has larger gates. Times are the middle of 5 runs on one computer and include the conversion to and
from the SDK. Where Qiskit drops final swaps and reports a new qubit order, the swaps are put back and counted.

| Circuit | Compiler | Result | Two-qubit gates | Gates | Depth | Time |
|---|---|---|---|---|---|---|
| GHZ, 6 qubits | Sansqrit rewrite | correct | 5 → 5 | 6 → 6 | 6 → 6 | 11.9 ms |
| GHZ, 6 qubits | Sansqrit stack | correct | 5 → 5 | 6 → 6 | 6 → 6 | 0.419 ms |
| GHZ, 6 qubits | Sansqrit compile_circuit | correct | 5 → 5 | 6 → 6 | 6 → 6 | 0.193 ms |
| GHZ, 6 qubits | Qiskit 2.6.3, level 0 | correct | 5 → 5 | 6 → 8 | 6 → 8 | 3.61 ms |
| GHZ, 6 qubits | Qiskit 2.6.3, level 1 | correct | 5 → 5 | 6 → 8 | 6 → 8 | 5.29 ms |
| GHZ, 6 qubits | Qiskit 2.6.3, level 2 | correct | 5 → 5 | 6 → 8 | 6 → 8 | 8.54 ms |
| GHZ, 6 qubits | Qiskit 2.6.3, level 3 | correct | 5 → 5 | 6 → 8 | 6 → 8 | 8.37 ms |
| GHZ, 6 qubits | pytket 2.18.6, FullPeepholeOptimise | correct | 5 → 5 | 6 → 6 | 6 → 6 | 168 ms |
| GHZ, 6 qubits | PyZX 0.10.9, full reduction | correct | 5 → 5 | 6 → 6 | 6 → 6 | 3.67 ms |
| Fourier transform, 5 qubits | Sansqrit rewrite | correct | 12 → 12 | 17 → 17 | 10 → 10 | 24.3 ms |
| Fourier transform, 5 qubits | Sansqrit stack | correct | 12 → 12 | 17 → 17 | 10 → 10 | 0.846 ms |
| Fourier transform, 5 qubits | Sansqrit compile_circuit | correct | 12 → 12 | 17 → 17 | 10 → 10 | 0.438 ms |
| Fourier transform, 5 qubits | Qiskit 2.6.3, level 0 | correct | 12 → 26 | 17 → 71 | 10 → 36 | 4.6 ms |
| Fourier transform, 5 qubits | Qiskit 2.6.3, level 1 | correct | 12 → 26 | 17 → 71 | 10 → 36 | 6.05 ms |
| Fourier transform, 5 qubits | Qiskit 2.6.3, level 2 | correct | 12 → 22 | 17 → 57 | 10 → 30 | 9.57 ms |
| Fourier transform, 5 qubits | Qiskit 2.6.3, level 3 | correct | 12 → 22 | 17 → 57 | 10 → 30 | 9.42 ms |
| Fourier transform, 5 qubits | pytket 2.18.6, FullPeepholeOptimise | correct | 12 → 26 | 17 → 55 | 10 → 29 | 327 ms |
| Fourier transform, 5 qubits | PyZX 0.10.9, full reduction | correct | 12 → 44 | 17 → 69 | 10 → 49 | 177 ms |
| carry chain, 6 qubits | Sansqrit rewrite | correct | 5 → 5 | 5 → 5 | 4 → 4 | 17.3 ms |
| carry chain, 6 qubits | Sansqrit stack | correct | 5 → 16 | 5 → 40 | 4 → 26 | 2.19 ms |
| carry chain, 6 qubits | Sansqrit compile_circuit | correct | 5 → 5 | 5 → 5 | 4 → 4 | 0.182 ms |
| carry chain, 6 qubits | Qiskit 2.6.3, level 0 | correct | 5 → 20 | 5 → 59 | 4 → 34 | 3.97 ms |
| carry chain, 6 qubits | Qiskit 2.6.3, level 1 | correct | 5 → 16 | 5 → 52 | 4 → 30 | 6.1 ms |
| carry chain, 6 qubits | Qiskit 2.6.3, level 2 | correct | 5 → 16 | 5 → 49 | 4 → 29 | 8.9 ms |
| carry chain, 6 qubits | Qiskit 2.6.3, level 3 | correct | 5 → 16 | 5 → 49 | 4 → 29 | 10.7 ms |
| carry chain, 6 qubits | pytket 2.18.6, FullPeepholeOptimise | correct | 5 → 16 | 5 → 37 | 4 → 25 | 376 ms |
| carry chain, 6 qubits | PyZX 0.10.9, full reduction | correct | 5 → 38 | 5 → 64 | 4 → 46 | 112 ms |
| random Clifford and T, 5 qubits | Sansqrit rewrite | correct | 13 → 9 | 40 → 32 | 19 → 14 | 90.5 ms |
| random Clifford and T, 5 qubits | Sansqrit stack | correct | 13 → 11 | 40 → 26 | 19 → 12 | 2.55 ms |
| random Clifford and T, 5 qubits | Sansqrit compile_circuit | correct | 13 → 13 | 40 → 38 | 19 → 18 | 0.951 ms |
| random Clifford and T, 5 qubits | Qiskit 2.6.3, level 0 | correct | 13 → 13 | 40 → 110 | 19 → 48 | 5.15 ms |
| random Clifford and T, 5 qubits | Qiskit 2.6.3, level 1 | correct | 13 → 13 | 40 → 72 | 19 → 35 | 7.51 ms |
| random Clifford and T, 5 qubits | Qiskit 2.6.3, level 2 | correct | 13 → 11 | 40 → 57 | 19 → 27 | 10.1 ms |
| random Clifford and T, 5 qubits | Qiskit 2.6.3, level 3 | correct | 13 → 11 | 40 → 55 | 19 → 27 | 10.9 ms |
| random Clifford and T, 5 qubits | pytket 2.18.6, FullPeepholeOptimise | correct | 13 → 11 | 40 → 27 | 19 → 15 | 529 ms |
| random Clifford and T, 5 qubits | PyZX 0.10.9, full reduction | correct | 13 → 13 | 40 → 40 | 19 → 19 | 12.3 ms |
| random rotations, 5 qubits | Sansqrit rewrite | correct | 23 → 21 | 40 → 38 | 28 → 26 | 84 ms |
| random rotations, 5 qubits | Sansqrit stack | correct | 23 → 21 | 40 → 33 | 28 → 25 | 2.84 ms |
| random rotations, 5 qubits | Sansqrit compile_circuit | correct | 23 → 21 | 40 → 38 | 28 → 26 | 1.02 ms |
| random rotations, 5 qubits | Qiskit 2.6.3, level 0 | correct | 23 → 31 | 40 → 128 | 28 → 90 | 7.7 ms |
| random rotations, 5 qubits | Qiskit 2.6.3, level 1 | correct | 23 → 29 | 40 → 100 | 28 → 71 | 8.55 ms |
| random rotations, 5 qubits | Qiskit 2.6.3, level 2 | correct | 23 → 24 | 40 → 96 | 28 → 63 | 17.7 ms |
| random rotations, 5 qubits | Qiskit 2.6.3, level 3 | correct | 23 → 24 | 40 → 96 | 28 → 63 | 12.4 ms |
| random rotations, 5 qubits | pytket 2.18.6, FullPeepholeOptimise | correct | 23 → 24 | 40 → 52 | 28 → 38 | 857 ms |
| random rotations, 5 qubits | PyZX 0.10.9, full reduction | correct | 23 → 41 | 40 → 86 | 28 → 59 | 227 ms |
| random gates of many kinds, 5 qubits | Sansqrit rewrite | correct | 35 → 35 | 40 → 40 | 28 → 28 | 96.4 ms |
| random gates of many kinds, 5 qubits | Sansqrit stack | correct | 35 → 81 | 40 → 149 | 28 → 110 | 7.19 ms |
| random gates of many kinds, 5 qubits | Sansqrit compile_circuit | correct | 35 → 35 | 40 → 40 | 28 → 28 | 0.965 ms |
| random gates of many kinds, 5 qubits | Qiskit 2.6.3, level 0 | correct | 35 → 101 | 40 → 424 | 28 → 230 | 8.6 ms |
| random gates of many kinds, 5 qubits | Qiskit 2.6.3, level 1 | correct | 35 → 101 | 40 → 310 | 28 → 176 | 10.5 ms |
| random gates of many kinds, 5 qubits | Qiskit 2.6.3, level 2 | correct | 35 → 86 | 40 → 290 | 28 → 176 | 14.5 ms |
| random gates of many kinds, 5 qubits | Qiskit 2.6.3, level 3 | correct | 35 → 86 | 40 → 289 | 28 → 176 | 15.5 ms |
| random gates of many kinds, 5 qubits | pytket 2.18.6, FullPeepholeOptimise | correct | 35 → 98 | 40 → 189 | 28 → 137 | 2.42e+03 ms |
| random gates of many kinds, 5 qubits | PyZX 0.10.9, full reduction | correct | 35 → 130 | 40 → 377 | 28 → 213 | 742 ms |
| very small angles | Sansqrit rewrite | correct | 3 → 3 | 9 → 9 | 7 → 7 | 5.38 ms |
| very small angles | Sansqrit stack | correct | 3 → 3 | 9 → 9 | 7 → 7 | 0.568 ms |
| very small angles | Sansqrit compile_circuit | correct | 3 → 3 | 9 → 9 | 7 → 7 | 0.264 ms |
| very small angles | Qiskit 2.6.3, level 0 | correct | 3 → 3 | 9 → 21 | 7 → 19 | 3.85 ms |
| very small angles | Qiskit 2.6.3, level 1 | correct | 3 → 3 | 9 → 21 | 7 → 19 | 6.53 ms |
| very small angles | Qiskit 2.6.3, level 2 | approximate, difference 5e-07 | 3 → 3 | 9 → 10 | 7 → 9 | 9.33 ms |
| very small angles | Qiskit 2.6.3, level 3 | approximate, difference 5e-07 | 3 → 3 | 9 → 10 | 7 → 9 | 9.33 ms |
| very small angles | pytket 2.18.6, FullPeepholeOptimise | correct | 3 → 3 | 9 → 8 | 7 → 6 | 110 ms |
| very small angles | PyZX 0.10.9, full reduction | correct | 3 → 3 | 9 → 9 | 7 → 7 | 2.76 ms |
| angles beyond a full turn | Sansqrit rewrite | correct | 2 → 2 | 5 → 5 | 5 → 5 | 2.39 ms |
| angles beyond a full turn | Sansqrit stack | correct | 2 → 2 | 5 → 4 | 5 → 4 | 0.595 ms |
| angles beyond a full turn | Sansqrit compile_circuit | correct | 2 → 2 | 5 → 5 | 5 → 5 | 0.196 ms |
| angles beyond a full turn | Qiskit 2.6.3, level 0 | correct | 2 → 4 | 5 → 21 | 5 → 17 | 3.68 ms |
| angles beyond a full turn | Qiskit 2.6.3, level 1 | correct | 2 → 4 | 5 → 17 | 5 → 14 | 5.62 ms |
| angles beyond a full turn | Qiskit 2.6.3, level 2 | correct | 2 → 1 | 5 → 13 | 5 → 11 | 8.5 ms |
| angles beyond a full turn | Qiskit 2.6.3, level 3 | correct | 2 → 1 | 5 → 13 | 5 → 11 | 8.98 ms |
| angles beyond a full turn | pytket 2.18.6, FullPeepholeOptimise | correct | 2 → 1 | 5 → 2 | 5 → 2 | 24.3 ms |
| angles beyond a full turn | PyZX 0.10.9, full reduction | correct | 2 → 1 | 5 → 6 | 5 → 5 | 13.7 ms |
| does nothing | Sansqrit rewrite | correct | 2 → 0 | 6 → 0 | 6 → 0 | 2.79 ms |
| does nothing | Sansqrit stack | correct | 2 → 0 | 6 → 0 | 6 → 0 | 0.265 ms |
| does nothing | Sansqrit compile_circuit | correct | 2 → 0 | 6 → 0 | 6 → 0 | 0.2 ms |
| does nothing | Qiskit 2.6.3, level 0 | correct | 2 → 2 | 6 → 10 | 6 → 10 | 4.3 ms |
| does nothing | Qiskit 2.6.3, level 1 | correct | 2 → 0 | 6 → 0 | 6 → 0 | 5.94 ms |
| does nothing | Qiskit 2.6.3, level 2 | correct | 2 → 0 | 6 → 0 | 6 → 0 | 9.11 ms |
| does nothing | Qiskit 2.6.3, level 3 | correct | 2 → 0 | 6 → 0 | 6 → 0 | 8.59 ms |
| does nothing | pytket 2.18.6, FullPeepholeOptimise | correct | 2 → 0 | 6 → 0 | 6 → 0 | 1.68 ms |
| does nothing | PyZX 0.10.9, full reduction | correct | 2 → 0 | 6 → 0 | 6 → 0 | 2.23 ms |
| leaves a swap | Sansqrit rewrite | correct | 4 → 4 | 5 → 5 | 4 → 4 | 3.52 ms |
| leaves a swap | Sansqrit stack | correct | 4 → 4 | 5 → 5 | 4 → 4 | 0.426 ms |
| leaves a swap | Sansqrit compile_circuit | correct | 4 → 4 | 5 → 5 | 4 → 4 | 0.22 ms |
| leaves a swap | Qiskit 2.6.3, level 0 | correct | 4 → 4 | 5 → 7 | 4 → 4 | 3.87 ms |
| leaves a swap | Qiskit 2.6.3, level 1 | correct | 4 → 4 | 5 → 7 | 4 → 4 | 7.06 ms |
| leaves a swap | Qiskit 2.6.3, level 2 | correct | 4 → 4 | 5 → 7 | 4 → 4 | 9.27 ms |
| leaves a swap | Qiskit 2.6.3, level 3 | correct | 4 → 4 | 5 → 7 | 4 → 4 | 9 ms |
| leaves a swap | pytket 2.18.6, FullPeepholeOptimise | correct | 4 → 4 | 5 → 5 | 4 → 4 | 78.3 ms |
| leaves a swap | PyZX 0.10.9, full reduction | correct | 4 → 4 | 5 → 5 | 4 → 4 | 3.38 ms |
| teleportation with corrections | Sansqrit rewrite | correct | 2 → 2 | 7 → 7 | 6 → 6 | 1.54 ms |
| teleportation with corrections | Sansqrit stack | correct | 2 → 2 | 7 → 7 | 6 → 6 | 0.678 ms |
| teleportation with corrections | Sansqrit compile_circuit | correct | 2 → 2 | 7 → 7 | 6 → 6 | 0.326 ms |
| teleportation with corrections | Qiskit 2.6.3, level 0 | correct | 2 → 2 | 7 → 15 | 6 → 11 | 5.42 ms |
| teleportation with corrections | Qiskit 2.6.3, level 1 | correct | 2 → 2 | 7 → 14 | 6 → 10 | 8.66 ms |
| teleportation with corrections | Qiskit 2.6.3, level 2 | correct | 2 → 2 | 7 → 13 | 6 → 9 | 14.5 ms |
| teleportation with corrections | Qiskit 2.6.3, level 3 | correct | 2 → 2 | 7 → 13 | 6 → 9 | 14.5 ms |
| teleportation with corrections | pytket 2.18.6, FullPeepholeOptimise | correct | 2 → 2 | 7 → 7 | 6 → 6 | 121 ms |
| teleportation with corrections | PyZX 0.10.9, full reduction | correct | 2 → 2 | 7 → 7 | 6 → 6 | 2.91 ms |
| measure, reset and use again | Sansqrit rewrite | correct | 1 → 1 | 3 → 3 | 6 → 6 | 0.934 ms |
| measure, reset and use again | Sansqrit stack | correct | 1 → 1 | 3 → 3 | 6 → 6 | 0.408 ms |
| measure, reset and use again | Sansqrit compile_circuit | correct | 1 → 1 | 3 → 3 | 6 → 6 | 0.2 ms |
| measure, reset and use again | Qiskit 2.6.3, level 0 | correct | 1 → 1 | 3 → 7 | 6 → 10 | 3.5 ms |
| measure, reset and use again | Qiskit 2.6.3, level 1 | correct | 1 → 1 | 3 → 7 | 6 → 10 | 5.53 ms |
| measure, reset and use again | Qiskit 2.6.3, level 2 | correct | 1 → 1 | 3 → 7 | 6 → 10 | 8.78 ms |
| measure, reset and use again | Qiskit 2.6.3, level 3 | correct | 1 → 1 | 3 → 7 | 6 → 10 | 9.01 ms |
| measure, reset and use again | pytket 2.18.6, FullPeepholeOptimise | correct | 1 → 1 | 3 → 3 | 6 → 6 | 23.8 ms |
| measure, reset and use again | PyZX 0.10.9, full reduction | correct | 1 → 1 | 3 → 3 | 6 → 6 | 1.75 ms |
