# Matrix files, stores and products: measured results

Written by `tools/matrix_report.py` with Sansqrit 2.0.0a27, Python 3.14.3, NumPy 2.5.5 and SciPy 1.18.1; do not edit it by hand.

The independent baseline is SciPy. All timings are medians on one desktop computer with one thread, so expect other numbers elsewhere. Every result was compared with SciPy or an exact answer first.

## Files

`npz` is SciPy's compressed file. The time for a product includes opening the file and the check of every digest.

| Matrix | Entries | In memory, kB | npz, kB | SMX, kB | Chosen | Product, ms: npz / SMX | One entry, ms: npz / SMX | Peak, MB: npz / SMX |
|---|---|---|---|---|---|---|---|---|
| band of five, few different values | 19,994 | 255.9 | 18.9 | 2.7 | coo, bitshuffle+zlib | 2.3 / 10.9 | 2.0 / 2.4 | 0.7 / 0.7 |
| random positions, random real values | 39,944 | 495.3 | 395.2 | 354.2 | csr, bitshuffle+zlib | 7.1 / 41.1 | 5.8 / 4.5 | 1.3 / 0.9 |
| random positions, random complex values | 39,957 | 815.1 | 702.0 | 639.0 | csr, bitshuffle+zlib | 12.8 / 49.1 | 13.8 / 5.0 | 1.9 / 1.3 |
| small dense blocks | 32,000 | 400.0 | 264.6 | 231.9 | bsr, bitshuffle+zlib | 4.9 / 29.4 | 4.4 / 3.5 | 1.2 / 1.0 |
| permutation | 4,000 | 64.0 | 18.5 | 0.8 | csc, bitshuffle+zlib | 1.9 / 3.5 | 1.7 / 2.9 | 0.3 / 0.7 |
| Ising energy of 12 spins | 53,248 | 655.4 | 102.6 | 20.5 | coo, bitshuffle+zlib | 4.9 / 34.7 | 4.9 / 3.7 | 1.3 / 0.7 |
| full, random | 40,000 | 480.8 | 309.7 | 289.5 | dense, bitshuffle+zlib | 5.4 / 14.3 | 5.6 / 2.5 | 1.3 / 0.8 |

SMX was smaller than npz in 7 of 7 cases. A full product from the file was slower than with npz in 7 of 7 cases.
Writing is slower: with the layout already chosen SMX took 1.8 to 5.8 times as long as npz, and `auto` tries up to 24 combinations.

## Codecs

One megabyte of 8-byte numbers. `zstd` needs Python 3.14 and is used only when you ask for it.

| Data | Codec | Times smaller | Pack, MB/s | Unpack, MB/s | Peak, MB |
|---|---|---|---|---|---|
| random numbers | raw | 1.00 | 1310722 | 873815 | 0.0 |
| random numbers | zlib | 1.04 | 13 | 209 | 2.1 |
| random numbers | shuffle+zlib | 1.14 | 17 | 194 | 2.1 |
| random numbers | bitshuffle+zlib | 1.13 | 8 | 23 | 10.5 |
| random numbers | zstd | 1.04 | 197 | 320 | 2.1 |
| random numbers | shuffle+zstd | 1.13 | 257 | 258 | 2.1 |
| random numbers | bitshuffle+zstd | 1.13 | 12 | 22 | 10.5 |
| smooth numbers | raw | 1.00 | 1310722 | 1048576 | 0.0 |
| smooth numbers | zlib | 1.11 | 17 | 138 | 2.1 |
| smooth numbers | shuffle+zlib | 1.59 | 22 | 229 | 2.1 |
| smooth numbers | bitshuffle+zlib | 1.83 | 8 | 23 | 10.5 |
| smooth numbers | zstd | 1.10 | 145 | 182 | 2.1 |
| smooth numbers | shuffle+zstd | 1.61 | 107 | 189 | 2.1 |
| smooth numbers | bitshuffle+zstd | 1.76 | 12 | 21 | 10.5 |
| sorted positions | raw | 1.00 | 1310716 | 1048576 | 0.0 |
| sorted positions | zlib | 1.87 | 17 | 125 | 2.1 |
| sorted positions | shuffle+zlib | 2.38 | 36 | 279 | 2.1 |
| sorted positions | bitshuffle+zlib | 2.33 | 10 | 19 | 10.5 |
| sorted positions | zstd | 2.16 | 49 | 190 | 2.1 |
| sorted positions | shuffle+zstd | 2.36 | 184 | 170 | 2.1 |
| sorted positions | bitshuffle+zstd | 2.31 | 14 | 18 | 10.5 |
| eight different numbers | raw | 1.00 | 806595 | 953250 | 0.0 |
| eight different numbers | zlib | 12.19 | 32 | 990 | 2.1 |
| eight different numbers | shuffle+zlib | 2.46 | 22 | 155 | 2.1 |
| eight different numbers | bitshuffle+zlib | 1.21 | 7 | 22 | 10.5 |
| eight different numbers | zstd | 9.23 | 157 | 189 | 2.1 |
| eight different numbers | shuffle+zstd | 2.45 | 44 | 114 | 2.1 |
| eight different numbers | bitshuffle+zstd | 1.39 | 12 | 19 | 10.5 |

`raw` only copies. Random numbers cannot be compressed much by any lossless codec.

## Reading a part

50 single rows of a matrix with 200,000 entries. Smaller parts read less for a small question but make the file and its header larger.

| Entries per part | Parts | File, kB | Header, kB | Bytes read per byte asked | Bytes unpacked per byte asked |
|---|---|---|---|---|---|
| 256 | 782 | 2,143.1 | 164.2 | 16.5 | 17.4 |
| 1,024 | 196 | 1,945.9 | 42.0 | 61.0 | 66.7 |
| 4,096 | 49 | 1,874.2 | 10.7 | 239.1 | 266.8 |
| 16,384 | 13 | 1,791.4 | 3.0 | 917.0 | 1067.2 |
| 262,144 | 1 | 1,782.6 | 0.4 | 11161.5 | 13023.6 |

## Where a row is kept

One row of a matrix with 50,000 entries.

| Place | Size, kB | Median, ms | 95 % interval | 95th percentile |
|---|---|---|---|---|
| memory (SciPy CSR) | 619.4 | 0.006 | 0.006 to 0.007 | 0.007 |
| SMX, part already unpacked | 475.0 | 0.035 | 0.034 to 0.035 | 0.037 |
| SMX, file open | 475.0 | 0.428 | 0.422 to 0.455 | 0.502 |
| SMX, file mapped | 475.0 | 0.432 | 0.423 to 0.459 | 0.553 |
| SMX, opened each time | 475.0 | 1.989 | 1.792 to 2.389 | 3.530 |
| Parquet | 814.6 | 5.661 | 5.449 to 6.431 | 8.548 |

Use memory in inner loops, and files or Parquet to keep and to find things.

Where the time of one part of 4,096 entries goes, in ms:

| Codec | Packed, kB | Read | Digest | Unpack | Place |
|---|---|---|---|---|---|
| raw | 42.6 | 0.003 | 0.108 | 0.006 | 0.791 |
| shuffle+zlib | 37.0 | 0.002 | 0.096 | 0.184 | 0.743 |
| bitshuffle+zlib | 36.5 | 0.002 | 0.093 | 1.060 | 0.918 |

A complete product with a matrix of 400,000 entries. For SciPy the peak is the matrix itself, which must be in memory.

| Place | ms | MB/s | Peak, MB |
|---|---|---|---|
| memory (SciPy CSR) | 0.9 | 5280 | 4.9 |
| SMX file, raw | 138.4 | 35 | 1.8 |
| SMX mapped, raw | 112.0 | 44 | 1.8 |
| SMX file, shuffle+zlib | 117.5 | 42 | 1.8 |
| SMX mapped, shuffle+zlib | 117.3 | 42 | 1.8 |

Finding one of 500 matrices with positions of 500 bits:

| Catalogue | Size, kB | Median, ms |
|---|---|---|
| Parquet | 1,547.5 | 4.2 |
| compressed JSON lines | 1,710.7 | 40.4 |

## A stored formula still has to be calculated

The same product with 16,857 multiplications:

| Way | Median, ms | 95th percentile |
|---|---|---|
| stored formula, read term by term in Python | 30.969 | 52.234 |
| stored formula, bound with NumPy | 0.308 | 0.616 |
| SciPy, compiled, no formula | 0.317 | 0.340 |
| dense BLAS, no formula | 0.373 | 1.016 |
| matrix engine with its cache | 20.983 | 34.789 |

The matrix engine found its plan in 36 of 36 calls; the first call of a new engine took 423.2 ms. Keeping a formula saves the search for matching positions, not the multiplications.

## Reusing the structure of a product

The positions stay the same and the values change. SciPy multiplies from scratch; a plan is built once and then only bound to new values. Break-even is the number of products after which the plan has paid for itself.

| Size | Entries in each | Multiplications | SciPy, ms | Bind, ms | Build, ms | Break-even | Plan, MB | Extra process memory, MB: SciPy / plan |
|---|---|---|---|---|---|---|---|---|
| 50 | 300 | 1,623 | 0.08 (0.08 to 0.08; p95 0.10) | 0.04 (0.04 to 0.04; p95 0.05) | 0.59 | 16 | 0.1 | 0 / 0 |
| 400 | 4,000 | 39,171 | 0.43 (0.43 to 0.43; p95 0.48) | 0.66 (0.64 to 0.69; p95 1.08) | 4.87 | never | 1.5 | 0 / 0 |
| 2000 | 20,000 | 199,515 | 2.21 (2.19 to 2.34; p95 3.07) | 8.15 (7.10 to 11.74; p95 14.91) | 34.01 | never | 7.9 | 0 / 17 |
| 2000 | 100,000 | 4,875,153 | 89.04 (83.31 to 104.66; p95 190.20) | 285.79 (274.59 to 304.66; p95 320.45) | 943.78 | never | 145.6 | 31 / 386 |
| 300 | 30,000 | 2,171,649 | 8.88 (7.94 to 9.74; p95 10.65) | 66.26 (59.54 to 75.26; p95 83.03) | 286.64 | never | 36.9 | 0 / 141 |

Binding was not faster than SciPy in 4 of 5 cases. A plan is therefore never chosen automatically. It is useful for looking at where a result comes from and for zeros that must keep their place; for speed, measure your own case.

## Parameter sweeps

48 states of 8 qubits. Differences help only if many numbers stay the same.

| Sweep | Raw, kB | Each alone, kB | With differences, kB | Stored as difference | Write, ms each | Read, ms each |
|---|---|---|---|---|---|---|
| a phase on one qubit changes | 196.6 | 149.4 | 94.9 | 45 of 48 | 0.73 | 1.90 |
| the first rotation changes | 196.6 | 88.8 | 86.2 | 43 of 48 | 0.46 | 1.30 |
| nothing changes | 196.6 | 89.3 | 10.7 | 45 of 48 | 0.63 | 2.27 |

## Rules instead of tables

Six gates that move or phase basis states, on one basis state.

| Qubits | Matrices of the full register, kB | Rules, kB | Matrices, ms | Rules, ms |
|---|---|---|---|---|
| 8 | 36.9 | 1.9 | 0.04 | 0.36 |
| 11 | 294.9 | 1.9 | 0.09 | 0.42 |
| 14 | 2,359.3 | 1.9 | 0.46 | 0.37 |

The time of building the matrices is not counted.

## Forecast of the memory

| Product | Multiplications | Entries at most | Entries | Forecast, MB | Used, MB |
|---|---|---|---|---|---|
| outer product | 160,000 | 160,000 | 160,000 | 7.74 | 4.51 |
| random, 1 percent | 99,317 | 99,317 | 94,599 | 6.09 | 3.08 |
| random, 10 percent | 579,390 | 160,000 | 155,830 | 9.65 | 4.99 |
| band | 44,990 | 44,990 | 24,994 | 4.32 | 1.46 |

The forecast is an upper bound, so some products that would fit are refused.

## 1 to 500 qubits

Width alone says little: what counts is how many amplitudes a family needs. `refused` means that the limit was reached and nothing was returned.

| Family | Qubits | Stored | Output | Result | ms |
|---|---|---|---|---|---|
| GHZ | 1 | 2 amplitudes | full state | correct | 0.4 |
| GHZ | 2 | 2 amplitudes | full state | correct | 0.9 |
| GHZ | 5 | 2 amplitudes | full state | correct | 5.6 |
| GHZ | 10 | 2 amplitudes | full state | correct | 5.2 |
| GHZ | 20 | 2 amplitudes | full state | correct | 12.3 |
| GHZ | 50 | 2 amplitudes | full state | correct | 32.9 |
| GHZ | 100 | 2 amplitudes | full state | correct | 66.5 |
| GHZ | 200 | 2 amplitudes | full state | correct | 85.0 |
| GHZ | 500 | 2 amplitudes | full state | correct | 193.5 |
| product of rotations | 1 | 2 amplitudes | each qubit's probability | correct | 0.6 |
| product of rotations | 2 | 4 amplitudes | each qubit's probability | correct | 0.7 |
| product of rotations | 5 | 10 amplitudes | each qubit's probability | correct | 1.5 |
| product of rotations | 10 | 20 amplitudes | each qubit's probability | correct | 3.8 |
| product of rotations | 20 | 40 amplitudes | each qubit's probability | correct | 5.5 |
| product of rotations | 50 | 100 amplitudes | each qubit's probability | correct | 16.3 |
| product of rotations | 100 | 200 amplitudes | each qubit's probability | correct | 35.5 |
| product of rotations | 200 | 400 amplitudes | each qubit's probability | correct | 72.1 |
| product of rotations | 500 | 1000 amplitudes | each qubit's probability | correct | 244.3 |
| reversible logic | 1 | 1 amplitude | full state | correct | 0.9 |
| reversible logic | 2 | 1 amplitude | full state | correct | 0.5 |
| reversible logic | 5 | 1 amplitude | full state | correct | 1.7 |
| reversible logic | 10 | 1 amplitude | full state | correct | 3.2 |
| reversible logic | 20 | 1 amplitude | full state | correct | 6.0 |
| reversible logic | 50 | 1 amplitude | full state | correct | 20.4 |
| reversible logic | 100 | 1 amplitude | full state | correct | 38.8 |
| reversible logic | 200 | 1 amplitude | full state | correct | 77.0 |
| reversible logic | 500 | 1 amplitude | full state | correct | 135.3 |
| layers of rotations and CNOT | 1 | 2 amplitudes | full state | correct | 1.1 |
| layers of rotations and CNOT | 2 | 4 amplitudes | full state | correct | 4.4 |
| layers of rotations and CNOT | 5 | 32 amplitudes | full state | correct | 10.3 |
| layers of rotations and CNOT | 10 | 1024 amplitudes | full state | correct | 22.2 |
| layers of rotations and CNOT | 20 | - | full state | refused: the state has 32768 basis states, more than 16384 | 83.3 |
| layers of rotations and CNOT | 50 | - | full state | refused: the state has 32768 basis states, more than 16384 | 150.3 |
| layers of rotations and CNOT | 100 | - | full state | refused: the state has 32768 basis states, more than 16384 | 447.1 |
| layers of rotations and CNOT | 200 | - | full state | refused: the state has 32768 basis states, more than 16384 | 720.9 |
| layers of rotations and CNOT | 500 | - | full state | refused: the state has 32768 basis states, more than 16384 | 1296.5 |

## What this does not show

- No GPU, no cluster and no vendor library with reusable symbolic products (such as cuSPARSE or MKL) was measured.
- LZ4 and ZFP were not measured; neither is part of Python or of this package.
- The methods are established ones: compressed sparse rows, content addressing, byte shuffling, symbolic and numeric phases of sparse products. Nothing here is a new algorithm.
