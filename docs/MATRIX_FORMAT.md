# Sparse matrix storage format (SQCSR1 / SQR1)

For programs that read or write the files of `sansqrit.matrix_a20.SparseChunkStore` (roadmap ME-070). The test
`tests/test_a42_interop.py` holds a reader written only from this page and compares it with the library and SciPy.

## Store
An SQLite file with two tables, `sq20_roots(hash TEXT PRIMARY KEY, raw BLOB)` and `sq20_chunks(hash TEXT PRIMARY KEY, raw BLOB)`.
`hash` is the lower-case hexadecimal SHA-256 of `raw`. A reader must check it. The handle of a matrix is the hash of its root.

## Root
UTF-8 JSON with sorted keys and no spaces:

| key | value |
|---|---|
| `format` | `"SQCSR1"` |
| `shape` | two decimal **strings** (they may exceed 64 bits) |
| `nnz` | number of stored entries |
| `rows` | list of `[row index as string, [chunk hash, ...]]`, rows ascending; empty rows are left out |

The chunks of a row are read in order; columns rise strictly across them.

## Chunk (one piece of a row)
All integers in the header are big-endian.

| bytes | content |
|---|---|
| 4 | `SQR1` |
| 2 | B: coordinate width in bits, `max(1, bit length of (number of columns - 1))` |
| 4 | n: number of entries, 1 or more |
| 2 | D: width of one column code |
| 2 | C: width of one value code |
| 4 | u: number of different values |
| 16·u | the values: real and imaginary part as **little-endian** IEEE-754 doubles, in order of first use |
| ceil(D·n/8) | column codes |
| ceil(C·n/8) | value codes (index into the values) |

Codes are packed most significant bit first, without gaps; unused bits of the last byte are zero. The first column code is the
column itself; each later code is `column - previous column - 1`. D is the bit length of the largest column code, C the bit
length of `u - 1`, both at least 1. No value is zero, infinite or NaN; equal bytes appear once.

## Limits and what is not promised
The library refuses widths above 500 bits and more than 2048 entries in one chunk, and applies the byte and entry limits given
to the store. Hashes detect damage; they are not signatures. The format carries no encryption. A change of layout gets a new
magic (`SQR2`, `SQCSR2`); readers must reject magics they do not know.
