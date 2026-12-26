# Sansqrit 2.0.0a27: matrix files, products and traces

**Release date:** 23 December 2026. Engineering alpha on top of A26. It closes 49 roadmap rows: 4 that were partial and 45
that were not available. 191 rows remain partial, 356 are not available and 28 belong outside the package, so 575 of the 864
rows open at A20 are still open. The roadmap is not complete.

## Modules

| Module | Contents | Checked against |
|---|---|---|
| `smx_a27` | one file format for matrices, read in parts | dense matrices, SciPy, 500-bit integers, forged files |
| `store_a27` | content-addressed store, tokens, sweeps, stated loss, Parquet, exchange, a cache on disk | killed writers, threads and processes at once, random observables |
| `product_a27` | forecast, choice of route, reusable plans, exact fractions | dense products, SciPy, exact fractions |
| `lower_a27` | circuits of up to 500 qubits as local matrices, traces, separable registers | dense simulation, removal of single gates |

The measurements, including those in which SciPy is better, are in [Matrix results](MATRIX_STORAGE_RESULTS.md).

## Matrix files

```python
import numpy as np
import scipy.sparse as sp
from sansqrit.smx_a27 import SmxFile, encode_smx

m = sp.random(300, 300, 0.02, random_state=1, format="csr")
data, report = encode_smx(m)
print(report["layout"], report["codec"], report["bytes"])
f = SmxFile(data)                     # or the name of a file made by write_smx
print(f.rows(10, 12))                 # reads only the parts it needs
x = np.ones(300)
print(abs(f.apply(x) - m @ x).max() < 1e-12)
```

Values keep every bit. `layout` is one of `coo`, `csr`, `csc`, `bsr`, `bitmap` and `dense`; `auto` encodes all and keeps the
smallest. `SmxFile` checks a digest for each part and refuses parts above `max_part` before it allocates memory. A digest shows
damage and changes; it does not show who made the file.

## Keeping matrices

```python
import tempfile
from pathlib import Path
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.store_a27 import BlobStore, MatrixArchive, from_token, to_token

folder = Path(tempfile.mkdtemp())
archive = MatrixArchive(BlobStore(folder))
a = SparseMatrix.from_entries((1 << 500, 1 << 500), {(1 << 499, 3): 1.0, (7, 1 << 400): 2j})
key = archive.put(a)
print(archive.get(key) == a, archive.window(key, 0, 100))
text, size = to_token(a, store=BlobStore(folder))   # fits into a QR code; the token holds only the digest
print(from_token(text, store=BlobStore(folder)) == a, size)
```

`write_parquet` puts many matrices into one table that other tools can read, `export_matrix` writes SciPy and Matrix Market files
and checks them, and `encode_sweep` stores the states of a parameter sweep.

Some functions lose accuracy, and only when you ask for it:

```python
import numpy as np
from sansqrit.store_a27 import grow_state, shrink_state

v = np.random.default_rng(1).normal(size=256) + 0j
v /= np.linalg.norm(v)
data, loss = shrink_state(v, max_infidelity=1e-4)
print(loss["bits"], loss["infidelity"], loss["probability_error"], loss["bytes"], loss["exact_bytes"])
again, stated = grow_state(data)
```

## Products

```python
import scipy.sparse as sp
from sansqrit.product_a27 import ProductPlan, forecast, product

a, b = (sp.random(200, 200, 0.03, random_state=s, format="csr") for s in (1, 2))
print(forecast(a, b).products, forecast(a, b).max_entries)
c, report = product(a, b)
print(report["route"], "-", report["reason"])
plan = ProductPlan(a, b)              # the same positions with other values
print(len(plan.values(a.data * 2, b.data)), plan.sources(*plan.positions[0]))
```

A plan does not make products faster in most cases: in the published measurements it paid off only for the smallest matrices. Use
it to see where a result comes from, to keep the place of results that cancel, and to bind many small sets of values at once.

## Circuits and where a result comes from

```python
from sansqrit.lower_a27 import SeparableState, lower
from sansqrit.quantum import CircuitIR

c = CircuitIR(500)
c.h(0)
for q in range(499):
    c.cx(q, q + 1)
state, report = lower(c).run()
print(len(state), report["peak_support"], report["multiplications"])

d = CircuitIR(3)
d.x(0).h(1).cx(1, 2).z(2)
t = lower(d).trace(0b111)
print(t.text())
print(abs(t.replay() - t.amplitude) < 1e-12)
```

`run` holds only the basis states that have an amplitude. That number can double with every gate. `forecast` gives a bound first,
and the run stops at `max_support` with `ResourceLimitExceeded`. `SeparableState` stores groups of qubits that no gate connects
one by one, so 500 independent qubits need 1,000 numbers.

## Security

Checking every reader of the package with forged files found four places that unpacked compressed data without a limit: messages
and checkpoints of cluster workers, their responses, and stored artifacts. All are limited now. A worker accepts up to four times
`SANSQRIT_MAX_PAYLOAD` after unpacking. Two older matrix readers ended with a Python recursion error on deeply nested text; they
now raise `ValidationError`.

## Limits

- One computer, one thread, no GPU. LZ4, ZFP, cuSPARSE and MKL were not measured.
- Full products from an SMX file are slower than with SciPy's `npz`. The format is for small files, exact values, wide positions
  and reading parts.
- The methods are established. Nothing here is claimed as a new algorithm or as a quantum advantage.
