"""Scientific arrays that keep their units, dimension names, coordinates and metadata through files (DATA-014).

    q = Quantity([1.0, 2.0], "eV", ("state",), {"state": [0, 1]}, {"method": "exact"})
    q.to("hartree")
    save_quantities("data.nc", {"energy": q});  load_quantities("data.nc")["energy"]

Files: ``.nc`` (NetCDF 3, through SciPy), ``.npz`` (NumPy), ``.h5`` (HDF5, needs ``h5py``). NetCDF 3 has no complex or 64-bit
integer type: complex values are stored as a pair and marked, and integers beyond 32 bits are refused rather than rounded.
Units are products of the known names with powers, for example ``"kg m^2 s^-2"``; conversion between different dimensions raises.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError

__all__ = ["Quantity", "load_quantities", "save_quantities", "unit_factor"]

_BASE = ("m", "kg", "s", "A", "K", "mol", "cd")
# name: (factor to base units, powers of the base units)
_UNITS = {name: (1.0, tuple(int(i == k) for i in range(7))) for k, name in enumerate(_BASE)}
_UNITS.update({"g": (1e-3, (0, 1, 0, 0, 0, 0, 0)), "Hz": (1.0, (0, 0, -1, 0, 0, 0, 0)), "N": (1.0, (1, 1, -2, 0, 0, 0, 0)),
               "J": (1.0, (2, 1, -2, 0, 0, 0, 0)), "W": (1.0, (2, 1, -3, 0, 0, 0, 0)), "Pa": (1.0, (-1, 1, -2, 0, 0, 0, 0)),
               "C": (1.0, (0, 0, 1, 1, 0, 0, 0)), "V": (1.0, (2, 1, -3, -1, 0, 0, 0)), "T": (1.0, (0, 1, -2, -1, 0, 0, 0)),
               "eV": (1.602176634e-19, (2, 1, -2, 0, 0, 0, 0)), "hartree": (4.3597447222060e-18, (2, 1, -2, 0, 0, 0, 0)),
               "angstrom": (1e-10, (1, 0, 0, 0, 0, 0, 0)), "bohr": (5.29177210544e-11, (1, 0, 0, 0, 0, 0, 0)),
               "min": (60.0, (0, 0, 1, 0, 0, 0, 0)), "h": (3600.0, (0, 0, 1, 0, 0, 0, 0)), "rad": (1.0, (0,) * 7), "1": (1.0, (0,) * 7)})
_PREFIXES = {"T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "c": 1e-2, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}
_PREFIXABLE = {"m", "g", "s", "A", "K", "mol", "Hz", "N", "J", "W", "Pa", "C", "V", "T", "eV"}
_MAX = 50_000_000


def _parse(unit: str) -> tuple[float, tuple[int, ...]]:
    if not isinstance(unit, str) or not unit.strip():
        raise ValidationError('write a unit, "1" for a pure number')
    factor, powers = 1.0, [0] * 7
    for part in unit.split():
        m = re.fullmatch(r"([A-Za-z1]+)(?:\^(-?\d))?", part)
        if not m:
            raise ValidationError(f"cannot read the unit {part!r}")
        name, power = m.group(1), int(m.group(2) or 1)
        if name in _UNITS:
            f, p = _UNITS[name]
        elif name[0] in _PREFIXES and name[1:] in _PREFIXABLE:
            f, p = _UNITS[name[1:]]
            f *= _PREFIXES[name[0]]
        else:
            raise ValidationError(f"unknown unit {name!r}")
        factor *= f ** power
        powers = [a + b * power for a, b in zip(powers, p)]
    return factor, tuple(powers)


def unit_factor(source: str, target: str) -> float:
    a, b = _parse(source), _parse(target)
    if a[1] != b[1]:
        raise ValidationError(f"{source} and {target} measure different things")
    return a[0] / b[0]


@dataclass
class Quantity:
    values: Any
    unit: str
    dims: tuple[str, ...] = ()
    coords: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values)
        if self.values.dtype.kind not in "iufc" or self.values.size > _MAX:
            raise ValidationError("values are numbers, at most 50 million of them")
        _parse(self.unit)
        self.dims = tuple(self.dims)
        if len(self.dims) != self.values.ndim or len(set(self.dims)) != len(self.dims) or not all(isinstance(d, str) and re.fullmatch(r"[A-Za-z_]\w*", d) for d in self.dims):
            raise ValidationError("name every dimension once, with a plain word")
        self.coords = {k: np.asarray(v) for k, v in self.coords.items()}
        for k, v in self.coords.items():
            if k not in self.dims or v.ndim != 1 or len(v) != self.values.shape[self.dims.index(k)] or v.dtype.kind not in "iuf":
                raise ValidationError(f"the coordinate {k} must give one number for every place of its dimension")
        try:
            self.metadata = json.loads(json.dumps(self.metadata, allow_nan=False))
        except (TypeError, ValueError) as e:
            raise ValidationError(f"metadata must be plain data: {e}") from None

    def to(self, unit: str) -> "Quantity":
        return Quantity(self.values * unit_factor(self.unit, unit), unit, self.dims, dict(self.coords), dict(self.metadata))


def _head(quantities: Mapping[str, Quantity]) -> dict[str, Any]:
    return {"schema": "sansqrit.quantities/1", "variables": {
        n: {"unit": q.unit, "dims": list(q.dims), "coords": sorted(q.coords), "metadata": q.metadata, "dtype": q.values.dtype.str, "shape": list(q.values.shape)}
        for n, q in quantities.items()}}


def _arrays(quantities: Mapping[str, Quantity]) -> dict[str, np.ndarray]:
    out = {}
    for n, q in quantities.items():
        out[n] = q.values
        for k, v in q.coords.items():
            out[f"{n}__{k}"] = v
    return out


def _rebuild(head: Mapping[str, Any], array) -> dict[str, Quantity]:
    if head.get("schema") != "sansqrit.quantities/1":
        raise ValidationError("this file was not written by save_quantities")
    out = {}
    for n, v in head["variables"].items():
        values = array(n, v["dtype"], v["shape"])
        out[n] = Quantity(values, v["unit"], tuple(v["dims"]), {k: array(f"{n}__{k}", None, None) for k in v["coords"]}, v["metadata"])
    return out


def save_quantities(path, quantities: Mapping[str, Quantity]) -> None:
    path = Path(path)
    if not quantities or not all(isinstance(q, Quantity) and re.fullmatch(r"[A-Za-z]\w*", n) and "__" not in n for n, q in quantities.items()):
        raise ValidationError("give quantities with plain names without a double underscore")
    head, arrays = json.dumps(_head(quantities)), _arrays(quantities)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        np.savez(path, __head__=np.array(head), **arrays)
    elif suffix in (".h5", ".hdf5"):
        h5py = _h5py()
        with h5py.File(path, "w") as f:
            f.attrs["head"] = head
            for n, v in arrays.items():
                f.create_dataset(n, data=v)
            for n, q in quantities.items():
                f[n].attrs["units"] = q.unit
                for k, d in enumerate(q.dims):
                    f[n].dims[k].label = d
    elif suffix == ".nc":
        _save_netcdf(path, quantities, head, arrays)
    else:
        raise ValidationError("the file ends with .nc, .npz or .h5")


def _save_netcdf(path, quantities, head, arrays) -> None:
    from scipy.io import netcdf_file
    stored = {}
    for name, v in arrays.items():
        if v.dtype.kind == "c":
            v = np.stack([v.real, v.imag], axis=-1).astype("f8")
        elif v.dtype.kind in "iu":
            if v.size and (v.min() < -2**31 or v.max() >= 2**31):
                raise ValidationError("NetCDF 3 holds integers of 32 bits; use .npz or .h5 for larger ones")
            v = v.astype("i4")
        else:
            v = v.astype("f8" if v.dtype.itemsize > 4 else "f4")
        stored[name] = v
    with netcdf_file(path, "w", version=2) as f:
        f.sansqrit_head = head.encode("utf-8")
        for name, v in stored.items():
            owner = name.split("__")[0]
            q = quantities[owner]
            dims = []
            for k, size in enumerate(v.shape):
                label = (name.split("__")[1] if "__" in name else q.dims[k] if k < len(q.dims) else "complex")
                dim = f"{owner}_{label}"
                if dim not in f.dimensions:
                    if size == 0:
                        raise ValidationError("NetCDF 3 cannot hold an empty dimension")
                    f.createDimension(dim, size)
                dims.append(dim)
            var = f.createVariable(name, v.dtype, tuple(dims))
            var.units = (q.unit if "__" not in name else "1").encode()
            var[...] = v


def _h5py():
    try:
        import h5py
    except ImportError:
        raise FeatureNotAvailableError("HDF5 files need the package h5py") from None
    return h5py


def load_quantities(path, *, max_bytes: int = 1 << 30) -> dict[str, Quantity]:
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ResourceLimitExceeded("the file is larger than the limit")
    suffix = path.suffix.lower()
    try:
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as f:
                return _rebuild(json.loads(str(f["__head__"])), lambda n, d, s: np.array(f[n]))
        if suffix in (".h5", ".hdf5"):
            with _h5py().File(path, "r") as f:
                return _rebuild(json.loads(f.attrs["head"]), lambda n, d, s: np.array(f[n]))
        if suffix == ".nc":
            from scipy.io import netcdf_file
            with netcdf_file(path, "r", mmap=False) as f:
                def array(n, dtype, shape):
                    v = np.array(f.variables[n].data)
                    if dtype is None:
                        return v.astype(v.dtype.newbyteorder("="))
                    if np.dtype(dtype).kind == "c":
                        v = v[..., 0] + 1j * v[..., 1]
                    return v.astype(np.dtype(dtype)).reshape(shape)
                return _rebuild(json.loads(f.sansqrit_head.decode("utf-8")), array)
    except (KeyError, ValueError, TypeError, AttributeError, OSError) as e:
        raise ValidationError(f"the file is damaged or was not written by save_quantities: {e}") from e
    raise ValidationError("the file ends with .nc, .npz or .h5")
