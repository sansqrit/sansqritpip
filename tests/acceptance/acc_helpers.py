"""Shared helpers for the acceptance suite."""
import importlib
import itertools
import os
import subprocess
import sys

import numpy as np
import pytest

COVERED: dict[str, list[str]] = {}


def covers(*ids):
    def deco(fn):
        for i in ids:
            COVERED.setdefault(i, []).append(f"{fn.__module__}::{fn.__name__}")
        return pytest.mark.covers(*ids)(fn)
    return deco


def has(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def needs(mod: str):
    return pytest.mark.skipif(not has(mod), reason=f"optional package {mod} not installed")


def cli(*args, cwd=None, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run([sys.executable, "-m", "sansqrit.cli", *args], capture_output=True, text=True, cwd=cwd, env=e,
                          timeout=300)


def kron_reference(n, ops):
    """Independent dense reference: build each gate as a full 2^n matrix with Kronecker products (little endian)."""
    I = np.eye(2)
    psi = np.zeros(2 ** n, complex); psi[0] = 1
    for mat, qs in ops:
        k = len(qs)
        full = np.zeros((2 ** n, 2 ** n), complex)
        for col in range(2 ** n):
            sub = 0
            for j, q in enumerate(qs):
                sub |= ((col >> q) & 1) << j
            for row_sub in range(2 ** k):
                amp = mat[row_sub, sub]
                if amp == 0:
                    continue
                row = col
                for j, q in enumerate(qs):
                    row = (row & ~(1 << q)) | (((row_sub >> j) & 1) << q)
                full[row, col] += amp
        psi = full @ psi
    return psi


def brute_force_min(f, n):
    best, arg = None, None
    for bits in itertools.product([0, 1], repeat=n):
        v = f(bits)
        if best is None or v < best - 1e-12:
            best, arg = v, bits
    return best, arg
