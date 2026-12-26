"""A circuit as a PyTorch layer. The circuit is simulated on the CPU by Sansqrit; first derivatives are exact.

Importing this module requires PyTorch (``pip install sansqrit[torch]``).
"""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np

from .autodiff_a28 import _z, pullback
from .errors import FeatureNotAvailableError, ValidationError
from .learn_a24 import Model

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised only without PyTorch
    raise FeatureNotAvailableError("The PyTorch layer needs PyTorch. Install with: pip install sansqrit[torch]") from exc


def circuit_id(model: Model, qubits: Sequence[int]) -> str:
    """Names the structure of a circuit, not its weights."""
    return hashlib.sha256(repr((model.n_qubits, model.n_weights, model.n_features, model.turns, tuple(qubits))).encode()).hexdigest()


class _Run(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, model, z):
        rows, weights = x.detach().numpy().astype(float), w.detach().numpy().astype(float)
        s = model.states(rows, weights)
        ctx.kept = model, z, rows, weights, s, x.dtype, w.dtype
        return torch.from_numpy(np.abs(s) ** 2 @ z.T).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        if torch.is_grad_enabled():  # create_graph=True: going on would lose a part of the second derivative without a word
            raise FeatureNotAvailableError("this layer has first derivatives only (create_graph=True was asked); jax_a28.jax_model has all orders")
        model, z, rows, weights, s, dx, dw = ctx.kept
        by_w, by_x = pullback(model, rows, weights, (g.numpy().astype(float) @ z) * s, final=s)
        return torch.from_numpy(by_x).to(dx), torch.from_numpy(by_w).to(dw), None, None


class QuantumLayer(torch.nn.Module):
    """Rows of features in, <Z> of each named qubit out; trained like any other layer.

    ``state_dict`` holds the weights and the name of the circuit, and loading it into another circuit is refused.
    Tensors on a GPU are refused, because the work would silently move to the CPU. Second derivatives raise an error.
    """

    def __init__(self, model: Model, *, qubits: Sequence[int] | None = None, weights=None, seed: int = 0, dtype: "torch.dtype | None" = None):
        super().__init__()
        if not isinstance(model, Model):
            raise ValidationError("need a Model of sansqrit.learn_a24")
        self.model, self.qubits = model, tuple(range(model.n_qubits) if qubits is None else qubits)
        self._z = _z(model, self.qubits)
        start = np.random.default_rng(seed).normal(0, 0.5, model.n_weights) if weights is None else np.asarray(weights, dtype=float)
        if start.shape != (model.n_weights,) or not np.isfinite(start).all():
            raise ValidationError(f"need {model.n_weights} finite weights")
        self.weight = torch.nn.Parameter(torch.tensor(start, dtype=dtype or torch.get_default_dtype()))

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        for name, t in (("the input", x), ("the weights", self.weight)):
            if t.device.type != "cpu":
                raise FeatureNotAvailableError(f"{name} is on {t.device}; this layer calculates on the CPU only. Move it with .cpu()")
        if x.ndim < 1 or x.shape[-1] != self.model.n_features or not x.is_floating_point():
            raise ValidationError(f"need real numbers with {self.model.n_features} features in the last place")
        return _Run.apply(x.reshape(-1, x.shape[-1]), self.weight, self.model, self._z).reshape(*x.shape[:-1], len(self.qubits))

    def get_extra_state(self) -> dict[str, Any]:
        return {"circuit": circuit_id(self.model, self.qubits)}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        if state.get("circuit") != circuit_id(self.model, self.qubits):
            raise ValidationError("the saved weights belong to another circuit")

    def extra_repr(self) -> str:
        return f"{self.model.name}: {self.model.n_features} features, {self.model.n_qubits} qubits, {self.model.n_weights} weights, {len(self.qubits)} outputs"


__all__ = ["QuantumLayer", "circuit_id"]
