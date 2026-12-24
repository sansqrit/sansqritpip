"""A circuit as a Keras layer, calculated with TensorFlow's own operations.

    net = keras.Sequential([keras.Input((2,)), CircuitLayer(reuploading(2, qubits=2)), keras.layers.Dense(1)])

Every derivative that TensorFlow knows works, also second ones and ``tf.function``. A saved model holds the circuit as data and
loads in a program that has imported this module. Importing it requires TensorFlow (``pip install sansqrit[tensorflow]``).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .autodiff_a28 import _z
from .errors import FeatureNotAvailableError, ValidationError
from .learn_a24 import _GATES, Model
from .modelops_a28 import _model, _unmodel

try:
    import keras
    import tensorflow as tf
except ImportError as exc:  # pragma: no cover - exercised only without TensorFlow
    raise FeatureNotAvailableError("The Keras layer needs TensorFlow. Install with: pip install sansqrit[tensorflow]") from exc

__all__ = ["CircuitLayer", "tensorflow_model"]


def tensorflow_model(model: Model, *, qubits: Sequence[int] | None = None):
    """f(weights, rows) with <Z> of each named qubit. Both must have the same type, 32 or 64 bits."""
    z = _z(model, range(model.n_qubits) if qubits is None else qubits)

    def f(w, x):
        w, x = tf.convert_to_tensor(w), tf.convert_to_tensor(x)
        if x.dtype not in (tf.float32, tf.float64) or w.dtype != x.dtype:
            raise ValidationError(f"need weights and rows of the same type, 32 or 64 bits, not {w.dtype.name} and {x.dtype.name}")
        if x.shape.rank != 2 or x.shape[1] != model.n_features or w.shape != (model.n_weights,):
            raise ValidationError(f"need {model.n_weights} weights and rows with {model.n_features} features")
        real, kind = x.dtype, tf.complex64 if x.dtype == tf.float32 else tf.complex128
        s = tf.one_hot(tf.zeros(tf.shape(x)[:1], tf.int32), 1 << model.n_qubits, dtype=kind)
        for t, (source, phase, square) in zip(model.turns, model._acts):
            other = tf.constant(phase, kind) * tf.gather(s, source, axis=1)
            if t.gate not in _GATES:
                s = other
                continue
            a = tf.fill(tf.shape(x)[:1], tf.constant(t.offset, real))
            if t.bias is not None:
                a += w[t.bias]
            if t.feature is not None:
                a += x[:, t.feature] * (1 if t.scale is None else w[t.scale])
            c, k = tf.cos(a / 2)[:, None], tf.sin(a / 2)[:, None]
            s += tf.cast((c - 1) * tf.constant(square, real), kind) * s + tf.complex(tf.zeros_like(k), -k) * other
        return tf.matmul(tf.math.real(s) ** 2 + tf.math.imag(s) ** 2, tf.constant(z.T, real))
    return f


@keras.saving.register_keras_serializable(package="sansqrit")
class CircuitLayer(keras.layers.Layer):
    """Rows of features in, <Z> of each named qubit out."""

    def __init__(self, model: Model | Mapping[str, Any], qubits: Sequence[int] | None = None, seed: int = 0, **options: Any):
        super().__init__(**options)
        if keras.backend.backend() != "tensorflow":
            raise FeatureNotAvailableError(f"Keras runs on {keras.backend.backend()} here; set KERAS_BACKEND=tensorflow, or use the PyTorch layer or the JAX function")
        try:
            self.circuit = model if isinstance(model, Model) else _unmodel(model)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError("need a Model of sansqrit.learn_a24") from exc
        self.qubits, self.seed = tuple(range(self.circuit.n_qubits) if qubits is None else qubits), seed
        self._f = tensorflow_model(self.circuit, qubits=self.qubits)

    def build(self, shape):
        if shape[-1] != self.circuit.n_features:
            raise ValidationError(f"need rows with {self.circuit.n_features} features")
        start = np.random.default_rng(self.seed).normal(0, 0.5, self.circuit.n_weights)
        self.angles = self.add_weight(shape=(self.circuit.n_weights,), initializer=lambda shape, dtype=None: tf.constant(start, dtype or tf.float32), name="angles")

    def call(self, x):
        return self._f(tf.convert_to_tensor(self.angles), x)

    def compute_output_shape(self, shape):
        return (shape[0], len(self.qubits))

    def get_config(self):
        return {**super().get_config(), "model": _model(self.circuit), "qubits": list(self.qubits), "seed": self.seed}
