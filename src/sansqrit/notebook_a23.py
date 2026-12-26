"""Interactive circuits for notebooks.

    explorer = explore(circuit)      # one slider per free parameter
    explorer.widget                  # shows the controls, the diagram and the results

Moving a control binds the circuit to the new values and runs it again. Before every run the size of the circuit is compared
with the limits, so a control that changes the number of qubits or layers cannot start a run that is too large.
"""
from __future__ import annotations

import html
import math
from typing import Any, Callable, Mapping

import numpy as np

from .compiler_a7 import circuit_svg
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, SansqritError, ValidationError
from .quantum import CircuitIR

HARD_QUBIT_LIMIT = 20


class CircuitExplorer:
    """Runs a circuit again whenever a value changes. Works without Jupyter through :meth:`set`.

    ``source`` is a circuit with free parameters, or a function that returns a circuit for the current values. ``controls`` maps
    each name to ``(low, high)``, ``(low, high, start)`` or a list of choices; whole-number limits give a whole-number control.
    """

    def __init__(self, source: CircuitIR | Callable[..., CircuitIR], controls: Mapping[str, Any] | None = None, *, observable: Any = None,
                 shots: int = 0, seed: int | None = 7, max_qubits: int = 12, max_operations: int = 2000):
        if type(max_qubits) is not int or not 1 <= max_qubits <= HARD_QUBIT_LIMIT:
            raise ResourceLimitExceeded(f"max_qubits must lie between 1 and {HARD_QUBIT_LIMIT}")
        if type(max_operations) is not int or not 1 <= max_operations <= 100_000:
            raise ResourceLimitExceeded("max_operations must lie between 1 and 100000")
        if type(shots) is not int or not 0 <= shots <= 1_000_000:
            raise ResourceLimitExceeded("shots must lie between 0 and 1000000")
        self.source, self.observable, self.shots, self.seed = source, observable, shots, seed
        self.max_qubits, self.max_operations = max_qubits, max_operations
        controls = dict(controls or {})
        if isinstance(source, CircuitIR):
            names = [p.name for p in source.parameters]
            unknown = sorted(set(controls) - set(names))
            if unknown:
                raise ValidationError(f"the circuit has no parameter {', '.join(unknown)}")
            controls = {n: controls.get(n, (-math.pi, math.pi, 0.0)) for n in names}
        elif not callable(source):
            raise ValidationError("give a circuit or a function that returns one")
        self.controls = {name: self._control(name, spec) for name, spec in controls.items()}
        self.values = {name: c["start"] for name, c in self.controls.items()}
        self.runs = 0
        self.circuit: CircuitIR | None = None
        self.result: dict[str, Any] | None = None
        self.message = ""
        self._box = None
        self.run()

    @staticmethod
    def _control(name: str, spec: Any) -> dict[str, Any]:
        if isinstance(spec, list):
            if not spec:
                raise ValidationError(f"{name}: no choices")
            return {"choices": spec, "start": spec[0]}
        try:
            low, high = spec[0], spec[1]
            start = spec[2] if len(spec) > 2 else low
            fine = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (low, high, start)) and low <= start <= high and len(spec) <= 3
        except (TypeError, IndexError):
            fine = False
        if not fine:
            raise ValidationError(f"{name}: give (low, high), (low, high, start) or a list of choices")
        return {"low": low, "high": high, "start": start, "whole": all(isinstance(v, int) for v in (low, high, start))}

    def set(self, **values: Any) -> dict[str, Any] | None:
        """Change values and run again. Returns the new result, or None if the limits refused the run (see ``message``)."""
        for name, value in values.items():
            c = self.controls.get(name)
            if c is None:
                raise ValidationError(f"no control {name!r}")
            if value not in c["choices"] if "choices" in c else not (isinstance(value, (int, float)) and c["low"] <= value <= c["high"] and (not c["whole"] or value == int(value))):
                raise ValidationError(f"{name} = {value!r} lies outside its control")
        self.values.update(values)
        return self.run()

    def _bound(self) -> CircuitIR:
        if isinstance(self.source, CircuitIR):
            circuit = self.source
            self._check(circuit)
            return circuit.bind(self.values) if circuit.num_parameters else circuit
        circuit = self.source(**self.values)
        if not isinstance(circuit, CircuitIR):
            raise ValidationError("the function must return a CircuitIR")
        self._check(circuit)
        if circuit.num_parameters:
            raise ValidationError(f"free parameters remain: {', '.join(p.name for p in circuit.parameters)}")
        return circuit

    def _check(self, circuit: CircuitIR) -> None:
        if circuit.n_qubits > self.max_qubits:
            raise ResourceLimitExceeded(f"{circuit.n_qubits} qubits; this view runs at most {self.max_qubits}")
        if len(circuit) > self.max_operations:
            raise ResourceLimitExceeded(f"{len(circuit)} operations; this view runs at most {self.max_operations}")

    def run(self) -> dict[str, Any] | None:
        self.circuit = self.result = None  # never show the result of other values
        try:
            circuit = self._bound()
            if circuit.has_mid_circuit_measurement() or any(not i.is_gate and i.name not in {"measure", "barrier"} for i in circuit):
                raise ValidationError("this view runs circuits of gates with measurements at the end only")
            gates = CircuitIR(circuit.n_qubits)
            for i in circuit:
                if i.is_gate:
                    gates.instructions.append(i)
            state = gates.statevector()
            p = np.abs(state) ** 2
            n = circuit.n_qubits
            result: dict[str, Any] = {"values": dict(self.values), "type": "exact simulation", "probabilities": {format(k, f"0{n}b"): float(p[k]) for k in np.flatnonzero(p > 1e-12)}}
            if self.observable is not None:
                result["expectation"] = float(np.real(self.observable.expectation(state)))
            if self.shots:
                draw = np.random.default_rng(self.seed).multinomial(self.shots, p / p.sum())
                result["counts"] = {format(k, f"0{n}b"): int(draw[k]) for k in np.flatnonzero(draw)}
                result["type"] = "exact simulation with sampled counts"
        except SansqritError as error:
            self.message = str(error)
        else:
            self.circuit, self.result, self.message = circuit, result, ""
            self.runs += 1
        if self._box is not None:
            self._view.value = self.html()
        return self.result

    # ------------------------------------------------------------------ display
    def html(self, *, bars: int = 16) -> str:
        """Diagram and results as escaped, self-contained HTML."""
        if self.result is None:
            return f'<div role="alert"><b>Not run.</b> {html.escape(self.message)}</div>'
        try:
            picture = circuit_svg(self.circuit)
        except ResourceLimitExceeded:
            picture = f"<p>{html.escape(repr(self.circuit))} (too large to draw)</p>"
        shown = sorted(self.result["probabilities"].items(), key=lambda kv: (-kv[1], kv[0]))
        rows = "".join(f'<tr><td><code>{k}</code></td><td><div style="background:#0369a1;height:12px;width:{max(1, round(240 * v))}px"></div></td><td>{v:.4f}'
                       + (f" ({self.result['counts'].get(k, 0)} of {self.shots})" if self.shots else "") + "</td></tr>" for k, v in shown[:bars])
        rest = f"<p>{len(shown) - bars} further outcomes are not listed.</p>" if len(shown) > bars else ""
        value = f"<p>Expectation value: {self.result['expectation']:.6f}</p>" if "expectation" in self.result else ""
        return f'<div style="overflow-x:auto">{picture}</div><p>{self.result["type"].capitalize()}</p>{value}<table>{rows}</table>{rest}'

    @property
    def widget(self):
        """The ipywidgets box with one control per value."""
        if self._box is None:
            try:
                import ipywidgets as w
            except ImportError as exc:
                raise FeatureNotAvailableError("Interactive controls need ipywidgets. Install with: pip install sansqrit[notebook]") from exc
            items, self._view = [], w.HTML()
            for name, c in self.controls.items():
                common = {"description": name, "value": self.values[name]}
                if "choices" in c:
                    control = w.Dropdown(options=c["choices"], **common)
                elif c["whole"]:
                    control = w.IntSlider(min=c["low"], max=c["high"], continuous_update=False, **common)
                else:
                    control = w.FloatSlider(min=c["low"], max=c["high"], step=(c["high"] - c["low"]) / 200 or 0.01, continuous_update=False, readout_format=".3f", **common)
                control.observe(lambda change, name=name: self.set(**{name: change["new"]}), names="value")
                items.append(control)
            self.inputs = dict(zip(self.controls, items))
            self._box = w.VBox([*items, self._view])
            self._view.value = self.html()
        return self._box

    def _repr_mimebundle_(self, include=None, exclude=None):
        try:
            return self.widget._repr_mimebundle_(include=include, exclude=exclude)
        except FeatureNotAvailableError:
            return {"text/html": self.html(), "text/plain": repr(self)}

    def __repr__(self) -> str:
        return f"CircuitExplorer(values={self.values}, runs={self.runs}" + (f", message={self.message!r})" if self.message else ")")


def explore(source, controls=None, **options) -> CircuitExplorer:
    """Make an interactive view of a circuit; see :class:`CircuitExplorer`."""
    return CircuitExplorer(source, controls, **options)
