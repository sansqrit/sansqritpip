"""Two pages for people who train circuits: a designer with named angles, and the record of a training run.

    open("designer.html", "w", encoding="utf-8").write(designer_page(model_circuit(model)))
    design = read_design(open("design.json", encoding="utf-8").read())     # saved from the page; its numbers are checked here
    model, readout = design.circuit, design.readout

    with watched(log, "team-a", "job-1") as writer: ...                    # a failure is stored with its reason
    open("run.html", "w", encoding="utf-8").write(training_page(log, "team-a", ["job-1"]))

Each page is one file that loads nothing. The training page draws the events of a ``MetricLog`` and nothing else.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import resources
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .errors import JobStateError, ResourceLimitExceeded, ValidationError, VerificationError
from .learn_a24 import _GATES, Model, Turn
from .metrics_a30 import MetricLog, MetricWriter
from .quantum.circuit_ir import CircuitIR
from .quantum.parameters import Parameter, ParameterExpression

__all__ = ["Design", "design_model", "designer_page", "model_circuit", "read_design", "train_logged", "training_page", "watched"]

SCHEMA = "sansqrit.design/1"
_DRAWN = {"I", "X", "Y", "Z", "H", "S", "Sdg", "T", "Tdg", "SX", "Rx", "Ry", "Rz", "Phase", "U3", "CNOT", "CZ", "CY", "CH", "SWAP", "CRx", "CRy", "CRz", "CP", "RXX", "RYY", "RZZ", "Toffoli"}


def _data(value: Any) -> str:
    """JSON that cannot end the script block it stands in."""
    return json.dumps(value, allow_nan=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _page(title: str, body: str, script: str, data: tuple[str, Any], *, refresh: int | None = None) -> str:
    code = resources.files("sansqrit").joinpath("web", script).read_text(encoding="utf-8")
    digest = base64.b64encode(hashlib.sha256(code.encode()).digest()).decode()
    again = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">{again}'
            f"<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'; form-action 'none'\">"
            f'<title>{html.escape(title)}</title><style>{_STYLE}</style></head><body>{body}<script type="application/json" id="{data[0]}">{_data(data[1])}</script><script>{code}</script></body></html>\n')


_STYLE = """
:root{color-scheme:light;--ink:#191919;--soft:#666;--edge:#dcdcdc;--grid:#ececec;--back:#fff;--panel:#f6f7f8;--accent:#1b64be;--bad:#b3261e;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600}
@media(prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--ink:#efefef;--soft:#a6a6a6;--edge:#3d3d3d;--grid:#2c2c2c;--back:#191919;--panel:#232323;--accent:#6aabf1;--bad:#ff9a92;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05}}
:root[data-theme="dark"]{color-scheme:dark;--ink:#efefef;--soft:#a6a6a6;--edge:#3d3d3d;--grid:#2c2c2c;--back:#191919;--panel:#232323;--accent:#6aabf1;--bad:#ff9a92;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0 auto;max-width:80rem;padding:1.25rem;background:var(--back);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
h1{font-size:1.4rem;margin:0 0 .5rem}h2{font-size:1.1rem;margin:1.75rem 0 .5rem}h3{font-size:1rem;margin:0 0 .25rem}p{max-width:70ch}.soft{color:var(--soft)}
button,input,textarea{font:inherit;color:inherit}button{padding:.3rem .7rem;border:1px solid var(--edge);border-radius:6px;background:var(--panel);cursor:pointer}button:disabled{opacity:.5;cursor:default}
button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:var(--back)}input,textarea{padding:.3rem .5rem;border:1px solid var(--edge);border-radius:6px;background:var(--back)}
:focus-visible{outline:2px solid var(--accent);outline-offset:1px}.bar-of-buttons{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;margin:.75rem 0}
.scroll{overflow-x:auto;border:1px solid var(--edge);border-radius:8px;background:var(--panel);padding:.75rem}#grid{display:grid;width:max-content}.wire{align-self:center;padding-right:.5rem;color:var(--soft);font-family:ui-monospace,Consolas,monospace}
.cell{position:relative;height:3.4rem;padding:0 .35rem;border:0;border-radius:0;background:linear-gradient(var(--soft),var(--soft)) center/100% 1px no-repeat;display:flex;flex-direction:column;align-items:center;justify-content:center}
.cell:hover{background-color:color-mix(in srgb,var(--accent) 12%,transparent)}.cell::before,.cell::after{content:"";position:absolute;left:calc(50% - 1px);width:2px;height:50%}.cell::before{top:0}.cell::after{bottom:0}.cell.up::before,.cell.down::after{background:var(--accent)}
.cell span,.cell small{position:relative;z-index:1}.gate{min-width:2.4rem;padding:.1rem .3rem;border:1px solid var(--accent);border-radius:4px;background:var(--back);font-size:.85rem}.dot-mark,.cell .dot{color:var(--accent);line-height:1}
.cell small{max-width:9rem;overflow:hidden;text-overflow:ellipsis;font-size:.7rem;background:var(--panel);white-space:nowrap}.picked{box-shadow:inset 0 0 0 2px var(--accent)}#status{min-height:1.5rem;color:var(--soft)}#status.bad,.bad{color:var(--bad)}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,22rem),1fr));gap:1.5rem}.charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,26rem),1fr));gap:1.5rem}.slider{display:grid;grid-template-columns:4rem 1fr 7rem;gap:.6rem;align-items:center;margin:.3rem 0}.slider input{min-width:0;width:100%}.slider input[type=range]{padding:0}
.bar{display:grid;grid-template-columns:6.5rem 1fr 4.5rem;gap:.6rem;align-items:center;margin:.3rem 0}.bar b{text-align:right;font-variant-numeric:tabular-nums}.track{position:relative;height:16px;background:linear-gradient(var(--soft),var(--soft)) center/1px 100% no-repeat}.fill{position:absolute;left:50%;height:100%;background:var(--s1);border-radius:0 4px 4px 0}.fill.left{left:auto;right:50%;border-radius:4px 0 0 4px}
table{border-collapse:collapse}th,td{text-align:left;padding:.25rem .9rem .25rem 0;border-bottom:1px solid var(--edge);vertical-align:top}.n{text-align:right;font-variant-numeric:tabular-nums}.code,textarea{font:13px/1.5 ui-monospace,Consolas,monospace}textarea{width:100%}
.tiles{display:flex;flex-wrap:wrap;gap:.5rem 2.25rem;margin:.5rem 0 1rem}.tiles b{display:block;font-size:1.35rem;font-weight:600}.state{font-weight:600}.reason{border-left:3px solid var(--bad);padding:.25rem .75rem;overflow-wrap:anywhere}
.chart{position:relative}.chart svg{display:block;width:100%;height:auto;overflow:visible}.chart text{fill:var(--soft);font-size:12px}.chart .y,.chart .axis{text-anchor:end}.chart .x{text-anchor:middle}.grid{stroke:var(--grid)}.hair{stroke:var(--soft)}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.s1{stroke:var(--s1)}.s2{stroke:var(--s2)}.s3{stroke:var(--s3)}.s4{stroke:var(--s4)}circle.s1{fill:var(--s1)}circle.s2{fill:var(--s2)}circle.s3{fill:var(--s3)}circle.s4{fill:var(--s4)}.dot{stroke:var(--back);stroke-width:2}
.key{display:inline-block;width:14px;height:3px;margin-right:.4rem;vertical-align:middle;border-radius:2px}i.s1{background:var(--s1)}i.s2{background:var(--s2)}i.s3{background:var(--s3)}i.s4{background:var(--s4)}.legend{display:flex;flex-wrap:wrap;gap:.2rem 1rem;margin:0 0 .25rem}
.tip{position:absolute;top:12px;padding:.35rem .6rem;border:1px solid var(--edge);border-radius:6px;background:var(--back);font-size:.85rem;pointer-events:none;white-space:nowrap}details{margin:.5rem 0}.wide{overflow-x:auto}
"""


# ------------------------------------------------------------------ designer
@dataclass(frozen=True)
class Design:
    circuit: CircuitIR
    values: dict[str, float]
    readout: tuple[int, ...]

    def bound(self) -> CircuitIR:
        return self.circuit.bind(self.values) if self.values else self.circuit

    def result(self) -> np.ndarray:
        """<Z> of every qubit with the chosen values."""
        return _z_values(self.bound())


def _z_values(c: CircuitIR) -> np.ndarray:
    p, index = np.abs(c.statevector()) ** 2, np.arange(1 << c.n_qubits)
    return np.array([p @ (1.0 - 2 * (index >> q & 1)) for q in range(c.n_qubits)])


def _checked(circuit: CircuitIR, values: Mapping[str, float], readout: Sequence[int]) -> Design:
    names = [p.name for p in circuit.parameters]
    if circuit.n_qubits > 10 or len(circuit) > 400:
        raise ResourceLimitExceeded("the designer draws up to 10 qubits and 400 gates")
    other = sorted({i.name for i in circuit if i.name not in _DRAWN or i.condition})
    if other:
        raise ValidationError(f"the designer does not draw {', '.join(other)}")
    if len(set(names)) != len(names):
        raise ValidationError("two different parameters have the same name")
    if set(values) != set(names) or not all(type(v) in (int, float) and math.isfinite(v) for v in values.values()):
        raise ValidationError(f"need one finite value for each of: {', '.join(names) or 'nothing'}")
    if not readout or len(set(readout)) != len(readout) or any(type(q) is not int or not 0 <= q < circuit.n_qubits for q in readout):
        raise ValidationError("the output needs one or more different qubits of the circuit")
    return Design(circuit, {k: float(v) for k, v in values.items()}, tuple(readout))


def designer_page(circuit: CircuitIR | None = None, values: Mapping[str, float] | None = None, *, readout: Sequence[int] = (0,)) -> str:
    """A page to place gates, name their angles (``w0``, ``2*w0 + x1``) and move the values. It saves a file for ``read_design``."""
    c = CircuitIR(2, name="design") if circuit is None else circuit
    start = {p.name: 0.5 for p in c.parameters}
    if values is not None and not set(values) <= set(start):
        raise ValidationError(f"the circuit has no {', '.join(sorted(set(values) - set(start)))}")
    d = _checked(c, {**start, **(values or {})}, readout)
    body = """<h1>Circuit designer</h1>
<p class="soft">Choose a gate, then a place on a wire. An angle is a number such as pi/2, a name such as w0, or a formula such as 2*w0 + x1. Everything stays on this page until you save it.</p>
<div class="bar-of-buttons" id="palette" role="group" aria-label="Gates"></div>
<div class="bar-of-buttons"><label id="angleBox">Angle <input id="angle" placeholder="a new name" autocomplete="off"></label><button type="button" id="undo">Undo</button><button type="button" id="more">Add a qubit</button><button type="button" id="less">Remove the last qubit</button></div>
<div id="status" role="status"></div><div class="scroll"><div id="grid" role="group" aria-label="Circuit"></div></div>
<div class="bar-of-buttons" id="inspector" hidden><b id="which"></b><input id="edit" aria-label="Angles of this gate" autocomplete="off"><button type="button" id="setAngle">Set angle</button><button type="button" id="remove">Remove gate</button></div>
<div class="two"><section><h2>Values</h2><p id="noValues" class="soft">No named angles yet.</p><div id="values"></div></section>
<section><h2>Mean of Z on each qubit</h2><div id="bars"></div><p>Output, the mean over the output qubits: <b id="mean" class="n"></b></p></section>
<section><h2>Most likely results</h2><table><thead><tr><th>Bits, qubit 0 on the right</th><th class="n">Chance</th></tr></thead><tbody id="states"></tbody></table></section></div>
<h2>Save</h2><div class="bar-of-buttons"><button type="button" id="save">Save design.json</button></div>
<details><summary>Content of the file</summary><textarea id="file" rows="12" readonly aria-label="Content of design.json"></textarea></details>
"""
    return _page("Sansqrit circuit designer", body, "designer.js", ("design", {"circuit": d.circuit.to_dict(), "values": d.values, "readout": list(d.readout)}))


def read_design(text: str) -> Design:
    """The circuit from the page. Python calculates the result again and refuses a file whose numbers do not fit."""
    if len(text) > 10_000_000:
        raise ResourceLimitExceeded("a design file has at most 10 MB")
    try:
        d = json.loads(text)
        if d["schema"] != SCHEMA:
            raise ValidationError(f"this is not a {SCHEMA} file")
        out = _checked(CircuitIR.from_dict(d["circuit"]), d["values"], d["readout"])
        shown = np.array(d["result"]["z"], dtype=float)
    except (KeyError, TypeError, AttributeError, IndexError, json.JSONDecodeError, RecursionError) as exc:
        raise ValidationError("this is not a design file") from exc
    z = out.result()
    if shown.shape != z.shape or not np.abs(shown - z).max() < 1e-9:
        raise VerificationError("the result in the file is not the result of its circuit")
    return out


def model_circuit(model: Model) -> CircuitIR:
    """A trainable model with its weights as ``w0``, ``w1``... and its features as ``x0``, ``x1``..."""
    w, x = [Parameter(f"w{k}") for k in range(model.n_weights)], [Parameter(f"x{k}") for k in range(model.n_features)]
    c = CircuitIR(model.n_qubits, name=model.name)
    for t in model.turns:
        a: Any = t.offset
        if t.bias is not None:
            a = w[t.bias] + a if a else w[t.bias]
        if t.feature is not None:
            f = x[t.feature] if t.scale is None else w[t.scale] * x[t.feature]
            a = a + f if isinstance(a, ParameterExpression) or a else f
        c.append(t.gate, t.qubits, [a] if t.gate in _GATES else [])
    return c


def _terms(d: Mapping[str, Any]) -> dict[tuple[str, ...], float]:
    """A sum of products: {names: factor}."""
    op = d["op"]
    if op == "const":
        return {(): float(d["value"])}
    if op == "sym":
        return {(d["name"],): 1.0}
    parts = [_terms(a) for a in d["args"]]
    if op in ("+", "-"):
        out = dict(parts[0])
        for k, v in parts[1].items():
            out[k] = out.get(k, 0.0) + (v if op == "+" else -v)
        return out
    if op == "*":
        out = {}
        for a, u in parts[0].items():
            for b, v in parts[1].items():
                k = tuple(sorted(a + b))
                out[k] = out.get(k, 0.0) + u * v
        return out
    if op == "/" and set(parts[1]) == {()} and parts[1][()]:
        return {k: v / parts[1][()] for k, v in parts[0].items()}
    raise ValidationError(f"a trainable angle is a sum of a number, a weight and a feature; {op} is not possible")


def design_model(design: Design) -> tuple[Model, np.ndarray]:
    """The design as a model for training, with its weights. Names starting with ``x`` and a number are features, all others weights."""
    names = sorted((p.name for p in design.circuit.parameters), key=lambda n: (len(n), n))
    feature = {n: int(n[1:]) for n in names if n[0] == "x" and n[1:].isdigit()}
    weights = [n for n in names if n not in feature]
    index, turns = {n: k for k, n in enumerate(weights)}, []
    for i in design.circuit:
        if i.name in ("CNOT", "CZ"):
            turns.append(Turn(i.name, i.qubits))
            continue
        if i.name not in _GATES:
            raise ValidationError(f"{i.name} is not a gate of trainable models; use turns, CZ and CNOT")
        p = i.params[0]
        part: dict[str, Any] = {}
        for k, v in (_terms(p.to_dict()) if isinstance(p, ParameterExpression) else {(): float(p)}).items():
            kinds = "".join("x" if n in feature else "w" for n in sorted(k, key=lambda n: n in feature))
            if v == 0:
                continue
            if kinds == "":
                part["offset"] = v
            elif v != 1 or kinds not in ("w", "x", "wx") or ("bias" if kinds == "w" else "feature") in part:
                raise ValidationError(f"the angle {p} is not weight + weight * feature + number")
            elif kinds == "w":
                part["bias"] = index[k[0]]
            else:
                part["feature"] = next(feature[n] for n in k if n in feature)
                if kinds == "wx":
                    part["scale"] = next(index[n] for n in k if n in index)
        turns.append(Turn(i.name, i.qubits, **part))
    model = Model(design.circuit.name, design.circuit.n_qubits, len(weights), max(feature.values(), default=-1) + 1, tuple(turns), design.readout)
    return model, np.array([design.values[n] for n in weights])


# ------------------------------------------------------------------ runs that are watched
@contextmanager
def watched(log: MetricLog, tenant: str, job: str) -> Iterator[MetricWriter]:
    """A writer for one job. However the block ends, the log says how: done, cancelled, or failed with the reason."""
    w = log.writer(tenant, job)
    try:
        yield w
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}".strip(": ")
        cancelled = isinstance(exc, JobStateError) and bool(log._job(tenant, job)["cancelled"])
        try:
            w.end("cancelled" if cancelled else f"failed: {reason}")
        except JobStateError:
            pass  # the job has ended, or another process has taken it over
        raise
    if not log._job(tenant, job)["ended"]:
        w.end("done")


def train_logged(model: Model, x, y, log: MetricLog, tenant: str, job: str, *, steps: int = 80, rate: float = 0.1, held_out: float = 0.25, seed: int = 0, save_every: int = 10) -> dict[str, Any]:
    """Least squares with Adam. Every step goes to the log as it happens; a job that was interrupted goes on from its last checkpoint."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or len(y) < 4 or not 1 <= steps <= 10_000 or not rate > 0 or not 0 < held_out < 1 or type(save_every) is not int or save_every < 1:
        raise ValidationError("need 4 or more rows with one target each, positive steps and rate, and a part held out between 0 and 1")
    order = np.random.default_rng(seed).permutation(len(y))
    cut = min(len(y) - 1, max(1, round(held_out * len(y))))
    out, seen = order[:cut], order[cut:]
    with watched(log, tenant, job) as log_line:
        old = log_line.restore()
        setting = {"seed": seed, "rate": rate, "rows": len(y), "weights": model.n_weights}
        if old is not None and old["setting"] != setting:
            raise ValidationError("this job was started with other settings")
        first = old["step"] if old else 0
        w, m, v = (np.array(old[k]) for k in ("w", "m", "v")) if old else (np.random.default_rng(seed).normal(0, 0.5, model.n_weights), np.zeros(model.n_weights), np.zeros(model.n_weights))
        for k in range(first + 1, steps + 1):
            start = time.perf_counter()
            e = model.predict(x[seen], w) - y[seen]
            g = model.gradient(x[seen], w, (2 / len(seen)) * e[:, None] * model._z)
            log_line.emit("loss.training", float(np.mean(e ** 2)), step=k)
            log_line.emit("loss.held-out", float(np.mean((model.predict(x[out], w) - y[out]) ** 2)), step=k)
            log_line.emit("gradient-length", float(np.linalg.norm(g)), step=k)
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
            w = w - rate * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-9)
            log_line.emit("seconds-per-step", time.perf_counter() - start, step=k)
            if k % save_every == 0:
                log_line.checkpoint({"setting": setting, "step": k, "w": w.tolist(), "m": m.tolist(), "v": v.tolist()})
    return {"weights": w, "first_step": first + 1, "steps": steps, "held_out": np.sort(out)}


# ------------------------------------------------------------------ the record of a run
def _events(log: MetricLog, tenant: str, job: str, most: int):
    out: list = []
    while part := log.read(tenant, job, after=out[-1].seq if out else 0, limit=10_000):
        out += part
        if len(out) > most:
            raise ResourceLimitExceeded(f"job {job} has more than {most} events; raise max_events to draw it")
    return out


def _run(log: MetricLog, tenant: str, job: str, most: int, now: float) -> dict[str, Any]:
    events = _events(log, tenant, job, most)
    row = log._job(tenant, job)
    end = next((e for e in reversed(events) if e.kind == "state" and e.name == "ended"), None)
    outcome = str(end.value) if end else ""
    idle = now - events[-1].at if events else None
    if end is None:
        state, reason = ("Asked to stop", "") if row["cancelled"] else ("No end recorded", "")
        if events and not row["cancelled"]:
            reason = f"The last event was written {idle:.0f} seconds before this page was made. The job is still running, or it was killed."
    elif outcome.startswith("failed"):
        state, reason = "Failed", outcome[7:].strip() or "The job gave no reason."
    else:
        state, reason = {"done": "Done", "cancelled": "Cancelled"}.get(outcome, "Ended"), "" if outcome in ("done", "cancelled") else outcome
    series: dict[str, dict[int, float]] = {}
    total, replaced = {}, 0
    steps = all(e.step is not None for e in events if e.kind == "gauge")
    for e in events:
        if e.kind == "gauge":
            points = series.setdefault(e.name, {})
            x = e.step if steps else e.seq
            replaced += x in points
            points[x] = float(e.value)
        elif e.kind == "counter":
            total[e.name] = total.get(e.name, 0) + e.value
    groups: dict[str, list[str]] = {}
    for n in series:
        groups.setdefault(n.split(".")[0], []).append(n)
    charts = []
    for title, names in groups.items():
        for part in [names[k:k + 4] for k in range(0, len(names), 4)]:
            charts.append({"title": title, "axis": "step" if steps else "event", "series": [{"name": n.partition(".")[2] or n, "points": [[k, series[n][k]] for k in sorted(series[n])]} for n in part]})
    return {"job": job, "state": state, "reason": reason, "events": len(events), "seconds": events[-1].at - events[0].at if events else 0.0, "charts": charts, "totals": total, "skipped": sum(e.skipped for e in events),
            "replaced": replaced, "restarts": sum(e.kind == "state" and e.name == "restarted" for e in events), "words": [[e.at - events[0].at, e.name, str(e.value)] for e in events if e.kind == "state"]}


_ICON = {"Done": "✓", "Failed": "✕", "Cancelled": "■", "Asked to stop": "■", "Ended": "■", "No end recorded": "?"}


def training_page(log: MetricLog, tenant: str, jobs: Sequence[str], *, max_events: int = 20_000, max_rows: int = 200, refresh: int | None = None) -> str:
    """The recorded events of up to 12 jobs as charts and tables. ``refresh`` loads the file again after so many seconds, for a job that writes it anew."""
    if isinstance(jobs, str) or not 1 <= len(jobs) <= 12 or refresh is not None and (type(refresh) is not int or not 1 <= refresh <= 3600):
        raise ValidationError("give a list of 1 to 12 jobs, and 1 to 3600 seconds between two loads")
    now, e = time.time(), lambda v: html.escape(str(v), quote=True)
    runs = [_run(log, tenant, j, max_events, now) for j in jobs]
    out = [f'<h1>Training runs</h1><p class="soft">Made {time.strftime("%d %B %Y, %H:%M:%S", time.localtime(now))} from the recorded events. Nothing is estimated or filled in.</p>']
    for j, r in enumerate(runs):
        bad = r["state"] == "Failed"
        out.append(f'<section><h2>{e(r["job"])}</h2><p class="state{" bad" if bad else ""}"><span aria-hidden="true">{_ICON[r["state"]]}</span> {e(r["state"])}</p>')
        if r["reason"]:
            out.append(f'<p class="{"reason" if bad else "soft"}">{e(r["reason"])}</p>')
        tiles = [(f"{c['title']}, {s['name']}, last" if s["name"] != c["title"] else f"{c['title']}, last", f"{s['points'][-1][1]:.4g}") for c in r["charts"][:1] for s in c["series"]]
        tiles += [(n, f"{v:,}") for n, v in r["totals"].items()] + [("events", f"{r['events']:,}"), ("from first to last event", f"{r['seconds']:.1f} s")]
        out.append('<div class="tiles">' + "".join(f'<div><span class="soft">{e(a)}</span><b>{e(b)}</b></div>' for a, b in tiles) + "</div>")
        notes = [f"{r['restarts']} restart(s)" if r["restarts"] else "", f"{r['replaced']} reading(s) were repeated after a restart; the later ones are drawn" if r["replaced"] else "", f"{r['skipped']} reading(s) were left out because a reader of the log was too slow" if r["skipped"] else ""]
        if any(notes):
            out.append(f'<p class="soft">{e("; ".join(n for n in notes if n))}.</p>')
        if not r["charts"]:
            out.append('<p class="soft">This job recorded no measurements.</p>')
        out.append('<div class="charts">')
        for k, c in enumerate(r["charts"]):
            legend = "".join(f'<span><i class="key s{n + 1}"></i>{e(s["name"])}</span>' for n, s in enumerate(c["series"])) if len(c["series"]) > 1 else ""
            steps = sorted({p[0] for s in c["series"] for p in s["points"]})
            values = [dict(map(tuple, s["points"])) for s in c["series"]]
            rows = "".join(f'<tr><td class="n">{x}</td>' + "".join(f'<td class="n">{v[x]:.6g}</td>' if x in v else '<td class="n soft">none</td>' for v in values) + "</tr>" for x in steps[-max_rows:])
            some = f" (last {max_rows} of {len(steps)})" if len(steps) > max_rows else ""
            out.append(f'<div><h3>{e(c["title"])}</h3><div class="legend soft">{legend}</div><div class="chart" data-chart="{j}/{k}"></div><details><summary>Values{some}</summary><div class="wide"><table><thead><tr><th class="n">{c["axis"]}</th>'
                       + "".join(f'<th class="n">{e(s["name"])}</th>' for s in c["series"]) + f"</tr></thead><tbody>{rows}</tbody></table></div></details></div>")
        out.append("</div>")
        if r["words"]:
            out.append('<details><summary>State changes</summary><div class="wide"><table><thead><tr><th class="n">Seconds</th><th>Name</th><th>Value</th></tr></thead><tbody>' + "".join(f'<tr><td class="n">{a:.1f}</td><td>{e(n)}</td><td>{e(v)}</td></tr>' for a, n, v in r["words"]) + "</tbody></table></div></details>")
        out.append("</section>")
    return _page("Sansqrit training runs", "".join(out), "training.js", ("runs", runs), refresh=refresh)
