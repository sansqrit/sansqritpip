"""A page that explains a compilation, and program text for circuits drawn in the editor.

    document = compiled_document(compile_source(text, device))
    open("report.html", "w", encoding="utf-8").write(explain_page(document))
    report_document(open("report.html", encoding="utf-8").read()) == document      # the page carries the artifact it describes

The page is one file without scripts and loads nothing. Pointing at a source line marks the instructions that came from it.
"""
from __future__ import annotations

import html
import json
from collections import Counter
from hashlib import sha256
from typing import Any, Mapping

from .compiler_a7 import circuit_svg
from .errors import ResourceLimitExceeded, ValidationError, VerificationError
from .pipeline_a30 import SourceArtifact
from .quantum.circuit_ir import CircuitIR

SCHEMA = "sansqrit.compiled/1"
_START, _END = '<script type="application/json" id="artifact">', "</script>"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def circuit_counts(circuit: CircuitIR) -> dict[str, Any]:
    """The numbers of the report: gates by size and by name, measurements, resets and depth."""
    gates = [i for i in circuit if i.is_gate]
    return {"gates": len(gates), "one_qubit_gates": sum(len(i.qubits) == 1 for i in gates), "two_qubit_gates": sum(len(i.qubits) == 2 for i in gates),
            "larger_gates": sum(len(i.qubits) > 2 for i in gates), "measurements": sum(i.name == "measure" for i in circuit), "resets": sum(i.name == "reset" for i in circuit),
            "depth": circuit.depth(), "by_name": dict(sorted(Counter(i.name for i in gates).items()))}


def compiled_document(result: SourceArtifact) -> dict[str, Any]:
    """Everything about one compilation as plain data. ``sha256`` covers all other fields."""
    from . import __version__
    a = result.artifact
    document = {"schema": SCHEMA, "compiler": f"sansqrit {__version__}", "file": result.file, "source": result.text, "source_circuit": a.source.to_dict(), "circuit": a.circuit.to_dict(),
                "manifest": a.manifest(), "source_map": result.source_map(), "before": circuit_counts(a.source), "after": circuit_counts(a.circuit)}
    document = json.loads(_canonical(document))
    return {**document, "sha256": sha256(_canonical(document).encode()).hexdigest()}


def check_document(document: Any) -> dict[str, Any]:
    """Refuse a document whose content does not fit its checksum or whose counts do not fit its circuits."""
    if not isinstance(document, Mapping) or document.get("schema") != SCHEMA:
        raise ValidationError(f"this is not a {SCHEMA} document")
    body = {k: v for k, v in document.items() if k != "sha256"}
    try:
        good = sha256(_canonical(body).encode()).hexdigest() == document.get("sha256")
        for circuit, counts in (("source_circuit", "before"), ("circuit", "after")):
            good = good and circuit_counts(CircuitIR.from_dict(document[circuit])) == document[counts]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError(f"the document is damaged: {exc}") from None
    if not good:
        raise VerificationError("the document does not match its checksum or its counts")
    return dict(document)


_STYLE = """
:root{color-scheme:light dark;--ink:#17212b;--soft:#5b6773;--line:#d5dbe1;--back:#fff;--panel:#f5f7f9;--mark:#ffe9a8;--accent:#0b63a5}
@media(prefers-color-scheme:dark){:root{--ink:#e6ebf0;--soft:#9aa7b4;--line:#37424d;--back:#12181e;--panel:#1b232b;--mark:#5c4a12;--accent:#7cc0f5}}
body{margin:0 auto;max-width:76rem;padding:1.5rem;background:var(--back);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
h1{font-size:1.5rem;margin:0 0 .25rem}h2{font-size:1.1rem;margin:2rem 0 .5rem}p{max-width:70ch}
code,pre,.code{font:13px/1.55 ui-monospace,Consolas,monospace}.id{overflow-wrap:anywhere;color:var(--soft)}
table{border-collapse:collapse}th,td{text-align:left;padding:.3rem .9rem .3rem 0;border-bottom:1px solid var(--line);vertical-align:top}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(20rem,1fr));gap:1rem}.code{background:var(--panel);border:1px solid var(--line);border-radius:6px;overflow:auto;max-height:32rem;padding:.4rem 0}
.row{display:flex;gap:.8rem;padding:0 .7rem;white-space:pre}.row:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}.no{color:var(--soft);min-width:2.5rem;text-align:right;user-select:none}.note{color:var(--soft)}
.draw{overflow:auto;border:1px solid var(--line);border-radius:6px;background:#fff}
"""
_ROWS = (("gates", "Gates"), ("one_qubit_gates", "One-qubit gates"), ("two_qubit_gates", "Two-qubit gates"), ("larger_gates", "Larger gates"), ("measurements", "Measurements"), ("resets", "Resets"), ("depth", "Depth"))


def _instruction(i) -> str:
    params = "(" + ", ".join(f"{p:.6g}" if isinstance(p, float) else str(p) for p in i.params) + ")" if i.params else ""
    bits = f" -> {', '.join(f'c{b}' for b in i.clbits)}" if i.clbits else ""
    return f"{i.name}{params} {', '.join(f'q{q}' for q in i.qubits)}{bits}" + (f" if c{i.condition[0]} == {int(i.condition[1])}" if i.condition else "")


def explain_page(document: Mapping[str, Any], *, max_rows: int = 5000) -> str:
    """One HTML page: what went in, what came out, which line became what, and what each pass did."""
    d = check_document(document)
    e = lambda x: html.escape(str(x), quote=True)
    source, circuit = CircuitIR.from_dict(d["source_circuit"]), CircuitIR.from_dict(d["circuit"])
    text, lines, removed, m = d["source"].splitlines(), d["source_map"]["lines"], d["source_map"]["removed"], d["manifest"]
    if len(text) + len(circuit) > max_rows:
        raise ResourceLimitExceeded(f"the page shows at most {max_rows} lines and instructions")
    if len(lines) != len(circuit):
        raise ValidationError("the source map does not fit the circuit")
    used = sorted({n for row in lines for n in row})
    marks = "".join(f".pair:has(.L{n}:is(:hover,:focus)) .L{n}" + "{background:var(--mark)}" for n in used)
    left = []
    for n, row in enumerate(text, 1):
        became = sum(n in x for x in lines)
        note = f"{became} instruction{'s' * (became != 1)}" if became else "; ".join(removed.get(str(n), []))
        left.append(f'<div class="row L{n}" tabindex="{0 if became else -1}"><span class="no">{n}</span><span>{e(row)}</span>' + (f'<span class="note">{e(note)}</span>' if note else "") + "</div>")
    right = [f'<div class="row {" ".join(f"L{n}" for n in row)}"><span class="no">{k}</span><span>{e(_instruction(i))}</span><span class="note">{("line " + ", ".join(map(str, row))) if row else "added by the compiler"}</span></div>'
             for k, (i, row) in enumerate(zip(circuit, lines))]
    counts = "".join(f'<tr><th scope="row">{label}</th><td class="n" data-before="{key}">{d["before"][key]}</td><td class="n" data-after="{key}">{d["after"][key]}</td></tr>' for key, label in _ROWS)
    names = "".join(f'<tr><th scope="row"><code>{e(g)}</code></th><td class="n">{d["before"]["by_name"].get(g, 0)}</td><td class="n">{d["after"]["by_name"].get(g, 0)}</td></tr>'
                    for g in sorted({*d["before"]["by_name"], *d["after"]["by_name"]}))
    passes = "".join(f'<tr><th scope="row">{e(t["pass"])}</th><td class="n">{e(t["before"])}</td><td class="n">{e(t["after"])}</td><td>{e(", ".join(t["properties"]).replace("_", " ") or "none yet")}</td><td class="id"><code>{e(t["digest"][:12])}</code></td></tr>' for t in m["trace"])
    drawings = []
    for title, c in (("Before", source), ("After", circuit)):
        try:
            drawings.append(f'<h3>{title}</h3><div class="draw">{circuit_svg(c)}</div>')
        except ResourceLimitExceeded:
            drawings.append(f"<h3>{title}</h3><p>This circuit is too large to draw.</p>")
    layout = ", ".join(f"q{q} at {p}" for q, p in enumerate(m["initial_layout"]))
    time = "" if m["duration_seconds"] is None else f'<p>Planned duration: {m["duration_seconds"] * 1e6:.4g} microseconds, from the durations in the device profile.</p>'
    data = _canonical(d).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><title>{e(d["file"])}: compilation report</title><style>{_STYLE}{marks}</style></head><body>
<h1>{e(d["file"])}</h1><p>Compiled by {e(d["compiler"])} for {e(m["device"]) if m["device"] else "no particular device"}.</p>
<p class="id">Artifact <code>{d["sha256"]}</code><br>Circuit <code>{e(m["circuit_sha256"])}</code></p>
<h2>Counts</h2><table><thead><tr><th></th><th class="n">Before</th><th class="n">After</th></tr></thead><tbody>{counts}</tbody></table>{time}
<h2>Source and result</h2><p>Point at a line, or move to it with the Tab key, to mark what belongs together.</p>
<div class="pair"><div class="code" aria-label="Source">{"".join(left)}</div><div class="code" aria-label="Result">{"".join(right)}</div></div>
<h2>Passes</h2><table><thead><tr><th>Pass</th><th class="n">Before</th><th class="n">After</th><th>Holds afterwards</th><th>Circuit</th></tr></thead><tbody>{passes}</tbody></table>
<h2>Gates by name</h2><table><thead><tr><th></th><th class="n">Before</th><th class="n">After</th></tr></thead><tbody>{names}</tbody></table>
<h2>Drawings</h2>{"".join(drawings)}<p class="id">Start positions: {e(layout)}</p>
{_START}{data}{_END}</body></html>
"""


def report_document(page: str) -> dict[str, Any]:
    """The artifact inside a report page, after checking it."""
    if not isinstance(page, str) or page.count(_START) != 1:
        raise ValidationError("this page carries no compilation artifact")
    try:
        return check_document(json.loads(page.split(_START)[1].split(_END)[0]))
    except json.JSONDecodeError:
        raise ValidationError("the artifact in this page is damaged") from None


def canvas_source(doc: Mapping[str, Any]) -> str:
    """The ``.sq`` program of a circuit canvas. It is read back and compared before it is returned."""
    from .compiler_a12 import parse_native
    from .compiler_a17 import visual_program
    circuit = visual_program(doc)
    rows = [f"simulate({circuit.n_qubits}) {{", f"    q = quantum_register({circuit.n_qubits})"]
    if circuit.n_clbits:
        rows.append(f"    c = classical_register({circuit.n_clbits})")
    for i in circuit:
        if i.name == "measure":
            rows.extend(f"    measure(q[{q}], c[{b}])" for q, b in zip(i.qubits, i.clbits))
            continue
        line = f"{i.name}({', '.join([*(f'q[{q}]' for q in i.qubits), *(repr(float(p)) for p in i.params)])})"
        rows.append(f"    if c[{i.condition[0]}] == {int(i.condition[1])} {{ {line} }}" if i.condition else f"    {line}")
    text = "\n".join([*rows, "}", ""])
    plain = lambda c: [(i.name, i.qubits, tuple(map(float, i.params)), i.clbits, i.condition and (i.condition[0], int(i.condition[1]))) for i in c]
    try:
        back = parse_native(text)
        same = plain(back) == plain(circuit) and (back.n_qubits, back.n_clbits) == (circuit.n_qubits, circuit.n_clbits)
    except ValidationError as exc:
        raise ValidationError(f"this circuit has no .sq form: {exc}") from None
    if not same:
        raise VerificationError("the .sq text does not read back as the same circuit")
    return text


__all__ = ["compiled_document", "check_document", "circuit_counts", "explain_page", "report_document", "canvas_source"]
