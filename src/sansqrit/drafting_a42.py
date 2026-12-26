"""Draft an optimisation problem from plain sentences, show every assumption, refuse contradictions (REV-003).

    draft = draft_problem('''
        maximize 3 chairs + 5 tables
        chairs + 2 tables at most 40
        chairs between 0 and 20
        tables is a whole number
    ''')
    draft["status"], draft["assumptions"], draft["problem"]

This reads a small, fixed form of English, one statement per line (or separated by ";"). It does not guess: a line that does not
fit is reported and no problem is returned. It is not a language model. Forms:

    maximize|minimize <sum>            <sum> at most|at least|exactly <number>      (also <=, >=, =, no more than, no less than)
    <name> between <number> and <number>      <name> is a whole number | is yes or no | can be negative

A <sum> is like "3 chairs + 2.5 tables - stools"; names are single words.
"""
from __future__ import annotations

import math
import re
from typing import Any

from .errors import ResourceLimitExceeded, ValidationError
from .problem.ir import ProblemIR

__all__ = ["draft_problem"]

_NUMBER = r"-?\d+(?:\.\d+)?"
_TERM = re.compile(rf"\s*([+-])?\s*({_NUMBER.lstrip('-?')})?\s*\*?\s*([A-Za-z_][A-Za-z0-9_]*)\s*")
_SENSES = (("no more than", "<="), ("at most", "<="), ("<=", "<="), ("no less than", ">="), ("at least", ">="), (">=", ">="), ("exactly", "=="), ("=", "=="))
_WORDS = {"at", "most", "least", "no", "more", "less", "than", "exactly", "between", "and", "is", "maximize", "minimize"}


def _sum(text: str) -> dict[str, float] | None:
    out: dict[str, float] = {}
    at = 0
    while at < len(text):
        m = _TERM.match(text, at)
        if not m or m.end() == at or (at and not m.group(1)) or m.group(3).lower() in _WORDS:
            return None
        out[m.group(3)] = out.get(m.group(3), 0.0) + float(m.group(2) or 1) * (-1 if m.group(1) == "-" else 1)
        at = m.end()
    return out or None


def draft_problem(text: str, *, max_statements: int = 500) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("give at least one statement")
    lines = [s.strip().rstrip(".") for s in re.split(r"[;\n]", text)]
    lines = [s for s in lines if s]
    if len(lines) > max_statements:
        raise ResourceLimitExceeded(f"at most {max_statements} statements")
    objectives, rows, ranges, kinds, negative, unread = [], [], [], {}, set(), []
    for line in lines:
        low = line.lower()
        m = re.match(r"(maximize|maximise|minimize|minimise)\s+(.*)$", line, re.I)
        if m:
            terms = _sum(m.group(2))
            if terms:
                objectives.append(("max" if m.group(1).lower().startswith("max") else "min", terms, line))
            else:
                unread.append(line)
            continue
        m = re.match(rf"([A-Za-z_]\w*)\s+between\s+({_NUMBER})\s+and\s+({_NUMBER})$", line, re.I)
        if m:
            ranges.append((m.group(1), float(m.group(2)), float(m.group(3)), line))
            continue
        m = re.match(r"([A-Za-z_]\w*)\s+(is a whole number|is yes or no|can be negative)$", line, re.I)
        if m:
            what = m.group(2).lower()
            if what == "can be negative":
                negative.add(m.group(1))
            elif kinds.get(m.group(1), what) != what:
                unread.append(line)
            else:
                kinds[m.group(1)] = what
            continue
        for phrase, sense in _SENSES:
            left, found, right = low.partition(phrase) if phrase in low else ("", "", "")
            if found:
                terms = _sum(line[:len(left)])
                if terms and re.fullmatch(_NUMBER, right.strip()):
                    rows.append((terms, sense, float(right.strip()), line))
                else:
                    unread.append(line)
                break
        else:
            unread.append(line)
    problems = [f"not understood: {x}" for x in unread]
    if len(objectives) > 1:
        problems.append("more than one objective: " + " / ".join(o[2] for o in objectives))
    if problems:
        return {"status": "rejected", "reasons": problems, "assumptions": [], "problem": None}
    names = list(dict.fromkeys([n for _, t, _ in objectives for n in t] + [n for t, _, _, _ in rows for n in t] + [r[0] for r in ranges] + sorted(kinds) + sorted(negative)))
    assumptions, reasons = [], []
    bounds: dict[str, tuple[float, float]] = {}
    for name, low_, high, line in ranges:
        a, b = bounds.get(name, (-math.inf, math.inf))
        bounds[name] = (max(a, low_), min(b, high))
        if bounds[name][0] > bounds[name][1]:
            reasons.append(f"contradiction on {name}: {line}")
    p = ProblemIR("drafted", sense=objectives[0][0] if objectives else "min")
    for name in names:
        kind = kinds.get(name)
        low_, high = bounds.get(name, (-math.inf if name in negative else 0.0, math.inf))
        if name not in bounds and name not in negative and kind != "is yes or no":
            assumptions.append(f"{name} is not negative and has no upper limit")
        elif name in negative and name not in bounds:
            assumptions.append(f"{name} has no limits")
        if kind is None:
            assumptions.append(f"{name} may take fractions")
        if kind == "is yes or no":
            if (name in bounds and (low_ > 1 or high < 0)) or name in negative:
                reasons.append(f"contradiction on {name}: it is yes or no and its limits exclude that")
                continue
            p.add_variable(name, lb=max(0.0, low_), ub=min(1.0, high), vtype="integer")
        elif low_ <= high:
            p.add_variable(name, lb=low_, ub=high, vtype="integer" if kind else "continuous")
    if objectives:
        p.set_objective(objectives[0][1])
    else:
        assumptions.append("no objective was stated: any plan that satisfies the limits will do")
    if reasons:
        return {"status": "rejected", "reasons": reasons, "assumptions": assumptions, "problem": None}
    for k, (terms, sense, rhs, _) in enumerate(rows):
        p.add_constraint(f"s{k + 1}", terms, sense, rhs)
    if rows:
        from .proofs_a42 import prove_infeasible
        if prove_infeasible(p, max_nodes=200)["status"] == "infeasible":
            from .business_a15 import conflict_rows
            found = conflict_rows(p)
            said = [rows[int(n[1:]) - 1][3] for n in found["conflict"]]
            return {"status": "rejected", "reasons": ["these statements cannot hold together (with the variable limits): " + " / ".join(said or [r[3] for r in rows])],
                    "assumptions": assumptions, "problem": None}
    return {"status": "drafted", "reasons": [], "assumptions": assumptions, "problem": p,
            "statements": {f"s{k + 1}": r[3] for k, r in enumerate(rows)}}
