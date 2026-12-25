"""A customer pilot and the gate from pilot to production.

The terms are written first (owner, data rights, baseline, exit criteria) and cannot be edited afterwards. Promotion is
refused while anything is missing: every criterion needs a measured value that meets it, with the file that shows it,
and a person other than the owner to sign. Made-up data can rehearse a pilot but can never promote one.

    pilot = Pilot("pilot.json")
    pilot.open(name="routing", owner="ana", data_rights="customer's own data, processed on their computer, deleted after",
               baseline={"metric": "cost", "value": 100.0, "how": "last month's plan"},
               exit_criteria=[{"metric": "cost", "at_most": 95.0}], synthetic=False)
    pilot.add_evidence("report.csv", metric="cost", value=93.0, by="ben")
    pilot.promote(by="carla", reason="criteria met")
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SecurityError, ValidationError


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _number(x: Any) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValidationError("a measured value or limit is a finite number")
    return float(x)


def _text(x: Any, what: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise ValidationError(f"{what} is needed")
    return x.strip()


class Pilot:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _write(self, state: Mapping[str, Any]) -> None:
        part = self.path.with_name(self.path.name + ".part")
        part.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(part, self.path)

    def _read(self) -> dict[str, Any]:
        state = json.loads(self.path.read_text(encoding="utf-8"))
        if _digest(state["terms"]) != state["terms_sha256"]:
            raise SecurityError("the written terms were changed")
        return state

    def open(self, *, name: str, owner: str, data_rights: str, baseline: Mapping[str, Any], exit_criteria: Sequence[Mapping[str, Any]],
             synthetic: bool) -> str:
        if self.path.exists():
            raise ValidationError("this pilot is already written; new terms need a new file")
        base = {"metric": _text(baseline.get("metric"), "the metric of the baseline"), "value": _number(baseline.get("value")),
                "how": _text(baseline.get("how"), "how the baseline was measured")}
        criteria = []
        for c in exit_criteria:
            limits = [k for k in ("at_least", "at_most") if k in c]
            if len(limits) != 1:
                raise ValidationError("each exit criterion has a metric and one of at_least or at_most")
            criteria.append({"metric": _text(c.get("metric"), "the metric of a criterion"), limits[0]: _number(c[limits[0]])})
        if not criteria or len({c["metric"] for c in criteria}) != len(criteria):
            raise ValidationError("give at least one exit criterion, each with its own metric")
        if not isinstance(synthetic, bool):
            raise ValidationError("say whether the data is made up (synthetic=True or False)")
        terms = {"name": _text(name, "a name"), "owner": _text(owner, "an owner"), "data_rights": _text(data_rights, "the data rights"),
                 "baseline": base, "exit_criteria": criteria, "synthetic": synthetic, "opened": time.time()}
        self._write({"terms": terms, "terms_sha256": _digest(terms), "evidence": [], "promoted": None})
        return _digest(terms)

    def add_evidence(self, file: str | Path, *, metric: str, value: float, by: str) -> None:
        state = self._read()
        if state["promoted"]:
            raise ValidationError("the pilot is closed")
        if metric not in {c["metric"] for c in state["terms"]["exit_criteria"]}:
            raise ValidationError(f"no exit criterion measures {metric!r}")
        file = Path(file).resolve()
        if not file.is_file() or file.stat().st_size == 0:
            raise ValidationError("evidence is a file that is not empty")
        state["evidence"].append({"metric": metric, "value": _number(value), "file": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                                  "by": _text(by, "who measured"), "at": time.time()})
        self._write(state)

    def missing(self) -> list[str]:
        """Everything that stands between this pilot and production. The newest evidence of a metric counts."""
        state = self._read()
        newest = {e["metric"]: e for e in state["evidence"]}
        out = ["the data is made up"] if state["terms"]["synthetic"] else []
        for c in state["terms"]["exit_criteria"]:
            e = newest.get(c["metric"])
            if e is None:
                out.append(f"no evidence for {c['metric']}")
                continue
            file = Path(e["file"])
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != e["sha256"]:
                out.append(f"the evidence file for {c['metric']} is gone or changed")
            met = e["value"] >= c["at_least"] if "at_least" in c else e["value"] <= c["at_most"]
            if not met:
                out.append(f"{c['metric']} is {e['value']:g}, which misses the criterion")
        return out

    def promote(self, *, by: str, reason: str) -> dict[str, Any]:
        state = self._read()
        if state["promoted"]:
            raise ValidationError("the pilot is already promoted")
        if _text(by, "who decides") == state["terms"]["owner"]:
            raise SecurityError("the owner of the pilot cannot also approve it")
        blocked = self.missing()
        if blocked:
            raise SecurityError("promotion is blocked: " + "; ".join(blocked))
        state["promoted"] = {"by": by, "reason": _text(reason, "a reason"), "at": time.time()}
        self._write(state)
        return dict(state["promoted"])

    def status(self) -> dict[str, Any]:
        state = self._read()
        return {**state, "missing": [] if state["promoted"] else self.missing()}
