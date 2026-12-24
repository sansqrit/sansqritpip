"""Map column names to business terms and say where the mapping is ambiguous (REV-007).

    g = Glossary({"customer_id": ["client", "account no"], "amount": ["total", "value"], "net": ["value"]})
    out = g.map_columns(["Client", "Value", "amout"])
    out["mapping"], out["ambiguous"], out["suggestions"], out["ready"]

A column is mapped only when exactly one term claims it and no other column claims that term. Everything else is listed with its
choices. Look-alike spellings are suggested, never applied.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any, Iterable, Mapping

from .errors import ResourceLimitExceeded, ValidationError

__all__ = ["Glossary"]


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


class Glossary:
    def __init__(self, terms: Mapping[str, Iterable[str]], *, max_terms: int = 2000):
        if not terms or len(terms) > max_terms:
            raise ResourceLimitExceeded(f"between 1 and {max_terms} terms")
        self.claims: dict[str, set[str]] = {}
        self.terms = list(terms)
        for term, synonyms in terms.items():
            if isinstance(synonyms, str):
                raise ValidationError("the synonyms of a term are a list")
            for word in (term, *synonyms):
                if not isinstance(word, str) or not _key(word):
                    raise ValidationError("terms and synonyms are words")
                self.claims.setdefault(_key(word), set()).add(term)

    def conflicts(self) -> dict[str, list[str]]:
        """Synonyms that the glossary itself gives to more than one term."""
        return {k: sorted(v) for k, v in self.claims.items() if len(v) > 1}

    def map_columns(self, columns: Iterable[str], *, choices: Mapping[str, str] | None = None) -> dict[str, Any]:
        """``choices`` maps a column to the term a person picked."""
        columns, choices = list(columns), dict(choices or {})
        if any(not isinstance(c, str) or not c for c in columns) or len(set(columns)) != len(columns) or len(columns) > 2000:
            raise ValidationError("columns are different, non-empty names")
        if set(choices) - set(columns) or set(choices.values()) - set(self.terms):
            raise ValidationError("a choice names a column of the table and a term of the glossary")
        found = {c: {choices[c]} if c in choices else set(self.claims.get(_key(c), ())) for c in columns}
        taken: dict[str, list[str]] = {}
        for c, terms in found.items():
            for t in terms:
                taken.setdefault(t, []).append(c)
        mapping, ambiguous, unmapped, suggestions = {}, [], [], {}
        for c in columns:
            terms = found[c]
            if not terms:
                unmapped.append(c)
                close = difflib.get_close_matches(_key(c), list(self.claims), n=3, cutoff=0.8)
                if close:
                    suggestions[c] = sorted({t for k in close for t in self.claims[k]})
            elif len(terms) > 1:
                ambiguous.append({"column": c, "reason": "several terms claim it", "choices": sorted(terms)})
            else:
                term = next(iter(terms))
                others = [o for o in taken[term] if o != c]
                picked = c in choices and not any(o in choices and choices[o] == term for o in others)
                if others and not picked and not all(o in choices and choices[o] != term for o in others):
                    ambiguous.append({"column": c, "reason": "several columns claim the term", "choices": [term], "also": others})
                else:
                    mapping[c] = term
        return {"mapping": mapping, "ambiguous": ambiguous, "unmapped": unmapped, "suggestions": suggestions, "ready": not ambiguous}
