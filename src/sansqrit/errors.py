"""Sansqrit exception hierarchy.

Every error raised by the 2.x platform layer carries a stable ``code`` and a
``remediation`` hint so callers (CLI, notebooks, future REST/MCP surfaces) can
show an actionable message instead of a stack trace (register rows API-014,
CMP-021, G-12). The 0.3.x exception names are kept unchanged.
"""
from __future__ import annotations

from typing import Any


class SansqritError(Exception):
    """Base exception for Sansqrit.

    Parameters
    ----------
    message: human readable message.
    code: stable machine readable error code (``SQ-xxx``).
    remediation: what the caller can do about it.
    details: extra JSON-serialisable context.
    """

    code = "SQ-000"

    def __init__(self, message: str = "", *, code: str | None = None, remediation: str | None = None,
                 details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        self.remediation = remediation or getattr(type(self), "default_remediation", "")
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "type": type(self).__name__, "message": self.message,
                "remediation": self.remediation, "details": self.details}


class SansqritSyntaxError(SansqritError):
    """Raised when Sansqrit source cannot be translated."""
    code = "SQ-100"


class SansqritRuntimeError(SansqritError):
    """Raised for DSL/runtime errors."""
    code = "SQ-101"


class QuantumError(SansqritError):
    """Raised for invalid quantum operations."""
    code = "SQ-102"


class ValidationError(SansqritError, ValueError):
    """Input failed validation (schema, units, ranges, missing values)."""
    code = "SQ-200"
    default_remediation = "Check the field named in the message and the function's input schema (sq.describe(name))."


class UnboundParameterError(ValidationError):
    """A circuit still has free symbolic parameters at execution time."""
    code = "SQ-201"
    default_remediation = "Bind every parameter with circuit.bind({...}) before running."


class FeatureNotAvailableError(SansqritError, NotImplementedError):
    """A catalogued feature exists in the roadmap but is not implemented in this release.

    Sansqrit never returns fabricated results for these rows; the error names the
    register row, its priority and its planned release.
    """
    code = "SQ-300"
    default_remediation = "See sq.catalog.get(row_id) for status; use a listed alternative or the classical baseline."


class SolverUnavailableError(SansqritError):
    """The requested solver or optional dependency is not installed."""
    code = "SQ-301"
    default_remediation = "Install the extra named in the message, e.g. pip install 'sansqrit[ortools]'."


class ExecutionModeError(SansqritError):
    """The requested execution mode cannot be honoured; Sansqrit never silently switches modes."""
    code = "SQ-302"
    default_remediation = "Choose an execution mode that sq.plan(...) lists as available, or pass allow_fallback=True explicitly."


class ResourceLimitExceeded(SansqritError, MemoryError):
    """Preflight predicts the job exceeds the memory, qubit or time budget (G-33)."""
    code = "SQ-400"
    default_remediation = "Use a representation listed in details['alternatives'] or raise the budget explicitly."


class BudgetExceededError(SansqritError):
    """Preflight cost quote exceeds the hard spend cap (G-09)."""
    code = "SQ-401"
    default_remediation = "Raise max_cost explicitly, reduce shots, or run on a local simulator."


class InfeasibleProblemError(SansqritError):
    """The optimisation problem has no feasible solution."""
    code = "SQ-500"
    default_remediation = "Relax the constraints listed in details['conflicts'] or check the input data."


class VerificationError(SansqritError):
    """A result failed independent verification against the original problem."""
    code = "SQ-501"


class JobStateError(SansqritError):
    """Illegal job lifecycle transition."""
    code = "SQ-600"


class JobTimeoutError(SansqritError, TimeoutError):
    """An attempt passed its time limit and was stopped."""
    code = "SQ-601"
    default_remediation = "Raise the timeout, make the problem smaller, or use a faster solver."


class WorkerLostError(SansqritError):
    """The process that ran an attempt ended without reporting an outcome."""
    code = "SQ-602"
    default_remediation = "Check the message for the exit code. Running out of memory is a common cause."


class SecurityError(SansqritError, PermissionError):
    """An operation was refused by a security policy (path allow-list, worker auth, payload size)."""
    code = "SQ-700"
    default_remediation = "Use a path inside the allowed workspace (SANSQRIT_WORKSPACE) or supply the worker token."


class UnknownFunctionError(SansqritError, KeyError):
    """No function with that name is registered."""
    code = "SQ-800"
    default_remediation = "Use sq.search('keyword') to find registered function names."

    def __str__(self) -> str:  # KeyError would otherwise quote the message
        return self.message


class SansqritMaturityWarning(UserWarning):
    """Emitted when calling a legacy helper whose result is a toy model, a formula or a classical shortcut."""
