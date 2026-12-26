"""Classical and quantum solver adapters with an explicit registry."""
from .base import SOLVERS, SolveOutcome, SolverInfo, list_solvers, module_available, require_solver, solver_info
from .highs import solve_highs, solve_qp
from .qubo_solvers import solve_qubo, solve_qubo_annealing, solve_qubo_exact, solve_qubo_qaoa

__all__ = ["SOLVERS", "SolveOutcome", "SolverInfo", "list_solvers", "module_available", "require_solver", "solver_info",
           "solve_highs", "solve_qp", "solve_qubo", "solve_qubo_annealing", "solve_qubo_exact", "solve_qubo_qaoa"]
