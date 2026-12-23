"""Write docs/COMPILER_BOARD.md: every installed compiler on every circuit of the fixed set, right or wrong.

    python tools/compiler_board.py                 # writes the report
    python tools/compiler_board.py --check         # fails if a compiler of this package is not correct everywhere
"""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", type=Path, action="append")
    a = p.parse_args()
    import sansqrit
    from sansqrit.board_a30 import board_circuits, board_compilers, board_table, correctness_board
    from sansqrit.quantum.circuit_ir import CircuitIR
    from sansqrit.rewrite_a30 import rewrite
    rewrite(CircuitIR(1).h(0))  # the rules are proved once per process; that second does not belong to the first circuit
    compilers = board_compilers()
    rows = correctness_board(compilers, board_circuits(), repeats=1 if a.check else a.repeats)
    bad = [r for r in rows if r["compiler"].startswith("Sansqrit") and r["status"] != "correct"]
    for r in bad:
        print(f"{r['compiler']} on {r['circuit']}: {r['status']} {r['detail']}", file=sys.stderr)
    if a.check:
        print(f"{len(rows)} results, {len(bad)} of them not correct for the compilers of this package")
        return 1 if bad else 0
    text = f"""# Which compilers keep the meaning of a circuit

Measured with Sansqrit {sansqrit.__version__}, Python {platform.python_version()} on {platform.system()}, one thread. Written by `python tools/compiler_board.py`.

Each compiler gets each circuit of a fixed set. Its output is compared with the input by an exact calculation for every input state and every
measurement result; global phase does not count. "Correct" means that no matrix entry differs by more than 1e-7, "approximate" that the largest
difference is below 1e-4. Nothing is left out, and there is no total: the circuits are few, and which of them matter depends on your work.

The compilers do not all aim at the same thing. Those of this package keep the gate names they are given. Qiskit is asked for RZ, SX, X and CNOT, so
its gate counts are higher where the input has larger gates. Times are the middle of {a.repeats} runs on one computer and include the conversion to and
from the SDK. Where Qiskit drops final swaps and reports a new qubit order, the swaps are put back and counted.

{board_table(rows)}"""
    for out in a.out or [ROOT / "docs/COMPILER_BOARD.md", ROOT / "src/sansqrit/docs/COMPILER_BOARD.md"]:
        out.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(rows)} results written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
