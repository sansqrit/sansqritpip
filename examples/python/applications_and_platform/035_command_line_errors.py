"""The command line reports a bad request with a code and a nonzero exit.

An unknown input name is refused before anything is solved.
"""
import contextlib
import io

from sansqrit.cli import main

out, err = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    code = main(["solve", "optimization.knapsack", "--set", "valuez=1"])

assert code == 1
assert "SQ-202" in err.getvalue()
assert "values" in err.getvalue()
assert out.getvalue() == ""
print(err.getvalue().splitlines()[0])
