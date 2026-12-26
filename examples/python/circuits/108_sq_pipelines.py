"""Use the pipeline operator and lambdas of .sq for classical post-processing.
The squares of the even numbers below ten sum to 120.
"""
from sansqrit import run_code

source = """
let total = range(10)
    |> list
let answer = range(10) |> filter(fn(x) => x % 2 == 0) |> map(fn(x) => x * x) |> sum
"""
env = run_code(source.replace("let total = range(10)\n    |> list\n", "let total = range(10) |> list\n"))

assert env["answer"] == sum(x * x for x in range(0, 10, 2)) == 120
assert env["total"] == list(range(10))
print(env["answer"])
