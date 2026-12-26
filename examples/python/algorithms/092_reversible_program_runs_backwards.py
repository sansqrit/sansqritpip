"""A reversible program computes Fibonacci numbers and runs backwards.

The same text runs forwards, in reverse, and compiles into a circuit that agrees on all inputs.
"""
from sansqrit.reversible_lang_a40 import ReversibleProgram

program = ReversibleProgram("""
    var a:4, b:4
    procedure main
        repeat 5
            a += b
            a <=> b
        end
    end
""")
forward = program.run(a=0, b=1)
back = program.run(forward, backwards=True)
compiled = program.compile()
check = program.check(compiled)

assert forward == {"a": 5, "b": 8}
assert back == {"a": 0, "b": 1}
assert check["correct"] and check["every_input"]
print("forward", forward, "- gates in circuit:", len(compiled.circuit))
