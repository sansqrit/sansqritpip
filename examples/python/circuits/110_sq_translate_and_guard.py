"""See the Python that a .sq script becomes, and watch unsafe code being refused.
Import statements are not allowed in the language.
"""
from sansqrit import run_code, translate
from sansqrit.errors import SecurityError

python = translate("if 2 > 1 {\n    let x = true\n}\n")
compile(python, "translated", "exec")
assert "if 2 > 1:" in python and "x = True" in python

try:
    run_code("import os\n")
except SecurityError as error:
    message = str(error)
else:
    raise AssertionError("imports must be refused")

assert "import" in message
print(python)
