# Alpha 44: editor support for `.sq` files (V2-184)

`sansqrit.editor_a44` reads a program without running it and reports problems with their places. A small VS Code
extension, shipped inside the package, shows them while you type.

```python
from sansqrit import check_source, find_definition

program = """let q = quantum_register(2)
H(q[2])
Rx(q[0], theta)
"""
for p in check_source(program):
    print(p["line"] + 1, p["code"], p["message"])
assert [p["code"] for p in check_source(program)] == ["wire", "unbound"]
assert find_definition(program, 1, 2) == {"line": 0, "start": 4, "end": 5}
```

## Use it in VS Code

VS Code takes extensions from its extensions folder (`%USERPROFILE%\.vscode\extensions` on Windows,
`~/.vscode/extensions` elsewhere):

```text
python -m sansqrit.editor_a44 install-extension <extensions folder>/sansqrit.sansqrit-sq-0.1.0
```

Restart VS Code. If `python` is not the interpreter that has Sansqrit, set `sansqrit.pythonPath` in your user settings.
A folder's own settings cannot choose the program, the extension stays off in folders you have not trusted, and the
checker starts in the temporary folder so that files of the open folder cannot stand in for Python modules.

Without VS Code: `python -m sansqrit.editor_a44 check program.sq` (exit code 1 when there are errors).

## What is reported

| Code | Meaning |
|---|---|
| `syntax` | the text cannot be translated, or a bracket is open |
| `guard` | something `.sq` programs may not use |
| `wire` | a qubit outside its register or simulation, or the same qubit twice in one gate |
| `arguments` | a gate with the wrong number of qubits or angles |
| `unbound` | a name, for example an angle, that has no value |

A `wire` problem inside `if`, `while` or a function is a warning, because the line may never run.

## Limits

- An index is checked only when it follows from whole numbers, constants and `range` loops. Values read at run time, list
  elements and parameters of functions are not followed. No problems does not mean the program runs without error.
- Definitions are found inside one file.
- No completion, formatting, debugger or rename. The extension is not published to the Visual Studio Marketplace.
