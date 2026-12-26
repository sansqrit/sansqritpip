"""GL-102: dynamic programs against device descriptions, and round trips through OpenQASM 3 and QIR."""
import pytest

from sansqrit.controlflow_a23 import Program, bit, register_equals
from sansqrit.dynamic_a41 import DynamicDevice, dynamic_features, validate_dynamic
from sansqrit.errors import ValidationError
from sansqrit.quantum.circuit_ir import CircuitIR

FULL = DynamicDevice("full", 6)


def teleport(angle):
    p = Program(3, 3)
    p.ry(angle, 0)
    p.h(1)
    p.cx(1, 2)
    p.cx(0, 1)
    p.h(0)
    p.measure(0, 0)
    p.measure(1, 1)
    with p.if_(bit(1)):
        p.x(2)
    with p.if_(bit(0)):
        p.z(2)
    p.measure(2, 2)
    return p


def reset_and_register():
    p = Program(2, 2)
    p.h(0)
    p.measure(0, 0)
    p.reset(0)
    p.h(0)
    p.measure(0, 1)
    with p.if_(register_equals([0, 1], 2)):
        p.x(1)
    with p.else_():
        p.h(1)
    return p


def until_one():
    p = Program(1, 1)
    with p.while_(bit(0, 0), max_iterations=4):
        p.h(0)
        p.measure(0, 0)
    return p


@pytest.mark.parametrize("program", [teleport(0.3), teleport(2.0), reset_and_register()], ids=["t1", "t2", "reset"])
def test_round_trips_are_exact(program):
    out = validate_dynamic(program, FULL)
    assert out["conforms"] and out["round_trip"] == {"openqasm3": "equal", "qir": "equal"} and out["warnings"] == []


def test_loop_goes_through_openqasm_and_qir_is_not_claimed():
    out = validate_dynamic(until_one(), FULL)
    assert out["conforms"] and out["round_trip"]["openqasm3"] == "equal" and out["round_trip"]["qir"].startswith("not compared")
    assert out["features"]["loops"] and out["features"]["mid_circuit_measurement"] and out["warnings"] == []


def test_each_missing_feature_is_a_violation():
    device = DynamicDevice("poor", 1, clbits=1, gates=frozenset({"H"}), coupling=(), mid_circuit_measurement=False, reset=False,
                           conditional=False, else_branches=False, loops=False, max_condition_bits=1, max_depth=0)
    said = " | ".join(validate_dynamic(reset_and_register(), device, round_trip=False)["violations"])
    for part in ("2 qubits", "2 classical bits", "middle", "reset", "no conditions", "else branches", "reads 2 bits", "nested 1 deep", "for ['X']"):
        assert part in said, part
    assert "no loops" in " | ".join(validate_dynamic(until_one(), device, round_trip=False)["violations"])
    said = validate_dynamic(teleport(0.1), DynamicDevice("line", 3, coupling=((0, 1),)), round_trip=False)["violations"]
    assert said == ["qubits [1, 2] are not connected"]


def test_mistakes_are_warned_about():
    p = Program(2, 2)
    with p.if_(bit(1)):
        p.x(0)
    with p.while_(bit(0, 0), max_iterations=3):
        p.h(1)
    said = " | ".join(dynamic_features(p)["warnings"])
    assert "bit 1, which nothing has written" in said and "never writes a bit of its condition" in said and "3 times" in said
    c = CircuitIR(1, 1)
    c.append("X", [0], condition=(0, 1))
    assert "gate is conditioned" in dynamic_features(c)["warnings"][0]


def test_wrong_inputs_and_wide_programs():
    for bad in ({"qubits": 0}, {"qubits": 2, "clbits": -1}, {"qubits": 2, "max_depth": 1.5}):
        with pytest.raises(ValidationError):
            DynamicDevice("d", **bad)
    wide = validate_dynamic(CircuitIR(7, 1).h(0).measure(0, 0), DynamicDevice("w", 7))
    assert wide["conforms"] and all(v.startswith("not compared") for v in wide["round_trip"].values())
