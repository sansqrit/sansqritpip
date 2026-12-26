"""Rules, normal form, shared analyses, source lines, learned passes, ansatz circuits and orders for sparse states and trains."""
import json
import math

import numpy as np
import pytest

from sansqrit.chemistry_a22 import ExcitationAnsatz, excitation_generators
from sansqrit.compiler_a7 import equivalent_instrument
from sansqrit.device_profile import DeviceProfile
from sansqrit.errors import ResourceLimitExceeded, UnboundParameterError, ValidationError, VerificationError
from sansqrit.pipeline_a30 import Analysis, AnalysisManager, PassChooser, SharedPass, circuit_features, compile_source, expected_loss, run_passes
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR
from sansqrit.quantum.parameters import Parameter
from sansqrit.rewrite_a30 import Rule, catalogue, commute, dependencies, form_key, gate_cost, normal_form, rewrite
from sansqrit.shape_a30 import ansatz_compile, constant_start, ladder_circuit, line_order, pack_support, pauli_circuit, sparse_run, structure_study, structured_workloads, train_in_order
from sansqrit.structures_a29 import Train

NAMES = list(INSTRUCTION_SET)
CT, ROT = ["H", "S", "T", "Tdg", "CNOT", "X", "Z", "Sdg"], ["Rz", "Rx", "H", "CNOT", "CZ", "RZZ"]


def circuit(seed, pool=NAMES, n=4, m=40):
    rng = np.random.default_rng(seed)
    c = CircuitIR(n, global_phase=0.3)
    for _ in range(m):
        g = pool[rng.integers(len(pool))]
        k, p = INSTRUCTION_SET[g]
        c.append(g, rng.permutation(n)[:k or n].tolist(), rng.choice([0.3, math.pi / 2, -1.2, math.pi, 0.7], p).tolist())
    return c


def two(c):
    return sum(i.is_gate and len(i.qubits) > 1 for i in c)


def gap(a, b):
    return float(np.abs(a.unitary_matrix() - b.unitary_matrix()).max())


def device(name, n, edges, second="CNOT", loss=8e-3):
    return DeviceProfile(name, n, ("U3", second), tuple(edges), {"U3": 3e-8, second: 3e-7, "measure": 1e-6, "reset": 1e-6}, (1e-4,) * n, (8e-5,) * n, {"U3": 2e-4, second: loss})


LINE = device("line", 5, [(k, k + 1) for k in range(4)])


# ------------------------------------------------------------------ rules
def test_every_rule_holds_and_wrong_ones_are_refused():
    rules = catalogue()
    assert len(rules) >= 80 and len({r.text for r in rules}) == len(rules)
    r = Rule.parse("CNOT 0 1; Rz(a) 1; CNOT 0 1 -> RZZ(a) 0 1")
    assert len(r.left) == 3 and len(r.right) == 1
    for wrong in ("H 0; S 0 -> S 0; H 0", "Rz(a) 0; Rz(b) 0 -> Rz(a-b) 0", "CNOT 0 1 -> CNOT 1 0", "Rx(a) 0 -> Rx(a+0.001) 0", "S 0; H 0; S 0 -> SX 0"):
        with pytest.raises((ValidationError, VerificationError)):
            Rule.parse(wrong)
    for broken in ("H 0", "FOO 0 -> H 0", "H 0 -> H 1", "Rz(__import__('os')) 0 -> Z 0"):
        with pytest.raises(ValidationError):
            Rule.parse(broken)


def test_phases_of_rules_are_tracked():
    c = CircuitIR(1).x(0).z(0).x(0).z(0)  # minus the identity
    out, report = rewrite(c)
    assert len(out) == 0 and gap(c, out) < 1e-12 and abs(abs(out.global_phase) - math.pi) < 1e-9 and report["rules"]


@pytest.mark.parametrize("pool", [NAMES, CT, ROT], ids=["all gates", "Clifford and T", "rotations"])
def test_rewriting_keeps_the_matrix_and_never_costs_more(pool):
    cost, before, after = gate_cost(), 0, 0
    for seed in range(6):
        c = circuit(seed, pool, 4, 60)
        out, _ = rewrite(c)
        before, after = before + len(c), after + len(out)
        assert gap(c, out) < 1e-9 and sum(map(cost, out)) <= sum(map(cost, c)) + 1e-9
    if pool is CT:
        assert after < 0.6 * before


def test_patterns_match_only_where_they_apply():
    rule = ["CNOT 0 1; CNOT 0 1 ->"]
    gone = lambda c: len(rewrite(c, rules=rule)[0])
    assert gone(CircuitIR(3).cx(0, 1).cx(0, 1)) == 0
    assert gone(CircuitIR(3).cx(0, 1).cx(1, 0)) == 2                          # other direction
    assert gone(CircuitIR(3).cx(0, 1).z(0).cx(2, 1).cx(0, 1)) == 2            # both neighbours commute with the pair
    assert gone(CircuitIR(3).cx(0, 1).h(1).cx(0, 1)) == 3                     # this one does not
    c = CircuitIR(3, 1).cx(0, 1)
    c.measure(1, 0)
    assert gone(c.cx(0, 1)) == 3                                              # nothing passes a measurement of its target
    d = CircuitIR(2, 1)
    d.measure(0, 0)
    d.append("X", [1], condition=(0, 1)).append("X", [1])
    out, _ = rewrite(d)
    assert equivalent_instrument(d, out) and sum(i.name == "X" for i in out) == 2
    c = CircuitIR(2).append("Rz", [0], [0.2]).append("Rz", [0], [0.3])
    assert len(rewrite(c, rules=["Rz(a) 0; Rz(b) 0 -> Rz(a+b) 0"], prices={"Rz": 1.0})[0]) == 1
    assert [i.name for i in rewrite(CircuitIR(1).z(0), rules=["Z 0 -> S 0; S 0"], prices={"S": 0.1})[0]] == ["S", "S"]  # prices decide


def test_parameters_stay_free_and_limits_hold():
    a = Parameter("a")
    c = CircuitIR(2).append("Rz", [0], [a]).cx(0, 1).append("Rz", [0], [a * 2]).cx(0, 1)
    out, _ = rewrite(c)
    assert len(out) == 1 and set(out.parameters) == {a} and gap(c.bind({a: 0.7}), out.bind({a: 0.7})) < 1e-12
    with pytest.raises(ValidationError):
        rewrite("no circuit")
    with pytest.raises(ValidationError):
        form_key(CircuitIR(1).append("Rz", [0], [a]).append("Rx", [0], [Parameter("a")]))


def test_commute_agrees_with_the_matrices():
    rng = np.random.default_rng(5)
    yes = no = 0
    for _ in range(400):
        a, b = (CircuitIR(4) for _ in range(2))
        for c in (a, b):
            g = NAMES[rng.integers(len(NAMES))]
            k, p = INSTRUCTION_SET[g]
            c.append(g, rng.permutation(4)[:k or 3].tolist(), rng.uniform(-3, 3, p).tolist())
        x, y = a.unitary_matrix(), b.unitary_matrix()
        same = np.abs(x @ y - y @ x).max() < 1e-10
        claim = commute(*a, *b)
        assert claim <= same  # a wrong yes would break programs
        yes, no = yes + claim, no + (not claim)
    assert yes > 50 and no > 50


# ------------------------------------------------------------------ normal form
def test_the_normal_form_ignores_the_order_of_commuting_gates():
    rng = np.random.default_rng(1)
    for seed in range(5):
        c = circuit(seed, m=40)
        items = list(c)
        moved = 0
        for _ in range(400):
            j = int(rng.integers(len(items) - 1))
            if commute(items[j], items[j + 1]):
                items[j], items[j + 1], moved = items[j + 1], items[j], moved + 1
        d = CircuitIR(c.n_qubits, global_phase=c.global_phase)
        for i in items:
            d.append(i.name, i.qubits, i.params)
        assert moved > 20 and form_key(c) == form_key(d) and gap(c, normal_form(c)) < 1e-10
    assert form_key(CircuitIR(2).h(0).x(0)) != form_key(CircuitIR(2).x(0).h(0))
    before, after = dependencies(list(CircuitIR(2).h(0).z(1).cx(0, 1)), 2)
    assert before == [set(), set(), {0, 1}] and after == [[2], [2], []]


# ------------------------------------------------------------------ analyses
def test_analyses_are_kept_until_the_program_changes():
    c = circuit(3, CT, 4, 30)
    m = AnalysisManager()
    seen = []

    def look(work, get):
        seen.append((get("levels"), get("critical_path")))
    look1, look2 = SharedPass("one", look, preserves=("counts", "interactions", "dependencies", "levels", "critical_path", "clifford")), SharedPass("two", look)
    out, r = run_passes(c, [look1, look2, "rewrite", look2], manager=m, check=True)
    assert seen[0] == seen[1] and r["trace"][1]["computed"] == 0 and r["trace"][0]["computed"] >= 3 and r["trace"][3]["computed"] >= 3
    assert gap(c, out) < 1e-9 and len(r["source"]) == len(out)
    assert max(seen[0][0]) + 1 == c.depth() or len(seen[0][0]) == len(c)


def test_wrong_promises_wrong_types_and_circles_are_found():
    def add(work, get):
        get("counts")
        work.units.pop()
        work.removed[29] = "test"
    c = circuit(3, CT, 4, 30)
    with pytest.raises(VerificationError, match="counts"):
        run_passes(c, [SharedPass("liar", add, preserves=("counts",))], check=True)
    with pytest.raises(VerificationError, match="lost track"):
        run_passes(c, [SharedPass("careless", lambda w, get: w.units.pop())])
    with pytest.raises(ValidationError, match="unknown pass"):
        run_passes(c, ["nothing"])
    with pytest.raises(ValidationError):
        AnalysisManager([Analysis("a", int, lambda w, get: get("b"), ("b",)), Analysis("b", int, lambda w, get: get("a"), ("a",))])
    bad = AnalysisManager([Analysis("a", int, lambda w, get: "text")])
    with pytest.raises((ValidationError, VerificationError, TypeError)):
        run_passes(c, [SharedPass("reader", lambda w, get: get("a"))], manager=bad)


# ------------------------------------------------------------------ source lines
PROGRAM = """# demo
simulate(3) {
    q = quantum_register(3)
    c = classical_register(2)
    H(q[0])
    H(q[0])

    for i in range(2) {
        CNOT(q[i], q[i+1])   # chain
        Rz(q[i+1], PI/4)
        CNOT(q[i], q[i+1])
    }
    H(q[2])
    measure(q[0], c[0])
    if c[0] == 1 { X(q[1]) }
    measure(q[1], c[1])
}
"""


def test_every_output_instruction_leads_to_its_source_line():
    r = compile_source(PROGRAM, LINE)
    text = PROGRAM.splitlines()
    names = {5: "H", 6: "H", 9: "CNOT", 10: "Rz", 11: "CNOT", 13: "H", 14: "measure", 15: "X", 16: "measure"}
    for k, i in enumerate(r.circuit):
        for n, line in r.where(k):
            assert n in names and line == text[n - 1].strip()
            assert k in r.became(n)
        if i.name == "measure":
            assert [n for n, _ in r.where(k)] in ([14], [16])
        if i.condition:
            assert 15 in [n for n, _ in r.where(k)]
    assert set(r.removed()) == {5, 6} and not r.became(5)  # the two H gates cancel
    named = {n for k in range(len(r.circuit)) for n, _ in r.where(k)} | set(r.removed())
    assert named == set(names)
    m = r.source_map()
    assert len(m["lines"]) == len(r.circuit) and json.loads(json.dumps(m)) == m and "added by the compiler" not in r.listing().splitlines()[0]
    plain = compile_source(PROGRAM, optimize=False)
    assert equivalent_instrument(plain.artifact.source, compile_source(PROGRAM).circuit)
    with pytest.raises(ValidationError):
        r.became(99)


@pytest.mark.parametrize("line", ["Rz(q[0], nope)", "FOO(q[0])", "CNOT(q[0], q[0])", "H(q[7])", "Rz(q[0])", "x = 5 +"])
def test_errors_name_the_source_line(line):
    with pytest.raises(ValidationError) as e:
        compile_source(f"# one\nsimulate(2) {{\n    q = quantum_register(2)\n\n    H(q[0])\n    {line}\n}}\n")
    assert e.value.details["line"] == 6


def test_a_running_program_reports_lines_of_its_own_text(capsys):
    from sansqrit.dsl import run_code
    with pytest.raises(NameError) as e:
        run_code("# c\n\nx = 1\n\nif x == 1 {\n    # note\n    y = undefined_name\n}\n", filename="demo.sq")
    frames = [f for f in e.traceback if str(f.path).endswith("demo.sq")]
    assert frames[-1].lineno + 1 == 7
    with pytest.raises(SyntaxError) as e:
        run_code("# c\n\nx = 1\n\ny = (1 +\n", filename="demo.sq")
    assert e.value.lineno == 5


# ------------------------------------------------------------------ learned passes
def test_the_learned_choice_is_reproducible_exact_and_measured_on_new_circuits():
    ring = device("ring", 5, [(k, (k + 1) % 5) for k in range(5)], "CZ", 5e-3)
    examples = [(circuit(s, pool, 4, 25), d) for s in range(3) for pool in (CT, ROT) for d in (LINE, ring)]
    a, b = PassChooser().learn(examples), PassChooser().learn(examples)
    assert np.array_equal(a.weights, b.weights) and np.array_equal(PassChooser.from_json(a.to_json()).weights, a.weights)
    fresh = [(circuit(50 + s, pool, 4, 25), LINE) for s in range(2) for pool in (CT, ROT)]
    r = a.study(fresh)
    total = {k: v["loss"] for k, v in r["total"].items()}
    assert len(r["rows"]) == len(fresh) and total["all"] <= min(total.values()) + 1e-12 and {"default", "fixed", "learned", "all"} <= set(total)
    assert sum(x["learned"]["loss"] for x in r["rows"]) == pytest.approx(total["learned"])
    for c, d in fresh[:2]:
        artifact = a.compile(c, d)
        assert artifact.verify() and a.choose(c, d) == a.choose(c, d)
    assert len(circuit_features(fresh[0][0], LINE)) == 11
    assert expected_loss(CircuitIR(2).cx(0, 1), LINE) == pytest.approx(-math.log(1 - 8e-3))
    with pytest.raises(ValidationError):
        PassChooser.from_json("{}")


# ------------------------------------------------------------------ products of Pauli rotations
def product(terms, n):
    """Independent reference: full matrices, the last letter of a word is qubit 0."""
    letter = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    u = np.eye(1 << n, dtype=complex)
    for word, angle in terms:
        p = np.eye(1)
        for x in word:
            p = np.kron(p, letter[x])
        u = (math.cos(angle / 2) * np.eye(1 << n) - 1j * math.sin(angle / 2) * p) @ u
    return u


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_pauli_products_are_exact_and_need_fewer_gates(n):
    ours = plain = 0
    for seed in range(4):
        rng = np.random.default_rng([n, seed])
        terms = [("".join(rng.choice(list("IXYZ"), n)), float(rng.uniform(-2, 2))) for _ in range(10)]
        c, r = pauli_circuit(terms, n)
        ladder = ladder_circuit(terms, n)
        want = product(terms, n)
        for x in (c, ladder):
            got = x.unitary_matrix()
            k = np.vdot(got, want) / len(want)
            assert abs(abs(k) - 1) < 1e-9 and np.abs(want - k * got).max() < 1e-7
        assert np.abs(want - c.unitary_matrix()).max() < 1e-7 or any(set(w) == {"I"} for w, _ in terms)
        assert r["verified"] and r["cnots"] == two(c)
        ours, plain = ours + two(c), plain + two(ladder)
    assert ours <= (0 if n == 1 else 0.7 * plain)


def test_pauli_products_with_parameters_and_bad_input():
    a, b = Parameter("a"), Parameter("b")
    terms = [("XXYZ", a), ("YXXZ", a * -1), ("ZZII", b), ("XXYZ", 0.3)]
    c, r = pauli_circuit(terms, 4)
    for x, y in ((0.4, -1.1), (2.0, 0.0)):
        got, want = c.bind({a: x, b: y}).unitary_matrix(), product([("XXYZ", x), ("YXXZ", -x), ("ZZII", y), ("XXYZ", 0.3)], 4)
        k = np.vdot(got, want) / 16
        assert np.abs(want - k * got).max() < 1e-7
    assert r["joined"] == 1 and set(c.parameters) == {a, b}
    assert len(pauli_circuit([("II", 0.4)], 2)[0]) == 0 and gap(pauli_circuit([("II", 0.4)], 2)[0], CircuitIR(2, global_phase=-0.2)) < 1e-12
    assert pauli_circuit([("ZZ" + "I" * 28, 0.2), ("I" * 28 + "XX", 0.1)], 30)[1]["verified"] is None  # too wide to check exactly
    for bad in ([("XQ", 1.0)], [("X", 1.0)], [("XX", math.inf)]):
        with pytest.raises(ValidationError):
            pauli_circuit(bad, 2)
    with pytest.raises(ResourceLimitExceeded):
        pauli_circuit([("Z" * 13, 1.0)], 13, verify=True)


@pytest.mark.parametrize("modes, electrons", [(4, 2), (6, 2)])
def test_the_chemistry_ansatz_gives_the_state_of_its_reference(modes, electrons):
    g = excitation_generators(modes, electrons)
    theta = np.random.default_rng(0).uniform(-0.3, 0.3, len(g))
    reference = ExcitationAnsatz(modes, electrons, g).circuit(theta)
    c, _ = pauli_circuit([(w, 2 * float(t) * v) for (_, words), t in zip(g, theta) for w, v in words.items()], modes)
    full = CircuitIR(modes)
    for q in range(electrons):
        full.x(q)
    for i in c:
        full.append(i.name, i.qubits, i.params)
    short, r = ansatz_compile(full)
    assert abs(np.vdot(reference.statevector(), short.statevector())) == pytest.approx(1, abs=1e-9)
    assert two(short) < 0.45 * two(reference) and r["after"]["two_qubit_gates"] == two(short)


@pytest.mark.parametrize("entangler", ["CNOT", "CZ", "RZZ"])
def test_a_hardware_ansatz_keeps_its_state_for_every_angle(entangler):
    n, ps, c = 5, [], CircuitIR(5)
    for layer in range(3):
        for q in range(n):
            ps += [Parameter(f"y{layer}_{q}"), Parameter(f"z{layer}_{q}")]
            c.append("Rz", [q], [ps[-1]]).append("Ry", [q], [ps[-2]])
        for q in range(n - 1):
            c.append(entangler, [q, q + 1], [0.4] if entangler == "RZZ" else [])
    out, r = ansatz_compile(c)
    assert r["after"]["gates"] <= r["before"]["gates"] - n  # at least the first Rz of every qubit goes
    for seed in range(4):
        x = dict(zip(ps, np.random.default_rng(seed).uniform(-math.pi, math.pi, len(ps)).tolist()))
        small = {p: v for p, v in x.items() if p in out.parameters}
        assert abs(np.vdot(c.bind(x).statevector(), out.bind(small).statevector())) == pytest.approx(1, abs=1e-9)


def test_simplification_from_zero_keeps_the_state():
    saved = 0
    for seed in range(40):
        c = circuit(seed, NAMES if seed % 2 else ["X", "CNOT", "Toffoli", "H", "CRz", "RZZ", "CP", "SWAP", "CZ", "MCX", "T", "Fredkin", "CRy", "iSWAP", "MCZ"], 5, 14)
        d, _ = constant_start(c)
        saved += len(c) - len(d)
        assert abs(np.vdot(c.statevector(), d.statevector())) == pytest.approx(1, abs=1e-9)
    assert saved > 100
    c = CircuitIR(2, 1).x(0)
    c.measure(0, 0)
    c.append("X", [1], condition=(0, 1)).cx(1, 0)
    assert equivalent_from_zero(c, constant_start(c)[0])


def equivalent_from_zero(a, b):
    """Same states and probabilities from |00> for every measurement result."""
    from sansqrit.board_a30 import _state
    start = np.zeros((1 << a.n_qubits, 1), complex)
    start[0] = 1
    x, y = _state(a, start), _state(b, start)
    return x.keys() == y.keys() and all(np.abs(x[k] - y[k]).max() < 1e-12 for k in x)


# ------------------------------------------------------------------ sparse states and trains
def blocks(count, width):
    c, steps = CircuitIR(count * width), []
    for b in range(count):
        q = [b * width + k for k in range(width)]
        steps.append([*(("H", [x]) for x in q), ("MCZ", q), ("T", [q[0]]), ("Tdg", [q[0]]), ("MCZ", q), *(("H", [x]) for x in q), ("X", [q[0]])])
    for k in range(len(steps[0])):
        for s in steps:
            c.append(*s[k])
    return c


def test_the_order_for_sparse_states_needs_far_fewer_amplitudes():
    c = blocks(3, 4)
    p, _ = pack_support(c)
    a, ra = sparse_run(c)
    b, rb = sparse_run(p)
    assert ra["peak"] == 4096 and rb["peak"] == 16 and rb["work"] < ra["work"] / 50
    assert max(abs(a.get(k, 0) - b.get(k, 0)) for k in {*a, *b}) < 1e-12
    for seed in range(20):
        c = circuit(seed, NAMES, 5, 12)
        assert gap(c, pack_support(c)[0]) < 1e-10
        v, _ = sparse_run(c)
        w = np.zeros(32, complex)
        w[list(v)] = list(v.values())
        assert np.abs(w - c.statevector()).max() < 1e-10
    m = CircuitIR(2, 2).h(0)
    m.measure(0, 0)
    m.append("X", [1], condition=(0, 1)).h(0)
    m.measure(0, 1)
    assert equivalent_instrument(m, pack_support(m)[0])
    with pytest.raises(ResourceLimitExceeded):
        sparse_run(blocks(3, 4), max_support=100)


def test_the_order_of_the_line_keeps_the_bonds_small():
    n = 12
    c = CircuitIR(n)
    for k in range(n // 2):
        c.h(k).append("Rz", [k], [0.1 + k]).cx(k, k + n // 2).append("Ry", [k + n // 2], [0.3 * k + 0.2])
    train, order, r = train_in_order(c)
    assert r["max_bond"] == 2 and Train.from_circuit(c, max_bond=64, exact=True).report()["max_bond"] == 64
    v = c.statevector()
    for k in np.random.default_rng(0).integers(1 << n, size=60).tolist():
        assert abs(train.entry(sum(((k >> order[j]) & 1) << j for j in range(n))) - v[k]) < 1e-12
    _, cost = line_order(c)
    assert cost["cost"] < cost["cost_as_written"]
    with pytest.raises(ValidationError):
        train_in_order(c, [0] * n)
    with pytest.raises((UnboundParameterError, ValidationError)):
        sparse_run(CircuitIR(1).append("Rx", [0], [Parameter("a")]))


def test_the_comparison_with_the_general_compiler_is_measured():
    w = structured_workloads()
    rows = {(r["circuit"], r["form"]): r for r in structure_study({k: w[k] for k in ("5 adders of 3 bits", "chain of 16, 2 layers")})}
    assert all(r["overlap"] == pytest.approx(1, abs=1e-9) for r in rows.values())
    adders, chain = ({f: rows[c, f] for f in ("as written", "general compiler", "structure")} for c in ("5 adders of 3 bits", "chain of 16, 2 layers"))
    assert adders["general compiler"]["peak_amplitudes"] == 32768 and adders["structure"]["peak_amplitudes"] == 8
    assert chain["structure"]["bond"] == 4 and (chain["general compiler"]["bond"] or 999) >= 128
    assert adders["structure"]["work"] < adders["general compiler"]["work"] / 1000
    # the adders really add: block b holds b + 1 and gets 2 b + 1 more, modulo 8
    state, _ = sparse_run(pack_support(w["5 adders of 3 bits"])[0])
    best = max(state, key=lambda k: abs(state[k]))
    assert abs(state[best]) == pytest.approx(1, abs=1e-9) and [best >> 3 * b & 7 for b in range(5)] == [(3 * b + 2) % 8 for b in range(5)]
