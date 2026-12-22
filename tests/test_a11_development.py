from contextlib import closing
import hashlib,json,math,sqlite3,tempfile,unittest
from pathlib import Path
import numpy as np
from sansqrit.quantum import CircuitIR,Parameter
from sansqrit.quantum.circuit_ir import bell_circuit,ghz_circuit,qft_circuit
from sansqrit.compiler import compile_circuit,CompilerTarget,decompile,export_circuit
from sansqrit.compiler_a10 import semantic_check
from sansqrit.compiler_a11 import parse_sq,emit_sq,lint_sq,InstructionRegistry,convert,fixture_report,adapter_manifest,profile_execution
from sansqrit.errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError,SecurityError
from sansqrit.matrix_engine import MatrixEngine,SparseMatrix,FormulaStore
from sansqrit.noise_a11 import NoiseModel,exact_noisy,sample_noisy,calibrate_readout,process_tomography_1q
from sansqrit.quantum.information import kraus_to_choi
from sansqrit.ml_a11 import shot_kernel,classification_comparison
from sansqrit.business_a11 import minimal_conflict,rolling_solve
from sansqrit.problem.ir import ProblemIR
from sansqrit.emulator import Emulator
from sansqrit.matrix_a11 import benchmark_matrix,benchmark_fusion

def fixture_cases():
    t=Parameter("theta")
    return [
        ("bell",bell_circuit(),[]),("ghz",ghz_circuit(3),[]),("qft",qft_circuit(3),[]),
        ("symbolic",CircuitIR(2).rx(t,0).rz(2*t+.4,1).cx(0,1),[{"theta":float(v)} for v in np.random.default_rng(19).uniform(-3,3,6)]),
        ("dynamic",CircuitIR(2,1).h(0).measure(0,0).x(1,condition=(0,1)).reset(0),[]),
        ("custom",CircuitIR(1).unitary(np.array([[0,1j],[-1j,0]]),[0]),[]),
        ("phase",CircuitIR(1,global_phase=.4).h(0),[]),
    ]

class Native(unittest.TestCase):
    def test_golden(self):
        c=parse_sq("let c = CircuitIR(2)\nc.h(0)\nc.cx(0,1)")
        self.assertTrue(semantic_check(c,bell_circuit()))
    def test_binding_method_order(self):
        c=parse_sq("let t = Parameter('theta')\nlet c = CircuitIR(2)\nc.rx(t,0)\nc.cp(t/2,0,1)")
        self.assertTrue(semantic_check(c.bind({"theta":.8}),CircuitIR(2).rx(.8,0).cp(.4,0,1)))
    def test_canonical_sq(self):
        for _,c,bindings in fixture_cases():
            r=parse_sq(emit_sq(c))
            self.assertEqual(c.to_json(sort_keys=True),r.to_json(sort_keys=True))
    def test_duplicate_symbol_names(self):
        a,b=Parameter("x"),Parameter("x")
        c=CircuitIR(1).rx(a,0).rz(b,0);r=parse_sq(emit_sq(c))
        self.assertEqual(r.num_parameters,2)
        self.assertTrue(semantic_check(c.bind([.3,.7]),r.bind([.3,.7])))
    def test_no_host_execution(self):
        for text in ["import os","let c = CircuitIR(1)\nc.append('H',[0])\nopen('bad','w')","let c = CircuitIR(1)\nc.rx(__import__('os').system('echo bad'),0)","let c = CircuitIR(1)\nc.__class__()"]:
            self.assertFalse(lint_sq(text)["valid"])
    def test_source_position(self):
        r=lint_sq("let c = CircuitIR(1)\nc.h(2)")
        self.assertEqual(r["diagnostics"][0]["code"],"SQ-211")
        self.assertEqual(r["diagnostics"][0]["details"]["line"],2)
    def test_budget(self):
        with self.assertRaises(ResourceLimitExceeded):parse_sq("let c = CircuitIR(501)")
        with self.assertRaises(ResourceLimitExceeded):parse_sq("let c = CircuitIR(1)\nc.h(0)\nc.h(0)",max_operations=1)
    def test_legacy_and_target(self):
        from sansqrit.circuit import Circuit
        self.assertTrue(semantic_check(compile_circuit(Circuit(2).H(0).CNOT(0,1),verify=True).circuit,bell_circuit()))
        with self.assertRaises(ValidationError):compile_circuit(bell_circuit(),target="invalid")
        with self.assertRaises(ValidationError):compile_circuit(bell_circuit(),target=CompilerTarget(coupling=((0,8),)))
    def test_format_roundtrip(self):
        c=bell_circuit()
        for fmt in ["sq","sqir","qasm2","qasm3"]:
            self.assertTrue(semantic_check(c,decompile(convert(c,fmt,verify=True))))
        r=fixture_report(fixture_cases(),("sqir","sq","qasm2","qasm3","svg"))
        self.assertEqual(len(r["rows"]),35)
        self.assertEqual(r["counts"].get("failed",0),0,r)
        self.assertGreater(r["counts"].get("unsupported",0),0)
        self.assertGreater(r["counts"].get("skipped",0),0)
    def test_registry(self):
        t=Parameter("t");reg=InstructionRegistry();reg.register("custom",CircuitIR(2).crx(t,0,1))
        dest=CircuitIR(3);reg.append(dest,"custom",[2,0],[.5]);reg.append(dest,"custom",[2,0],[.5],inverse=True)
        self.assertTrue(semantic_check(dest,CircuitIR(3)))
        before=dest.to_json()
        with self.assertRaises(ValidationError):reg.append(dest,"custom",[1],[])
        self.assertEqual(dest.to_json(),before)
        self.assertEqual(reg.manifest()["custom"]["parameters"],1)
    def test_nested_composite(self):
        reg=InstructionRegistry();reg.register("two",CircuitIR(2).cx(0,1))
        tmp=CircuitIR(3);reg.append(tmp,"two",[0,1]);reg.append(tmp,"two",[1,2]);reg.register("chain",tmp)
        c=CircuitIR(3);reg.append(c,"chain",[0,1,2]);self.assertTrue(semantic_check(tmp,c))
        with self.assertRaises(ValidationError):reg.append(c,"chain_unknown",[0],[])
    def test_adapter(self):
        self.assertIn("sq",{r["name"] for r in adapter_manifest()})
        t=Parameter("x")
        with self.assertRaises(FeatureNotAvailableError):convert(CircuitIR(1).rx(t,0),"qasm2")
    def test_bounds(self):
        t=Parameter("t",bounds=(0,1));c=CircuitIR(1).rx(t,0)
        with self.assertRaises(ValidationError):c.bind({"t":2})
    def test_profile(self):
        r,p=profile_execution(bell_circuit(),shots=20)
        self.assertEqual(sum(r.counts.values()),20);self.assertEqual(p["backend_used"],r.backend)
        self.assertEqual(p["fingerprint"],hashlib.sha256(bell_circuit().to_json(sort_keys=True).encode()).hexdigest())
    def test_native_emulator_artifacts(self):
        for name,c,_ in fixture_cases()[:3]+[fixture_cases()[4]]:
            r=compile_circuit(c,verify=True).run(shots=30,seed=4)
            self.assertEqual(sum(r.counts.values()),30)
    def test_signed_extension(self):
        from sansqrit.enterprise_tools import signed_manifest
        from sansqrit.security_a11 import CircuitExtensionPolicy
        raw=CircuitIR(1).x(0).to_json().encode();key=b"x"*32;m=signed_manifest("ext","1",raw,key)
        reg=InstructionRegistry();p=CircuitExtensionPolicy({"ext":hashlib.sha256(raw).hexdigest()})
        with self.assertRaises(SecurityError):p.load("ext",raw+b" ",m,key,reg)
        with self.assertRaises(SecurityError):p.load("ext",raw,m,b"y"*32,reg)
        p.load("ext",raw,m,key,reg)
        dest=CircuitIR(1);reg.append(dest,"ext",[0]);self.assertTrue(semantic_check(dest,CircuitIR(1).x(0)))

class Qasm(unittest.TestCase):
    def test_invalid_declarations(self):
        for src in ["OPENQASM 3.0; qubit[1] q junk;","OPENQASM 3.0; qubit[1] q; qubit[2] q;", "OPENQASM 3.0; qubit[1] q; x q[0]", "OPENQASM 3.0; qubit[1] q; bit[1] c; if(c[8]==1) { x q[0]; }"]:
            with self.assertRaises(ValidationError,msg=src):CircuitIR.from_qasm(src)
    def test_condition_directive_rejected(self):
        for stmt in ["reset q[0];","c[0] = measure q[0];","barrier q[0];"]:
            src="OPENQASM 3.0; qubit[1] q; bit[1] c; if(c[0]==1) { "+stmt+" }"
            with self.assertRaises(ValidationError):CircuitIR.from_qasm(src)
    def test_broadcast_and_control(self):
        for stmt in ["cx q, r;","ctrl(3) @ x q[0],r[0];"]:
            with self.assertRaises(ValidationError):CircuitIR.from_qasm("OPENQASM 3.0; qubit[2] q; qubit[3] r; "+stmt)
    def test_symbolic_dynamic(self):
        for name,c,bindings in fixture_cases()[3:5]:
            other=decompile(export_circuit(c,"qasm3"))
            for b in bindings or [None]:
                self.assertTrue(semantic_check(c if b is None else c.bind(b),other if b is None else other.bind(b)))
    def test_no_phase_loss(self):
        with self.assertRaises(ValidationError):CircuitIR(1,global_phase=.1).to_qasm3()
    def test_invalid_wire_types(self):
        with self.assertRaises(ValidationError):CircuitIR(1).append("H",[.8])
        with self.assertRaises(ValidationError):CircuitIR(1).append("reset",[0],[1.])
        with self.assertRaises(ValidationError):CircuitIR(1,1).append("H",[0],clbits=[0])

class Matrix(unittest.TestCase):
    def test_public_rectangular(self):
        import sansqrit as sq
        a=np.array([[1+1j,2,3],[2,1j,0]]);b=np.array([[2,0],[1,4j],[3,-1]])
        e=sq.MatrixEngine()
        self.assertTrue(np.allclose(e.multiply(SparseMatrix.from_dense(a),SparseMatrix.from_dense(b)).to_dense(),a@b))
    def test_persistent_numeric_rebinding(self):
        with tempfile.TemporaryDirectory() as d:
            store=FormulaStore(Path(d)/"plans.sqlite")
            a=SparseMatrix.from_dense([[1,2],[3,4]])
            e=MatrixEngine(plan_store=store);e.multiply(a,a)
            b=SparseMatrix.from_dense([[2,3],[4,5]])
            fresh=MatrixEngine(plan_store=FormulaStore(store.path));out=fresh.multiply(b,b)
            self.assertEqual(fresh.stats["persistent_hits"],1)
            self.assertTrue(np.allclose(out.to_dense(),b.to_dense()@b.to_dense()))
            with closing(sqlite3.connect(store.path)) as conn, conn:conn.execute("update formula_plans set checksum='bad'")
            with self.assertRaises(ValidationError):MatrixEngine(plan_store=store).multiply(b,b)
    def test_shared_expression(self):
        from sansqrit.matrix_a9 import identity,add
        from sansqrit.matrix_a10 import encode_expression,decode_expression,selected
        e=identity(2)
        for _ in range(40):e=add(e,e)
        raw=encode_expression(e);self.assertEqual(len(json.loads(raw)["nodes"]),41)
        self.assertEqual(selected(decode_expression(raw),[(0,0)])["values"][(0,0)],complex(2**40))
    def test_benchmarks(self):
        r=benchmark_matrix(size=8,repeats=2)
        self.assertEqual(r["cache"]["plan_hits"],2);self.assertTrue(all(x["max_abs_error"]<1e-8 for v in r["samples"].values() for x in v))
        r=benchmark_fusion(CircuitIR(2).h(0).rz(.5,0).rx(.2,0).cx(0,1))
        self.assertTrue(r["verified"])

class Noise(unittest.TestCase):
    def test_damping(self):
        g=.3;k=[np.diag([1,np.sqrt(1-g)]),np.array([[0,np.sqrt(g)],[0,0]])]
        c=CircuitIR(1).x(0);r=exact_noisy(c,NoiseModel(calibration_id="synthetic",gate_channels={"X":k}))
        np.testing.assert_allclose(r["density"],np.diag([g,1-g]),atol=1e-10)
        self.assertEqual(r["calibration"]["calibration_id"],"synthetic")
    def test_dynamic_ideal(self):
        c=fixture_cases()[4][1]
        r=exact_noisy(c,NoiseModel(calibration_id="ideal"))
        self.assertAlmostEqual(r["probabilities"]["0"],.5);self.assertAlmostEqual(r["probabilities"]["1"],.5)
        # q0 reset and q1 correlated with measured bit.
        np.testing.assert_allclose(r["density"],np.diag([.5,0,.5,0]),atol=1e-10)
    def test_readout_feedback(self):
        c=CircuitIR(2,1).x(0).measure(0,0).x(1,condition=(0,0))
        r=exact_noisy(c,NoiseModel(calibration_id="flip",readout={0:[[0,1],[1,0]]}))
        self.assertEqual(r["probabilities"],{"0":1.})
        self.assertAlmostEqual(r["density"][3,3],1)
    def test_readout_calibration(self):
        a=np.array([[.9,.2],[.1,.8]])
        model=NoiseModel(calibration_id="readout",readout={0:a})
        counts={i:sample_noisy(CircuitIR(1).x(0) if i else CircuitIR(1),model,shots=10000,seed=17+i)["counts"] for i in (0,1)}
        r=calibrate_readout(counts)
        for i,p in enumerate([.1,.2]):
            lo,hi=r["error_intervals"][str(i)];self.assertLessEqual(lo,p);self.assertGreaterEqual(hi,p)
    def test_mitigation(self):
        from sansqrit.quantum.advanced import mitigate_readout
        a=np.array([[.9,.1],[.1,.9]]);f=np.kron(a,a);ideal=np.array([.5,0,0,.5])
        observed=f@ideal;result=mitigate_readout(observed,f)
        self.assertLess(np.linalg.norm(result["probabilities"]-ideal),np.linalg.norm(observed-ideal))
        with self.assertRaises(ValidationError):mitigate_readout([.5,.5],[[.5,.5],[.5,.5]])
    def test_process_tomography(self):
        from sansqrit.quantum.matrices import gate_matrix
        for name in ("H","S","Y"):
            c=CircuitIR(1).append(name,[0]);r=process_tomography_1q(c,NoiseModel(calibration_id="ideal"))
            np.testing.assert_allclose(r["choi"],kraus_to_choi([gate_matrix(name)]),atol=1e-8)
    def test_bell_tomography(self):
        from sansqrit.quantum.advanced import state_tomography
        from sansqrit.quantum.information import fidelity
        r=state_tomography(bell_circuit(),shots=1000,seed=1)
        self.assertGreater(fidelity(r["density"],bell_circuit().statevector()),.95)
        self.assertGreaterEqual(np.linalg.eigvalsh(r["density"]).min(),-1e-8)
    def test_invalid_channel(self):
        with self.assertRaises(ValidationError):NoiseModel(calibration_id="bad",gate_channels={"X":[np.eye(2)*.5]})
        with self.assertRaises(ResourceLimitExceeded):exact_noisy(CircuitIR(7),NoiseModel(calibration_id="ideal"))
    def test_emulator_budget(self):
        e=Emulator(max_shots=10)
        with self.assertRaises(ResourceLimitExceeded):e.run_noisy(CircuitIR(1),NoiseModel(calibration_id="ideal"),shots=11)

class DataBusinessML(unittest.TestCase):
    def test_conflict(self):
        p=ProblemIR();p.add_variable("x",ub=2);p.add_constraint("lower",{"x":1},">=",1);p.add_constraint("upper",{"x":1},"<=",0);p.add_constraint("redundant",{"x":1},"<=",2)
        r=minimal_conflict(p);self.assertTrue(r["irreducible_with_fixed_domains"]);self.assertEqual({x["name"] for x in r["constraints"]},{"lower","upper"})
    def test_frozen(self):
        p=ProblemIR(sense="max");p.add_variables(["a","b"],vtype="binary");p.set_objective({"a":10,"b":5});p.add_constraint("cap",{"a":1,"b":1},"<=",1)
        r=rolling_solve(p,{"a":0,"b":1},frozen=["b"]);self.assertEqual(r["solution"],{"a":0.,"b":1.});self.assertTrue(r["frozen_verified"])
    def test_sql_budget(self):
        from sansqrit.data_flows import sqlite_batches
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"t.db";conn=sqlite3.connect(p);conn.execute("create table t(x)");conn.executemany("insert into t values (?)",[(i,) for i in range(100)]);conn.commit();conn.close()
            self.assertEqual(list(sqlite_batches(p,"select x from t where x=?", (3,))),[[{"x":3}]])
            with self.assertRaises(ResourceLimitExceeded):list(sqlite_batches(p,"select sum(a.x*b.x) from t a,t b",max_vm_steps=1000))
    def test_kernel(self):
        r=shot_kernel([CircuitIR(1),CircuitIR(1).x(0),CircuitIR(1).h(0)],shots=4000,seed=4)
        self.assertEqual(r["circuits"],3);self.assertEqual(r["shots"],12000)
        self.assertEqual(r["kernel"][0,1],0);self.assertAlmostEqual(r["kernel"][0,2],.5,delta=.05)
        self.assertTrue(np.allclose(r["kernel"],r["kernel"].T))
    def test_kernel_preflight(self):
        with self.assertRaises(ResourceLimitExceeded):shot_kernel([CircuitIR(1)]*4,shots=256,max_total_shots=10)
    def test_ml_heldout(self):
        x=np.array([[i/10,(-1)**i] for i in range(30)]);y=np.arange(30)%2
        r=classification_comparison(x,y,shots=32)
        self.assertFalse(set(r["train"])&set(r["test"]));self.assertFalse(set(r["validation"])&set(r["test"]))
        self.assertGreater(r["circuits"],0);self.assertIn("auc",r["quantum"]);self.assertIn("brier",r["classical"])
if __name__=="__main__":unittest.main()

class ExtraEvidence(unittest.TestCase):
    def test_differential_fuzz(self):
        from sansqrit.compiler_a11 import differential_fuzz
        r=differential_fuzz(cases=12);self.assertEqual(r["passed"],12,r)
    def test_batch_inspection(self):
        from sansqrit.matrix_a11 import inspect_plan
        e=MatrixEngine();pairs=[]
        for v in [1,2,3]:
            a=SparseMatrix.from_dense([[v,3],[4,5]])
            pairs.append((a,a))
        for (a,b),out in zip(pairs,e.multiply_batch(pairs)):
            np.testing.assert_allclose(out.to_dense(),a.to_dense()@b.to_dense())
        self.assertEqual(e.stats["plan_hits"],2)
        r=inspect_plan(e,*pairs[0]);self.assertEqual(len(r["terms"]),8);self.assertEqual(len(r["result"]),4)
    def test_compose_rejects_noninjective(self):
        with self.assertRaises(ValidationError):CircuitIR(2).compose(CircuitIR(2).cx(0,1),[0,0])
    def test_noisy_analytic_and_density_reference(self):
        from sansqrit.quantum.advanced import noisy_density
        from sansqrit.quantum.matrices import gate_matrix
        p=.17;ks=[np.sqrt(1-p)*np.eye(2)]+[np.sqrt(p/3)*gate_matrix(n) for n in ("X","Y","Z")]
        c=CircuitIR(1).h(0).x(0)
        a=exact_noisy(c,NoiseModel(calibration_id="reference",gate_channels={"H":ks,"X":ks}))["density"]
        b=noisy_density(c,depolarizing=p)["density"]
        np.testing.assert_allclose(a,b,atol=1e-10)
