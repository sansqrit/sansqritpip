from contextlib import closing
import unittest,tempfile,json,sqlite3
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from sansqrit.errors import SansqritError,ValidationError,ResourceLimitExceeded
from sansqrit.matrix_a16 import BlockStore,LocalFormula,structured_apply,formula_registry,load_formula_registry
from sansqrit.matrix_engine import MatrixEngine,SparseMatrix
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter
from sansqrit.quantum.simulator import equivalent,apply_matrix
from sansqrit.quantum.observables import PauliSum
from sansqrit.compiler_a16 import lower_program,placed_compile,pipeline,dependency_artifacts,diagram
from sansqrit.security_a16 import run_restricted,ApprovedExtensions
from sansqrit.science_a16 import lindblad_piecewise,verified_trotter,gradient_report,plateau_experiment,gaussian_number_conserving
from sansqrit.business_a16 import verified_scenarios,exact_frontier
from sansqrit.problem.ir import ProblemIR,BINARY

class MatrixTests(unittest.TestCase):
    def test_store_dedup_and_engine(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"blocks.db";a=np.array([[0,1],[1,0]],complex)
            s=BlockStore(p,max_entries=2);key,out=s.intern(a)
            self.assertFalse(out.flags.writeable);self.assertEqual(s.intern(a)[0],key)
            s2=BlockStore(p,max_entries=2);self.assertEqual(s2.get(key).tobytes(),a.tobytes())
            engine=MatrixEngine(block_store=s2)
            np.testing.assert_array_equal(engine.block(a),a);self.assertGreaterEqual(s2.hits,2)
            self.assertEqual(s2.stats()["entries"],1)
            b=a.copy();b.real[0,0]=-0.;self.assertNotEqual(key,s2.intern(b)[0])
            s2.intern(np.eye(2));self.assertEqual(s2.stats()["entries"],2)
            self.assertEqual(s2.evictions,1)
    def test_integrity_and_cap(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"blocks.db";s=BlockStore(p,max_block_entries=4);k,_=s.intern(np.eye(2))
            with closing(sqlite3.connect(p)) as db, db:db.execute("UPDATE sq_blocks_v1 SET raw=zeroblob(500000)")
            with self.assertRaises(ValidationError):s.get(k)
            with self.assertRaises(ResourceLimitExceeded):s.intern(np.eye(3))
    def test_widths_1_to_8(self):
        rng=np.random.default_rng(22)
        for n in range(1,9):
            d=1<<n;m=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d));m[abs(m)<.5]=0
            state=rng.normal(size=d)+1j*rng.normal(size=d);wires=list(range(n))[::-1]
            f=LocalFormula.prepare(n,wires,m)
            output=f.evaluate(dict(enumerate(state)),m)
            np.testing.assert_allclose([output.get(i,0) for i in range(d)],m@state,atol=1e-10)
            output=f.evaluate(dict(enumerate(state)),2*m)
            np.testing.assert_allclose([output.get(i,0) for i in range(d)],2*m@state,atol=1e-10)
    def test_noncontiguous_500(self):
        a=1<<499;b=1<<211;s={a:1j}
        self.assertEqual(structured_apply(500,s,kind="identity"),s)
        self.assertEqual(structured_apply(500,s,kind="flip",wires=[211],controls=[499]),{a|b:1j})
        self.assertEqual(structured_apply(500,{a|b:1j},kind="phase",wires=[211],controls=[499],phase=-1),{a|b:-1j})
        f=LocalFormula.prepare(500,[499,211],np.eye(4));self.assertEqual(f.evaluate(s,np.eye(4)),s)
        with self.assertRaises(ValidationError):f.evaluate(s,np.ones((4,4)))
        with self.assertRaises(ResourceLimitExceeded):LocalFormula.prepare(500,[211],np.ones((2,2))).evaluate({0:1},np.ones((2,2)),max_support=1)
    def test_interference_and_all_four_formulas(self):
        H=np.array([[1,1],[1,-1]])/np.sqrt(2);f=LocalFormula.prepare(500,[499],H)
        s=f.evaluate({0:1},H);out=f.evaluate(s,H)
        self.assertAlmostEqual(out[0].real,1);self.assertNotIn(1<<499,out)
        a=np.array([[2,3],[5,7]]);b=np.array([[11,13],[17,19]])
        eng=MatrixEngine();x=SparseMatrix.from_dense(a);y=SparseMatrix.from_dense(b)
        p=eng.plan(x,y);self.assertEqual(len(p.formulas()),4)
        np.testing.assert_array_equal(p.evaluate(x,y).to_dense(),[[73,83],[174,198]])
    def test_registry(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"registry";p.write_text(json.dumps(formula_registry()))
            self.assertEqual(len(load_formula_registry(p)["records"]),500)
            v=formula_registry();v["records"][499]["dimension"]="7";p.write_text(json.dumps(v))
            with self.assertRaises(ValidationError):load_formula_registry(p)
    def test_emulator_structured(self):
        from sansqrit.emulator import Emulator
        c=CircuitIR(500);c.x(2);c.x(499);c.mcx([2,499],200);c.mcz([2,499,200])
        out,_=Emulator().state(c,backend="sparse")
        self.assertEqual(out,{(1<<2)|(1<<499)|(1<<200):-1+0j})

    def test_precision_namespace(self):
        from sansqrit.matrix_a16 import PrecisionProducts
        A=np.array([[.1,.2],[.3,.4]]);B=A.T
        cache=PrecisionProducts()
        exact=cache.multiply(A,B)
        approximate=cache.multiply(A,B,precision="complex64",absolute_tolerance=1e-5)
        self.assertFalse(approximate["cache_hit"])
        self.assertTrue(cache.multiply(A,B)["cache_hit"])
        self.assertTrue(cache.multiply(A,B,precision="complex64",absolute_tolerance=1e-5)["cache_hit"])
        with self.assertRaises(ValidationError):cache.multiply(A,B,precision="complex64",absolute_tolerance=0)
        np.testing.assert_array_equal(exact["matrix"],A.astype(complex)@B.astype(complex))
    def test_execution_admission(self):
        e=MatrixEngine();a=SparseMatrix.from_entries((1<<500,1<<500),{(2,3):2});b=SparseMatrix.from_entries(a.shape,{(3,4):5})
        p=e.execution_plan(a,b);self.assertFalse(p["candidates"]["csr"]["eligible"]);self.assertEqual(p["selected"],"formula")
        self.assertEqual(e.multiply(a,b).entries,((2,4,10+0j),))
        self.assertIsNone(e.execution_plan(a,b,max_bytes=1)["selected"])
    def test_codec_guard(self):
        import hashlib,struct
        from sansqrit.matrix_codec import encode_matrix,decode_matrix
        m=SparseMatrix.from_entries((1<<500,1<<500),{(0,0):complex(2,-0.),(1<<499,2):3j})
        raw=encode_matrix(m);n=decode_matrix(raw);self.assertEqual(m,n)
        with self.assertRaises(SansqritError):decode_matrix(raw[:-1])
        with self.assertRaises(ResourceLimitExceeded):decode_matrix(raw,max_entries=1)
        # Digest recomputed over malformed metadata; still reject structurally
        meta=json.dumps({"version":True,"shape":["1","1"],"nnz":0,"dictionary":0,"id_width":16}).encode()
        bad=b"SMX5"+struct.pack(">I",len(meta))+meta+b""
        with self.assertRaises(ValidationError):decode_matrix(hashlib.sha256(bad).digest()+bad)

class CompilerTests(unittest.TestCase):
    def defs(self):return {"turn":{"wires":2,"parameters":["a"],"steps":[{"gate":"CRx","wires":[0,1],"params":["a/2"]}]},
     "sub":{"wires":3,"parameters":["theta"],"steps":[{"gate":"Toffoli","wires":[0,1,2]},{"gate":"turn","wires":[2,0],"params":["2*theta"],"repeat":2}]},
     "main":{"wires":3,"parameters":["p"],"steps":[{"gate":"sub","wires":[1,2,0],"params":["p"]},{"gate":"sub","wires":[1,2,0],"params":["p"],"inverse":True}]}}
    def test_nested_symbolic_inverse(self):
        t=Parameter("external");r=lower_program(self.defs(),"main",arguments=[t]);c=r["circuit"]
        self.assertEqual(c.parameters,[t]);self.assertEqual(len(r["lineage"]),6)
        for v in (.1,.9,-.7):self.assertTrue(equivalent(c.bind([v]),CircuitIR(3),up_to_global_phase=False))
        r=lower_program(self.defs(),"sub",arguments=[t]);ref=CircuitIR(3).ccx(0,1,2).crx(.7,2,0).crx(.7,2,0)
        self.assertTrue(equivalent(r["circuit"].bind([.7]),ref,up_to_global_phase=False))
    def test_limits_cycle_collision(self):
        d=self.defs();d["turn"]["steps"][0]["gate"]="turn"
        with self.assertRaises(ValidationError):lower_program(d,"main",arguments=[.1])
        with self.assertRaises(ResourceLimitExceeded):lower_program(self.defs(),"main",arguments=[.1],max_operations=3)
        d=self.defs();d["sub"]["parameters"]=["theta","theta"]
        with self.assertRaises(ValidationError):lower_program(d,"sub",arguments=[.1])
    def test_pins_measure(self):
        c=CircuitIR(2,2).h(0).cx(0,1).measure(0,1).measure(1,0)
        r=placed_compile(c,[(0,1),(1,2),(2,3)],4,pinned={0:2},reserved=[3],verify=True)
        self.assertEqual(r["layout"][0],2);self.assertEqual(r["verification"],"exact_instrument")
        self.assertTrue(all(3 not in i.qubits for i in r["circuit"]))
        self.assertEqual([i.clbits for i in r["circuit"] if i.name=="measure"],[(1,),(0,)])
        with self.assertRaises(ValidationError):placed_compile(c,[(0,1)],4,pinned={0:3},reserved=[3])
    def test_pipeline(self):
        c=CircuitIR(2).h(0).h(0).cx(0,1).cx(0,1)
        r=pipeline(c,{"version":1,"passes":["cancel","linear"],"verify":True,"max_operations":100})
        self.assertEqual(len(r["circuit"]),0);self.assertTrue(all(x["verification"] for x in r["trace"]))
        with self.assertRaises(ValidationError):pipeline(c,{"version":1,"passes":["os.system"],"verify":True,"max_operations":100})
    def test_cli_pipeline_and_target_rejection(self):
        import subprocess,sys
        from sansqrit.compiler import compile_circuit,CompilerTarget
        from sansqrit.compiler_passes import validate_target
        c=CircuitIR(2).h(0).h(0).cx(0,1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"src.sqir").write_text(c.to_json());(p/"cfg.json").write_text(json.dumps({"version":1,"passes":["cancel"],"verify":True,"max_operations":100}))
            subprocess.run([sys.executable,"-m","sansqrit.compiler_a16",str(p/"src.sqir"),str(p/"cfg.json"),str(p/"out.sqir"),"--trace",str(p/"trace.json")],check=True,capture_output=True)
            self.assertTrue(equivalent(c,CircuitIR.from_json((p/"out.sqir").read_text())))
            self.assertTrue(json.loads((p/"trace.json").read_text())[0]["verification"])
        with self.assertRaises(ValidationError):validate_target(c,CompilerTarget(basis=frozenset({"X"})))
        with self.assertRaises(ValidationError):validate_target(c,CompilerTarget(coupling=()))
        with self.assertRaises(ValidationError):compile_circuit(c,target=CompilerTarget(coupling=((0,3),)))
        c=CircuitIR(2).crx(.3,0,1)
        r=compile_circuit(c,target=CompilerTarget(basis=frozenset({"H","CNOT","Rz","Ry","Rx","Phase"})),verify=True)
        self.assertEqual(r.verification,"exact_unitary")
    def test_graph_counts(self):
        c=CircuitIR(2,1).h(0).cx(0,1).measure(1,0).x(0,condition=(0,1));r=dependency_artifacts(c)
        self.assertEqual(len(r["graph"]["nodes"]),4);self.assertIn([2,3],r["graph"]["edges"])
        import shutil,subprocess
        if shutil.which("dot"):
            raw=subprocess.run(["dot","-Tsvg"],input=r["dot"].encode(),capture_output=True,check=True).stdout
            self.assertIn(b"<svg",raw)
    def test_diagrams(self):
        import importlib.util
        if not importlib.util.find_spec("matplotlib"):self.skipTest("diagram extra unavailable")
        c=CircuitIR(2,1).h(0).cx(0,1).measure(1,0)
        for fmt,magic in [("svg",b"<?xml"),("png",b"\x89PNG"),("pdf",b"%PDF")]:
            r=diagram(c,fmt);self.assertTrue(r["bytes"].startswith(magic));self.assertEqual(len(r["operations"]),3)

class SecurityTests(unittest.TestCase):
    def test_restricted_and_escape(self):
        r=run_restricted("c = CircuitIR(2)\nc.h(0)\nc.cx(0,1)",shots=64)
        self.assertEqual(sum(r["counts"].values()),64);self.assertTrue(set(r["counts"])<={"00","11"})
        for source in ["import os","c=CircuitIR(1)\nopen('/tmp/escape','w')","c=CircuitIR(1)\nc.__class__()","c=CircuitIR(1)\nimport socket","while True: pass","c=CircuitIR(500)"]:
            with self.subTest(source=source),self.assertRaises(SansqritError):run_restricted(source)
        with self.assertRaises(ResourceLimitExceeded):run_restricted("c=CircuitIR(8)\nc.h(0)",max_work=10)
    def test_signed_install_uninstall(self):
        from sansqrit.enterprise_tools import signed_manifest
        from hashlib import sha256
        artifact=CircuitIR(2).h(0).cx(0,1).to_json().encode();key=b"a"*32
        signed=signed_manifest("bell_custom","1",artifact,key)
        r=ApprovedExtensions({"bell_custom":sha256(artifact).hexdigest()})
        with self.assertRaises(SansqritError):r.install("bell_custom","2",artifact,signed,key)
        with self.assertRaises(SansqritError):r.install("bell_custom","1",artifact+b" ",signed,key)
        r.install("bell_custom","1",artifact,signed,key)
        with self.assertRaises(SansqritError):r.install("bell_custom","1",artifact,signed,key)
        c=CircuitIR(2);r.append(c,"bell_custom",[0,1]);self.assertTrue(equivalent(c,CircuitIR(2).h(0).cx(0,1)))
        r.uninstall("bell_custom");self.assertEqual(r.list(),[])
        with self.assertRaises(SansqritError):r.append(c,"bell_custom",[0,1])

class ScienceTests(unittest.TestCase):
    def test_lindblad(self):
        initial=np.diag([0,1]);gamma=.3;A=np.array([[0,np.sqrt(gamma)],[0,0]])
        r=lindblad_piecewise(initial,[(.7,np.zeros((2,2)),[A]),(.4,np.zeros((2,2)),[A])])
        np.testing.assert_allclose(r["density"],np.diag([1-np.exp(-gamma*1.1),np.exp(-gamma*1.1)]),atol=1e-10)
        H=np.array([[0,1],[1,0]]);U=expm(-.4j*H)
        np.testing.assert_allclose(lindblad_piecewise(initial,[(.4,H,[])])["density"],U@initial@U.conj().T)
    def test_trotter(self):
        r=verified_trotter(PauliSum(1,{"X":.7,"Z":.4}),.8,tolerance=.001)
        self.assertLessEqual(r["error_operator_norm"],.001)
        self.assertLess(r["history"][-1]["error_operator_norm"],r["history"][0]["error_operator_norm"])
    def test_gradient_policy(self):
        p=Parameter("theta");c=CircuitIR(2).ry(2*p,0).cx(0,1).rz(p,1);o=PauliSum(2,{"ZI":1})
        r=gradient_report(c,o,[.3]);self.assertAlmostEqual(r["gradient"][0],-2*np.sin(.6));self.assertEqual(r["method"],"adjoint")
        c=CircuitIR(2).h(0).crx(p,0,1)
        with self.assertRaises(ValidationError):gradient_report(c,o,[.3])
        self.assertEqual(gradient_report(c,o,[.3],method="finite_difference")["method"],"finite_difference")
    def test_plateau(self):
        a=plateau_experiment((2,3),samples=8,depth=1,seed=14);b=plateau_experiment((2,3),samples=8,depth=1,seed=14)
        self.assertEqual([r["gradients"] for r in a["results"]],[r["gradients"] for r in b["results"]])
        self.assertTrue(all(r["variance"]>=0 for r in a["results"]))
    def test_fermion(self):
        from sansqrit.quantum.chemistry import sector_hamiltonian,one_body_terms
        H=np.array([[.2,1,0],[1,.3,.4],[0,.4,.5]])
        U=expm(-.7j*H);r=gaussian_number_conserving(U,[0,1])
        # Sector occupation basis independently generated by chemistry module
        basis,ham=sector_hamiltonian(3,2,one_body_terms(H))
        idx=list(basis).index(3);ref=expm(-.7j*ham)[:,idx]
        np.testing.assert_allclose([r["amplitudes"][i] for i in basis],ref,atol=1e-9)
        np.testing.assert_allclose(sum(r["occupation"]),2)

class BusinessTests(unittest.TestCase):
    def problem(self,c):
        p=ProblemIR("demo",sense="max");p.add_variables(["a","b","c"],vtype=BINARY);p.add_constraint("budget",{"a":1,"b":1,"c":1},"<=",2);p.set_objective(dict(zip(p.names,c)));return p
    def test_scenarios(self):
        r=verified_scenarios([self.problem([4,2,1]),self.problem([1,2,4])],probabilities=[.7,.3])
        for v in r["results"].values():self.assertEqual(v["objective_gap"],0)
    def test_frontier(self):
        r=exact_frontier(self.problem([4,2,1]),{"a":4,"b":2,"c":1})
        self.assertEqual([(x["primary"],x["secondary"]) for x in r["candidates"]],[(6,6),(5,5),(4,4),(3,3),(2,2),(1,1),(0,0)])
    def test_industry_variants(self):
        from sansqrit.industry_a16 import benchmark_variants
        from sansqrit.industry_a10 import fixture_catalog
        name=next(k for k,v in fixture_catalog().items() if v["id"]=="IND-071")
        r=benchmark_variants(name,seeds=(11,21))
        self.assertEqual(r["verified_cases"],2)
        self.assertTrue(all(v["absolute_gap"]<1e-7 for v in r["variants"]))
class ReleaseTests(unittest.TestCase):
    def test_performance_guard(self):
        from sansqrit.release_a16 import performance_gate
        a={"workload_digest":"a","backend":"cpu","timing_boundary":"end_to_end","environment":{"python":"3.12"},"reference_digest":"b","reference_verified":True,"seconds":[1.,1.01,1.02,.99,1.03]}
        self.assertEqual(performance_gate(a,{**a,"seconds":[2.,2.,2.,2.,2.]})["status"],"regression")
        self.assertEqual(performance_gate(a,a)["status"],"pass")
        self.assertEqual(performance_gate(a,{**a,"backend":"gpu"})["status"],"incomparable")
        with self.assertRaises(ValidationError):performance_gate(a,{**a,"reference_verified":False})
    def test_readiness_workbook(self):
        import importlib.util
        from sansqrit.enterprise_tools import readiness
        from sansqrit.business_wizard import create_template,run_workbook,read_template
        self.assertFalse(readiness({"objective":"allocate"})["ready"])
        brief={k:"test" for k in readiness({})["required"]};brief["budget"]=0
        self.assertTrue(readiness(brief)["ready"])
        if not importlib.util.find_spec("openpyxl"):self.skipTest("data extra unavailable")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"request.xlsx"
            create_template("optimization.knapsack",p,example={"values":[6,5,4],"weights":[3,2,2],"capacity":4})
            r=run_workbook(p,dry_run=False);self.assertTrue(r.feasible);self.assertAlmostEqual(r.objective,9)
            import openpyxl
            wb=openpyxl.load_workbook(p);wb["Request"]["B3"]="=1+1";wb.save(p);wb.close()
            with self.assertRaises(ValidationError):read_template(p)
    def test_discover_without_loading(self):
        from sansqrit.enterprise_tools import discover_connectors
        from unittest.mock import patch,Mock
        e=Mock(name="entry");e.name="custom_connector";e.value="does_not_exist:run";e.dist=None
        with patch("importlib.metadata.entry_points",return_value=[e]):
            rows=discover_connectors()
        self.assertTrue(any(r["id"]=="custom_connector" and r["kind"]=="unapproved_entrypoint" for r in rows))
        e.load.assert_not_called()

class ResearchTests(unittest.TestCase):
    def test_dd_order_and_logical_index(self):
        from sansqrit.research_a16 import ordered_dd
        c=CircuitIR(5).h(0).cx(0,4).h(1).cx(1,3).rz(.3,3)
        r=ordered_dd(c);expected=c.statevector()
        np.testing.assert_allclose([r["amplitude"](i) for i in range(32)],expected,atol=1e-10)
        self.assertEqual(r["winner"]["reachable_nodes"],min(c["reachable_nodes"] for c in r["candidates"] if c["status"]=="executed"))
    def test_pauli_propagation_reference(self):
        from sansqrit.compiler_a9 import pauli_propagate
        from sansqrit.quantum.matrices import pauli_string_matrix
        rng=np.random.default_rng(29)
        for _ in range(12):
            c=CircuitIR(3)
            for j in range(8):
                q=int(rng.integers(3))
                if j%2:c.cx(q,(q+1)%3)
                else:c.append(str(rng.choice(["H","S","X","Z"])),[q])
            word="".join(rng.choice(list("IXYZ"),size=3));U=c.unitary_matrix()
            sign,w=pauli_propagate(c,word)
            np.testing.assert_allclose(sign*pauli_string_matrix(w[::-1]),U@pauli_string_matrix(word[::-1])@U.conj().T,atol=1e-10)
    def test_lightcone_and_cut(self):
        from sansqrit.tensor_a8 import lightcone,local_expectation,cut_amplitude
        c=CircuitIR(6).h(0).cx(0,1).h(3).cx(3,4).ry(.2,5)
        p=c.statevector();o=PauliSum.single(6,{0:"Z",1:"Z"})
        self.assertAlmostEqual(local_expectation(c,{0:"Z",1:"Z"}),o.expectation(p))
        self.assertEqual(lightcone(c,[0,1])[0].n_qubits,2)
        for k in (0,3,24,31):
            self.assertAlmostEqual(cut_amplitude(c,[0,3,5],k)["amplitude"],p[k])
    def test_phase_polynomial_and_custom_gates(self):
        from sansqrit.compiler_a8 import phase_optimize
        from sansqrit.compiler_a11 import InstructionRegistry
        from sansqrit.compiler import compile_circuit,CompilerTarget
        for i in range(3):
            c=CircuitIR(2).cx(0,1).rz(.2+i*.1,1).cx(0,1).rz(.4,0)
            self.assertTrue(equivalent(c,phase_optimize(c),up_to_global_phase=False))
        reg=InstructionRegistry()
        for name,c in [("gate_a",CircuitIR(2).h(0).cz(0,1)),("gate_b",CircuitIR(2).rx(.3,1).cx(1,0))]:
            reg.register(name,c);out=CircuitIR(2);reg.append(out,name,[0,1]);self.assertTrue(equivalent(out,c))
        with self.assertRaises(SansqritError):CircuitIR(2).unitary(np.ones((4,4)),[0,1])
        c=CircuitIR(3).ccx(0,1,2)
        r=compile_circuit(c,target=CompilerTarget(basis=frozenset({"H","CNOT","T","Tdg"})),verify=True)
        self.assertEqual(r.verification,"exact_unitary")
if __name__=="__main__":unittest.main()
