import unittest,tempfile,threading,dataclasses,math
from pathlib import Path
import numpy as np
from sansqrit.errors import ValidationError,ResourceLimitExceeded
from sansqrit.matrix_a9 import Expr,matrix,identity,diagonal,permutation,kron,adjoint,add,block_diag,materialize
from sansqrit.matrix_a10 import parameter
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.matrix_a18 import NumericSession,rotation_block
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter,sin
from sansqrit.quantum.simulator import StatevectorSimulator
from sansqrit.quantum.observables import PauliSum
from sansqrit.qml_a14 import expectation_gradient,state_jacobian
from sansqrit.compiler_a18 import optimize_phase_regions,verified_gradient_compile,parameter_sweep
from sansqrit.compiler_a15 import PersistentTemplates
from sansqrit.execution_a17 import sample,observe
from sansqrit.emulator import Emulator
from sansqrit.science_a18 import prepare_state,verify_arithmetic,arithmetic,teleport_report

class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.a=parameter("A",(4,4));self.b=parameter("B",(4,4));self.c=parameter("C",(4,4))
        self.fixed=Expr("matmul",(4,4),(self.a,self.b))
        self.root=Expr("matmul",(4,4),(self.fixed,self.c))
        rng=np.random.default_rng(113);self.values={k:rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)) for k in ("A","B","C")}
    def test_intern_and_immutability(self):
        with MatrixEngine().numeric_session() as s:
            x=s.evaluate(self.root,self.values);y=s.evaluate(self.root,{k:v.copy() for k,v in self.values.items()})
            self.assertIs(x["handle"],y["handle"]);self.assertEqual(y["work"],0);self.assertEqual(y["misses"],0)
            self.assertFalse(y["value"].flags.writeable)
            with self.assertRaises(ValueError):y["value"].setflags(write=True)
            np.testing.assert_allclose(s.resolve(x["handle"]),self.values["A"]@self.values["B"]@self.values["C"])
    def test_dependency_invalidation(self):
        with NumericSession() as s:
            a=s.evaluate(self.root,self.values)
            v={**self.values,"C":self.values["C"]+2}
            b=s.evaluate(self.root,v)
            self.assertEqual(b["misses"],2);self.assertGreater(b["hits"],0);self.assertNotEqual(a["handle"].digest,b["handle"].digest)
            np.testing.assert_allclose(b["value"],v["A"]@v["B"]@v["C"])
            self.assertIs(a["handle"],s.evaluate(self.root,self.values)["handle"])
    def test_isolation(self):
        with NumericSession() as a,NumericSession() as b:
            x=a.evaluate(self.root,self.values);y=b.evaluate(self.root,self.values)
            self.assertEqual(y["hits"],0);self.assertIsNot(x["handle"],y["handle"])
            with self.assertRaises(ValidationError):b.resolve(x["handle"])
            with self.assertRaises(ValidationError):a.resolve(dataclasses.replace(x["handle"],_payload=b"0"*x["handle"].nbytes))
        with self.assertRaises(ValidationError):a.evaluate(self.root,self.values)
    def test_authenticated_tenant_cache(self):
        cache=MatrixEngine().tenant_cache(max_tenants=2)
        a=cache.provision("A");b=cache.provision("B")
        x=cache.evaluate("A",a,self.root,self.values)
        with self.assertRaises(ValidationError):cache.evaluate("A",b,self.root,self.values)
        y=cache.evaluate("B",b,self.root,self.values);self.assertEqual(y["hits"],0)
        with self.assertRaises(ValidationError):cache.resolve("B",b,x["handle"])
        cache.revoke("A",a)
        with self.assertRaises(ValidationError):cache.evaluate("A",a,self.root,self.values)
        aa=cache.provision("A");z=cache.evaluate("A",aa,self.root,self.values)
        self.assertEqual(z["hits"],0)
        with self.assertRaises(ValidationError):cache.resolve("A",aa,x["handle"])
    def test_lru(self):
        with NumericSession(policy="lru",max_entries=2,max_bytes=768) as s:
            a=s.evaluate(self.root,self.values)
            self.assertLessEqual(s.stats()["entries"],2);self.assertLessEqual(s.stats()["retained_bytes"],768)
            self.assertGreater(s.stats()["evictions"],0)
            v={**self.values,"C":self.values["C"]+1}
            s.evaluate(self.root,v)
            b=s.evaluate(self.root,self.values)
            self.assertGreater(b["misses"],0);np.testing.assert_allclose(a["value"],b["value"])
    def test_disabled(self):
        with NumericSession(policy="disabled") as s:
            a=s.evaluate(self.root,self.values);b=s.evaluate(self.root,self.values)
            self.assertEqual(a["work"],b["work"]);self.assertEqual(b["hits"],0);self.assertEqual(s.stats()["entries"],0)
    def test_limits(self):
        for opts in ({"max_work":2},{"max_elements":8},{"max_workspace_bytes":300},{"max_nodes":2}):
            with NumericSession(**opts) as s:
                with self.assertRaises(ResourceLimitExceeded):s.evaluate(self.root,self.values)
        with NumericSession() as s:
            event=threading.Event();event.set()
            with self.assertRaises(ResourceLimitExceeded):s.evaluate(self.root,self.values,cancel=event)
            with self.assertRaises(ResourceLimitExceeded):s.evaluate(identity(1<<500))
            with self.assertRaises(ValidationError):s.evaluate(self.root,{**self.values,"bad":1})
            with self.assertRaises(ValidationError):s.evaluate(self.root,{**self.values,"C":np.eye(3)})
            with self.assertRaises(ValidationError):s.evaluate(Expr("matmul",(4,4),(identity(3),identity(4))))
    def test_oversized_entry(self):
        with NumericSession(max_bytes=32) as s:
            r=s.evaluate(matrix(np.eye(8)));self.assertEqual(s.stats()["retained_bytes"],0);self.assertGreater(s.stats()["rejected"],0);np.testing.assert_array_equal(r["value"],np.eye(8))
    def test_all_ops(self):
        a=matrix([[1,2+3j],[4,5]]);b=diagonal([2,3]);p=permutation([1,0])
        e=block_diag(kron(Expr("matmul",(2,2),(a,p)),adjoint(b)),add(a,b))
        with NumericSession() as s:np.testing.assert_allclose(s.evaluate(e)["value"],materialize(e))
    def test_batch(self):
        rows=[{**self.values,"C":self.values["C"]+i} for i in range(5)]
        with NumericSession() as s:
            a=s.evaluate_batch(self.root,rows)
            for v,x in zip(rows,a):np.testing.assert_allclose(x["value"],v["A"]@v["B"]@v["C"])
            with self.assertRaises(ResourceLimitExceeded):s.evaluate_batch(self.root,rows,max_rows=2)
    def test_jvp_all_ops(self):
        a=parameter("x",(2,2));e=block_diag(kron(Expr("matmul",(2,2),(adjoint(a),a)),add(a,identity(2))),a)
        v=np.array([[1+1j,2],[3,4-2j]]);d=np.array([[.4j,.2],[-.1,.7j]])
        with NumericSession() as s:
            r=s.jvp(e,{"x":v},{"x":d})
            plus=s.evaluate(e,{"x":v+1e-6*d})["value"];minus=s.evaluate(e,{"x":v-1e-6*d})["value"]
            np.testing.assert_allclose(r["derivative"],(plus-minus)/2e-6,atol=1e-7)
    def test_rotation_shared_nonlinear(self):
        t=Parameter("theta");a=parameter("r",(2,2));e=Expr("matmul",(2,2),(a,a))
        f=t*t+sin(t)
        with NumericSession() as s:
            for x in (-.7,.1,.9):
                v,d=rotation_block("X",f,{t:x},t);r=s.jvp(e,{"r":v},{"r":d})
                vp,_=rotation_block("X",f,{t:x+1e-6},t);vm,_=rotation_block("X",f,{t:x-1e-6},t)
                np.testing.assert_allclose(r["derivative"],(vp@vp-vm@vm)/2e-6,atol=1e-8)
    def test_pqc_dag(self):
        t=Parameter("theta");u=Parameter("u");c=CircuitIR(2).rx(t*t,0).cx(0,1).ry(sin(t)+u,1).rz(t,0)
        o=PauliSum(2,{"ZI":1,"XX":.3}).to_matrix();e=MatrixEngine();p=e.circuit_expression(c)
        with e.numeric_session() as s:
            for x,y in [(.1,.4),(.7,.4),(.7,.6)]:
                v={t:x,u:y};ref=state_jacobian(c,v);g=expectation_gradient(c,v,o)
                for q in c.parameters:
                    r=p.run(s,v,observable=o,wrt=q)
                    np.testing.assert_allclose(r["state"],ref["state"],atol=1e-10)
                    np.testing.assert_allclose(r["state_derivative"],ref["jacobian"][:,c.parameters.index(q)],atol=1e-10)
                    self.assertAlmostEqual(r["gradient"],g["gradient"][c.parameters.index(q)],places=9)
            r=p.run(s,{t:.7,u:.6});q=p.run(s,{t:.7,u:.6});self.assertIs(r["report"]["handle"],q["report"]["handle"])

class CircuitTests(unittest.TestCase):
    def test_state_preparation(self):
        rng=np.random.default_rng(5)
        for n in range(1,9):
            v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v[::3]=0;v/=np.linalg.norm(v)
            r=prepare_state(v);self.assertGreater(r["fidelity"],1-1e-12);self.assertLess(r["max_amplitude_error"],1e-10)
            self.assertTrue(all(i.name in ("Ry","Rz","CNOT") for i in r["circuit"]))
            self.assertEqual(r["depth"],r["circuit"].depth())
    def test_probabilities(self):
        v=np.array([.1,0.,.3,.6]);r=prepare_state(v,probabilities=True)
        np.testing.assert_allclose(np.abs(StatevectorSimulator().statevector(r["circuit"]))**2,v,atol=1e-12)
        for v in ([.2,.2],[-.1,1.1],[np.nan,0],[.5+.1j,.5-.1j]):
            with self.assertRaises(ValidationError):prepare_state(v,probabilities=True)
        with self.assertRaises(ValidationError):prepare_state([1,1])
    def test_arithmetic(self):
        for op in ("add","subtract","multiply","less_than"):
            for n in (1,2,3,4):
                r=verify_arithmetic(n,op);self.assertTrue(r["ancilla_cleanup_verified"])
                self.assertGreater(r["truth_table_cases"],1)
                self.assertTrue(all(i.name in ("X","CNOT","Toffoli") for i in arithmetic(n,op)["circuit"]))
        with self.assertRaises(ResourceLimitExceeded):arithmetic(5,"less_than",max_gates=2)
    def test_teleportation(self):
        rng=np.random.default_rng(2)
        for _ in range(4):
            v=rng.normal(size=2)+1j*rng.normal(size=2);v/=np.linalg.norm(v);r=teleport_report(v,shots=1024)
            self.assertEqual(r["sampled_fidelity"],1)
            self.assertEqual(len(r["branches"]),4)
            for b in r["branches"]:self.assertAlmostEqual(b["probability"],.25);self.assertGreater(b["fidelity"],1-1e-10)
            for f in r["sampled_branch_frequencies"].values():self.assertAlmostEqual(f,.25,delta=.06)
    def test_phase_random(self):
        rng=np.random.default_rng(4)
        for j in range(16):
            c=CircuitIR(4,global_phase=.31).h(0)
            for k in range(16):
                a,b=map(int,rng.choice(4,2,replace=False))
                if k%3==0:c.cx(a,b)
                else:c.rz(float(rng.normal()),a).rz(float(rng.normal()),a)
            c.h(1);r=optimize_phase_regions(c)
            self.assertTrue(r["verified"]);self.assertLess(max(x["basis_formula_error"] for x in r["regions"]),1e-9)
            np.testing.assert_allclose(c.unitary_matrix(),r["circuit"].unitary_matrix(),atol=1e-9)
    def test_gradient_compile(self):
        t=Parameter("theta");u=Parameter("u")
        c=CircuitIR(2).rx(t*t,0).rx(sin(t),0).cx(0,1).rz(u,1).rz(t,1)
        for v in ({t:.3,u:.2},{t:-.4,u:.6}):
            r=verified_gradient_compile(c,v,PauliSum(2,{"ZI":1,"XX":.5}).to_matrix())
            self.assertEqual(r["after"]["gates"],3);self.assertLess(r["finite_difference_error"],1e-6)
    def test_sweep(self):
        t=Parameter("t");c=CircuitIR(2).ry(t*t,0).cx(0,1)
        rows=[{t:x} for x in (.1,.5,.8)];em=Emulator()
        with tempfile.TemporaryDirectory() as d:
            templates=PersistentTemplates(Path(d)/"templates.db")
            r=em.parameter_sweep(c,rows,shots=512,seed=9,templates=templates)
            for i,z in enumerate(r):
                q=sample(c.bind(rows[i]),shots=512,seed=9+i)
                self.assertEqual(z["index"],i);self.assertEqual(z["result"]["counts"],q["counts"])
            self.assertGreater(templates.stats()["hits"],0)
        o=PauliSum(2,{"ZI":1});r=parameter_sweep(c,rows,shots=None,observable=o)
        for i,z in enumerate(r):self.assertAlmostEqual(z["result"]["value"],observe(c.bind(rows[i]),o)["value"])
        with self.assertRaises(ValidationError):parameter_sweep(c,[{t:.1},{}])
class TensorTests(unittest.TestCase):
    def test_exact_random(self):
        rng=np.random.default_rng(11)
        for n in range(2,7):
            c=CircuitIR(n)
            for q in range(n):c.ry(float(rng.normal()),q).rz(float(rng.normal()),q)
            for q in range(n-1):c.cx(q,q+1)
            c.rx(.3,0)
            psi=StatevectorSimulator(max_qubits=6).statevector(c)
            s=Emulator().tensor_session(c)
            word="Y"+"X"*(n-1);o=PauliSum(n,{word:.4,"Z"*n:.7})
            self.assertAlmostEqual(s.expectation(o)["value"],o.expectation(psi),places=10)
            for a in ({0:1},{n-1:0,0:1},{}):
                truth=sum(abs(v)**2 for i,v in enumerate(psi) if all((i>>q&1)==b for q,b in a.items()))
                self.assertAlmostEqual(s.marginal(a)["value"],truth,places=10)
            r=s.report();self.assertFalse(r["approximation"]);self.assertGreater(r["plan_reuses"],0)
            self.assertLessEqual(r["estimated_work_per_query"],r["candidates"][0]["estimated_work"])
    def test_sample(self):
        c=CircuitIR(3).h(0).cx(0,1).cx(1,2)
        s=Emulator().tensor_session(c)
        r=s.sample(4096,seed=3)
        self.assertEqual(set(r["counts"]),{"000","111"});self.assertEqual(sum(r["counts"].values()),4096)
        self.assertAlmostEqual(r["counts"]["000"]/4096,.5,delta=.04)
    def test_large_structured(self):
        c=CircuitIR(500).x(499).h(0)
        s=Emulator(max_qubits=500).tensor_session(c,max_elements=16,max_live_elements=8192)
        self.assertAlmostEqual(s.marginal({499:1,0:0})["value"],.5)
        self.assertAlmostEqual(s.expectation(PauliSum(500,{"Z"+"I"*498+"X":1}))["value"],-1.)
        self.assertLessEqual(s.report()["peak_elements"],16)
    def test_caps(self):
        from sansqrit.tensor_a18 import TensorSession
        c=CircuitIR(3).h(0).cx(0,1).cx(1,2)
        with self.assertRaises(ResourceLimitExceeded):TensorSession(c,max_elements=2)
        with self.assertRaises(ResourceLimitExceeded):TensorSession(c,max_work=1)
        with self.assertRaises(ValidationError):TensorSession(CircuitIR(1,1).measure(0,0))
        s=TensorSession(c,max_work=10000)
        with self.assertRaises(ValidationError):s.marginal({4:0})
if __name__=="__main__":unittest.main()
