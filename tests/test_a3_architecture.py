"""Regression suite runnable with unittest (no additional dev dependencies)."""
from contextlib import closing
import unittest
import tempfile
import sqlite3
from pathlib import Path
import itertools
import numpy as np
from scipy.sparse import csr_matrix
import sansqrit as sq
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix, MatrixStore, encode_matrix, decode_matrix
from sansqrit.compiler import CompilerTarget, compile_circuit, decompile
from sansqrit.emulator import Emulator
from sansqrit.quantum import CircuitIR, Parameter, StatevectorSimulator, equivalent, ghz_circuit, Sampler
from sansqrit.errors import ResourceLimitExceeded, ValidationError, FeatureNotAvailableError

class MatrixTests(unittest.TestCase):
    def test_random_complex_products(self):
        rng=np.random.default_rng(17);eng=MatrixEngine()
        for _ in range(60):
            a=rng.normal(size=(5,6))+1j*rng.normal(size=(5,6));b=rng.normal(size=(6,4))+1j*rng.normal(size=(6,4))
            a[rng.random(a.shape)<.7]=0;b[rng.random(b.shape)<.7]=0
            sa=SparseMatrix.from_dense(a);sb=SparseMatrix.from_dense(b)
            np.testing.assert_allclose(eng.multiply(sa,sb).to_dense(),a@b,atol=1e-12)

    def test_reuse_and_fresh_values(self):
        eng=MatrixEngine()
        a=SparseMatrix.from_dense([[1,2],[3,4]]);b=SparseMatrix.from_dense([[5,6],[7,8]])
        plan=eng.plan(a,b);self.assertEqual(plan.formulas()[0,0],"A[0,0]*B[0,0] + A[0,1]*B[1,0]")
        self.assertIs(plan,eng.plan(a,b))
        a2=SparseMatrix.from_dense([[2,4],[6,8]])
        np.testing.assert_allclose(eng.multiply(a2,b).to_dense(),2*a.to_dense()@b.to_dense())
        self.assertEqual(eng.stats["plan_hits"],2)
        with self.assertRaises(ValidationError):plan.evaluate(SparseMatrix.from_dense([[1,0],[0,1]]),b)

    def test_500bit_coordinates(self):
        n=1<<500;k=n-1;a=SparseMatrix.from_entries((n,n),{(k,0):2,(0,k):3})
        b=SparseMatrix.from_entries((n,n),{(0,k):5,(k,0):7})
        c=MatrixEngine().multiply(a,b)
        self.assertEqual(c.entries,((0,0,21+0j),(k,k,10+0j)))
        self.assertEqual(decode_matrix(encode_matrix(c)),c)
        with self.assertRaises(ResourceLimitExceeded):c.to_dense()
        with self.assertRaises(ResourceLimitExceeded):c.to_scipy()

    def test_cache_and_bound(self):
        e=MatrixEngine(max_plans=1,max_terms=4,max_blocks=1)
        a=SparseMatrix.from_dense([[1,0],[0,1]])
        e.plan(a,a)
        with self.assertRaises(ResourceLimitExceeded):e.plan(SparseMatrix.from_dense([[1,1],[1,1]]),SparseMatrix.from_dense([[1,1],[1,1]]))
        m=e.block([[1,0],[0,1]])
        with self.assertRaises(ValueError):m[0,0]=2
        self.assertIs(m,e.block([[1,0],[0,1]]))
        e.block([[0,1],[1,0]]); self.assertIsNot(m,e.block([[1,0],[0,1]]))

    def test_recipe_parameter_binding(self):
        e=MatrixEngine()
        for t in (.1,.7,1.3):
            m=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
            vals=e.apply_sparse({0:1},m,[0])
            np.testing.assert_allclose([vals[0],vals[1]],m[:,0])
        self.assertEqual(e.stats["recipe_hits"],2)

    def test_store_dedup_corruption(self):
        a=SparseMatrix.from_dense([[1,2j],[1,0]])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"cas.db";s=MatrixStore(path)
            key=s.put(a);self.assertEqual(key,s.put(a));self.assertEqual(s.stats()["objects"],1)
            self.assertEqual(MatrixStore(path).get(key),a)
            with closing(sqlite3.connect(path)) as c, c:c.execute("UPDATE matrices SET payload=?",(b"invalid",))
            with self.assertRaises(ValidationError):s.get(key)

    def test_scipy_roundtrip(self):
        a=SparseMatrix.from_scipy(csr_matrix([[0,1j],[2,0]]))
        for f in ("coo","csr","csc"):
            np.testing.assert_allclose(a.to_scipy(f).toarray(),a.to_dense())

    def test_batch(self):
        e=MatrixEngine();a=SparseMatrix.from_dense([[1,2],[3,4]])
        res=list(e.multiply_batch([(a,a),(a,a)]))
        self.assertEqual(res[0],res[1]);self.assertEqual(e.stats["plan_hits"],1)

class CompilerTests(unittest.TestCase):
    def test_route_basis_and_verify(self):
        c=CircuitIR(4).h(0).cx(0,3).cz(3,1).swap(2,0)
        target=CompilerTarget(((0,1),(1,2),(2,3)),frozenset({"H","CNOT"}))
        result=compile_circuit(c,target=target,verify=True)
        self.assertEqual(result.verification,"exact_unitary")
        self.assertTrue(all(len(i.qubits)==1 or abs(i.qubits[0]-i.qubits[1])==1 for i in result.circuit))
        self.assertTrue(all(i.name in target.basis for i in result.circuit))
        self.assertTrue(equivalent(c,result.circuit,up_to_global_phase=False))

    def test_cancel_fusion_pqc(self):
        p=Parameter("theta");c=CircuitIR(2).h(0).h(0).ry(p,1).ry(.3,1).rz(.7,1)
        r=compile_circuit(c,bindings={"theta":.23},fuse=True,verify=True)
        self.assertEqual(len(r.circuit),1)
        self.assertEqual(r.circuit.instructions[0].name,"unitary")
        self.assertTrue(equivalent(c.bind({"theta":.23}),r.circuit,up_to_global_phase=False))
        with self.assertRaises(ValidationError):r.export("qasm3")

    def test_roundtrip_formats(self):
        c=CircuitIR(3).h(2).cx(2,0).rz(.25,1)
        for fmt in ("sqir","qasm2","qasm3"):
            r=compile_circuit(c)
            self.assertTrue(equivalent(c,decompile(r.export(fmt)),up_to_global_phase=False))

    def test_unsupported_and_disconnected(self):
        c=CircuitIR(3).cx(0,2)
        with self.assertRaises(ValidationError):compile_circuit(c,target=CompilerTarget(((0,1),)))
        with self.assertRaises(FeatureNotAvailableError):compile_circuit(c,target=CompilerTarget(basis=frozenset({"H"})))

    def test_dynamic_route(self):
        c=CircuitIR(3,2).x(0).measure(0,0).cx(0,2,condition=(0,1)).measure(2,1)
        out=compile_circuit(c,target=CompilerTarget(((0,1),(1,2)))).circuit
        self.assertEqual(Emulator().run(out,shots=12,seed=5).counts,{"11":12})

class EmulatorTests(unittest.TestCase):
    def test_differential(self):
        rng=np.random.default_rng(42);emu=Emulator();ref=StatevectorSimulator()
        for j in range(36):
            c=CircuitIR(5)
            for _ in range(15):
                a,b=map(int,rng.choice(5,2,replace=False))
                [lambda:c.rx(float(rng.normal()),a),lambda:c.ry(float(rng.normal()),a),lambda:c.h(a),lambda:c.cx(a,b),lambda:c.rzz(float(rng.normal()),a,b),lambda:c.swap(a,b)][int(rng.integers(6))]()
            c.global_phase=.12
            expected=ref.statevector(c)
            for backend in ("sparse","dense"):
                v,_=emu.state(c,backend=backend)
                if isinstance(v,dict):v=np.array([v.get(i,0) for i in range(32)])
                np.testing.assert_allclose(v,expected,atol=1e-10)

    def test_500_ghz(self):
        c=ghz_circuit(500);r=Emulator().run(c,backend="sparse",shots=12,seed=6,return_amplitudes=True)
        self.assertEqual(set(r.amplitudes),{0,(1<<500)-1});self.assertEqual(sum(r.counts.values()),12)
        self.assertTrue(set(r.counts)<={"0"*500,"1"*500})
        self.assertEqual(r.metadata["support"],2)
        with self.assertRaises(ResourceLimitExceeded):Emulator().run(c,backend="dense",shots=1)

    def test_500_multi_control(self):
        c=CircuitIR(500)
        for q in range(499):c.x(q)
        c.mcx(list(range(499)),499)
        r=Emulator().run(c,shots=2,seed=1)
        self.assertEqual(r.counts,{"1"*500:2})

    def test_auto_fallback_and_refusal(self):
        c=CircuitIR(8)
        for q in range(8):c.h(q)
        self.assertEqual(Emulator(max_support=8).run(c,shots=5).backend,"matrix-dense")
        with self.assertRaises(ResourceLimitExceeded):Emulator(max_support=8).run(c,shots=5,backend="sparse")

    def test_dynamic_reset(self):
        c=CircuitIR(2).x(0).reset(0).x(1)
        self.assertEqual(Emulator().run(c,shots=5).counts,{"10":5})
        c2=CircuitIR(2,2).x(0).measure(0,0).reset(0).measure(0,1)
        self.assertEqual(Emulator().run(c2,shots=6).counts,{"01":6})
        with self.assertRaises(ValidationError):StatevectorSimulator().statevector(c2)

    def test_mps_stabilizer(self):
        c=ghz_circuit(6)
        for backend in ("mps","stabilizer"):
            r=Emulator().run(c,backend=backend,shots=10,seed=2)
            self.assertTrue(set(r.counts)<={"0"*6,"1"*6}); self.assertEqual(r.exact,backend=="stabilizer")

    def test_sampler_and_legacy_gate_cache(self):
        r=Sampler("matrix",seed=3).run(CircuitIR(1).x(0),shots=3)
        self.assertEqual(r.counts,[{"1":3}])
        g=sq.QuantumEngine.create(2);g.Rx(0,.2);g.CRx(0,1,.7)
        c=CircuitIR(2).rx(.2,0).crx(.7,0,1)
        expected=StatevectorSimulator().statevector(c)
        np.testing.assert_allclose([g.amplitudes().get(i,0) for i in range(4)],expected)
    def test_measure_mapping(self):
        c=CircuitIR(3,2).x(2).measure(2,0).measure(1,1)
        for b in ("sparse","dense","mps","stabilizer"):
            self.assertEqual(Emulator().run(c,backend=b,shots=3).counts,{"01":3})

class WorkflowTests(unittest.TestCase):
    def test_data_and_qml(self):
        batches=list(sq.iter_batches(iter([{"v":6,"w":3},{"v":5,"w":2},{"v":4,"w":2}]),batch_size=2))
        self.assertEqual([len(b.rows) for b in batches],[2,1])
        r=sq.run_pipeline("optimization.knapsack",batches[0],mapper=lambda rows:{"values":[a["v"] for a in rows],"weights":[a["w"] for a in rows],"capacity":3})
        self.assertEqual(r.result.objective,6)
        self.assertEqual(r.snapshot,batches[0].snapshot)
        q=sq.kernel_experiment([[0],[1],[2],[3],[4],[5]],[0,0,0,1,1,1],seed=4)
        self.assertEqual(set(q.train_indices)&set(q.test_indices),set())
        self.assertEqual(sum(map(sum,q.quantum_confusion)),len(q.test_indices))
        self.assertEqual(q.metadata["hardware"],"classical simulator")

if __name__=="__main__":unittest.main()
