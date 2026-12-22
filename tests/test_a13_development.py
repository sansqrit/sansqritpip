from contextlib import closing
import unittest,tempfile,sqlite3
import numpy as np
from sansqrit.matrix_engine import SparseMatrix,MatrixEngine
from sansqrit.matrix_a13 import SelectedFormulaStore,sparse_chain_plan,multiply_sparse_chain
from sansqrit.compiler_a13 import CompileCache,dependency_report
from sansqrit.compiler import CompilerTarget
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter
from sansqrit.errors import SansqritError
from sansqrit.business_a13 import common_decision,epsilon_frontier
from sansqrit.problem.ir import ProblemIR
from sansqrit.industry_a13 import compare_binary
from sansqrit.science_a13 import product_prepare,householder_prepare,shot_allocation
from sansqrit.data_a13 import parse_tsplib,parse_sdf_v2000
class Alpha13(unittest.TestCase):
    def test_selected_store(self):
        with tempfile.TemporaryDirectory() as d:
            s=SelectedFormulaStore(d+"/s.db")
            N=1<<500
            a=SparseMatrix.from_entries((N,N),{(N-1,9):2});b=SparseMatrix.from_entries((N,N),{(9,N-1):3})
            p=s.plan(a,b,[(N-1,N-1),(0,0)])
            self.assertEqual(p.evaluate(a,b)[(N-1,N-1)],6)
            s=SelectedFormulaStore(d+"/s.db");p=s.plan(a,b,[(N-1,N-1),(0,0)])
            self.assertEqual(s.stats["hits"],1)
            aa=SparseMatrix.from_entries((N,N),{(N-1,9):7})
            self.assertEqual(p.evaluate(aa,b)[(N-1,N-1)],21)
            with closing(sqlite3.connect(s.path)) as c, c:c.execute("UPDATE selected_formula SET payload='[]'")
            with self.assertRaises(SansqritError):s.plan(a,b,[(N-1,N-1),(0,0)])
    def test_eviction(self):
        a=SparseMatrix.from_dense(np.eye(3));b=a
        with tempfile.TemporaryDirectory() as d:
            s=SelectedFormulaStore(d+"/s",max_bytes=20)
            s.plan(a,b,[(0,0)]);s.plan(a,b,[(1,1)])
            self.assertEqual(s.stats["evictions"],1)
    def test_chain_reference(self):
        rng=np.random.default_rng(123)
        for _ in range(12):
            factors=[rng.integers(-2,3,(a,b))*(rng.random((a,b))<.3) for a,b in [(4,8),(8,5),(5,3),(3,7)]]
            out,report=multiply_sparse_chain(map(SparseMatrix.from_dense,factors))
            np.testing.assert_allclose(out.to_dense(),factors[0]@factors[1]@factors[2]@factors[3])
            self.assertGreaterEqual(report["output_support_bound"],out.nnz)
    def test_compile_cache(self):
        t=Parameter("a");c=CircuitIR(2).ry(t,0).cx(0,1)
        cache=CompileCache(max_entries=2)
        a=cache.compile(c,bindings={t:.2},verify=True);a.circuit.x(0)
        b=cache.compile(c,bindings={t:.2},verify=True)
        self.assertEqual(cache.hits,1);self.assertNotEqual(len(a.circuit),len(b.circuit))
        q=cache.compile(c,bindings={t:.4},verify=True)
        self.assertNotEqual(b.manifest()["circuit_digest"],q.manifest()["circuit_digest"])
        cache.compile(c,bindings={t:.4},target=CompilerTarget(name="other"))
        self.assertEqual(cache.evictions,1)
    def test_dag(self):
        c=CircuitIR(3,1);c.h(0);c.measure(0,0);c.x(1,condition=(0,1));c.measure(2,0)
        self.assertEqual(dependency_report(c)["parents"],[[],[0],[1],[1,2]])
    def scenarios(self):
        a=ProblemIR("a",sense="max")
        for k in "xy":a.add_variable(k,vtype="binary")
        a.add_constraint("cap",{"x":1,"y":1},"<=",1);a.set_objective({"x":5,"y":3})
        b=ProblemIR.from_dict(a.to_dict());b.set_objective({"x":1,"y":4})
        return a,b
    def test_robust_expected(self):
        a,b=self.scenarios()
        self.assertEqual(common_decision([a,b])["solution"],{"x":0,"y":1})
        self.assertEqual(common_decision([a,b],mode="expected",probabilities=[.9,.1])["solution"],{"x":1,"y":0})
    def test_frontier(self):
        a,_=self.scenarios();r=epsilon_frontier(a,{"x":2,"y":1},[0,1,2])
        self.assertEqual(len(r["candidates"]),3)
    def test_binary(self):
        a,_=self.scenarios();a.add_constraint("rational",{"x":.5,"y":.5},"<=",.5)
        r=compare_binary(a)
        self.assertTrue(r["exact_verified"]);self.assertEqual(r["qubo_objective"],5)
    def test_state(self):
        rng=np.random.default_rng(3)
        for n in range(1,5):
            v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v)
            np.testing.assert_allclose(householder_prepare(v).statevector(),v,atol=1e-10)
        a=np.array([1j,1])/np.sqrt(2);b=np.array([1,-1j])/np.sqrt(2)
        np.testing.assert_allclose(product_prepare([a,b]).statevector(),np.kron(b,a),atol=1e-10)
        self.assertEqual(len(product_prepare([[1,0]]*500)),1000)
    def test_support(self):
        from sansqrit.resource_a13 import support_report
        c=CircuitIR(500).h(0)
        for i in range(499):c.cx(i,i+1)
        self.assertEqual(support_report(c)["support_upper_bound"],2)
        d=CircuitIR(500)
        for i in range(500):d.h(i)
        self.assertEqual(support_report(d)["support_upper_bound"],1<<500)
        from sansqrit.emulator import Emulator
        counts=Emulator().run(d,backend="product",shots=128,seed=2).counts
        self.assertEqual(sum(counts.values()),128)
        self.assertTrue(all(len(k)==500 for k in counts))
        self.assertAlmostEqual(sum(k.count("1")*v for k,v in counts.items())/(128*500),.5,delta=.02)
        small=CircuitIR(6)
        for i in range(4):small.h(i)
        self.assertEqual(np.count_nonzero(small.statevector()),support_report(small)["support_upper_bound"])
        with self.assertRaises(SansqritError):support_report(CircuitIR(2,1).measure(0,0).x(1))
    def test_shots(self):
        r=shot_allocation([1,3],[1,1],100)
        self.assertEqual(sum(r["shots"]),100);self.assertGreater(r["shots"][1],r["shots"][0])
    def test_tsplib(self):
        text="NAME: x\nTYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: FULL_MATRIX\nEDGE_WEIGHT_SECTION\n0 1 2\n1 0 3\n2 3 0\nEOF"
        self.assertEqual(parse_tsplib(text)["distance_matrix"][0],[0,1,2])
        with self.assertRaises(SansqritError):parse_tsplib(text.replace("1 0 3","2 0 3"))
    def test_sdf(self):
        s="H2\n  sample\n\n  2  1  0  0  0  0            999 V2000\n0.0 0.0 0.0 H 0 0 0 0 0 0 0 0 0 0 0 0\n0.0 0.0 0.7 H 0 0 0 0 0 0 0 0 0 0 0 0\n1 2 1 0 0 0 0\nM  END\n$$$$"
        self.assertEqual(parse_sdf_v2000(s)["bonds"][0]["order"],1)
        with self.assertRaises(SansqritError):parse_sdf_v2000(s.replace("M  END","M  CHG  1  1  1\nM  END"))
if __name__=="__main__":unittest.main()
