from contextlib import closing
import unittest,tempfile,sqlite3
import numpy as np
from sansqrit.compiler import decompile,compile_circuit
from sansqrit.compiler_a12 import parse_legacy_sq,lower_definitions,linear_map
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.simulator import equivalent
from sansqrit.emulator import Emulator
from sansqrit.backend_a12 import ExperimentStore
from sansqrit.matrix_engine import MatrixEngine,SparseMatrix
from sansqrit.matrix_a12 import matrix_chain_plan,multiply_chain
from sansqrit.business_a12 import grouped_split,pareto_exact,scenario_exact,repair_override,business_kpi,readiness
from sansqrit.problem.ir import ProblemIR
from sansqrit.errors import SansqritError
from sansqrit.industry_a12 import synthetic_cases

class Alpha12(unittest.TestCase):
    def test_legacy_ghz(self):
        s='''simulate(4, engine="sparse") {
            q=quantum_register(4)
            H(q[0])
            for i in range(3) {
                CNOT(q[i],q[i+1])
            }
        }'''
        c=decompile(s);ref=CircuitIR(4).h(0).cx(0,1).cx(1,2).cx(2,3)
        self.assertTrue(equivalent(c,ref,up_to_global_phase=False))
        self.assertEqual(set(Emulator().run(c,shots=100,seed=3).counts),{"0000","1111"})
    def test_dynamic_legacy(self):
        s='''simulate(2) {
            q=quantum_register(2)
            c=classical_register(1)
            H(q[0])
            measure(q[0],c[0])
            if c[0] == 1 {
                X(q[1])
            } else {
                Z(q[1])
            }
        }'''
        c=decompile(s);self.assertEqual([i.condition for i in c][-2:],[(0,1),(0,0)])
        self.assertEqual(compile_circuit(c,verify=True).verification,"exact_instrument")
    def test_reject_host(self):
        for body in ['__import__("os")','q=quantum_register(1)\nprint(q)','for i in range(10000000) {\nX(0)\n}']:
            with self.assertRaises(SansqritError):parse_legacy_sq('simulate(1) {\n'+body+'\n}')
    def test_linear(self):
        rng=np.random.default_rng(42)
        for _ in range(20):
            c=CircuitIR(4)
            for i in range(30):
                a,b=map(int,rng.choice(4,2,replace=False));c.cx(a,b)
            r=compile_circuit(c,optimize=False,linear_reversible=True,verify=True).circuit
            self.assertEqual(linear_map(4,c),linear_map(4,r))
            self.assertLessEqual(len(r),len(c))
    def test_composites(self):
        defs={"bell":{"wires":2,"steps":[{"gate":"H","wires":[0]},{"gate":"CNOT","wires":[0,1]}]},"pair":{"wires":4,"steps":[{"gate":"bell","wires":[1,3]},{"gate":"bell","wires":[0,2]}]}}
        c=lower_definitions(defs,"pair");self.assertEqual(len(c),4)
        defs["bell"]["steps"].append({"gate":"pair","wires":[0,1]})
        with self.assertRaises(SansqritError):lower_definitions(defs,"pair")
    def test_backend_and_replay(self):
        c=CircuitIR(2).h(0).cx(0,1);e=Emulator()
        with self.assertRaises(SansqritError):e.preflight(c,backend="product")
        self.assertEqual(e.preflight(c,backend="dense")["dense_scratch_estimate_bytes"],256)
        with tempfile.TemporaryDirectory() as d:
            s=ExperimentStore(d+"/r.sqlite");key=s.record(e,c,shots=40,seed=2)
            self.assertTrue(s.replay(key)["matches"])
            with closing(sqlite3.connect(s.path)) as db, db:db.execute("update experiments set payload='{}'")
            with self.assertRaises(SansqritError):s.load(key)
    def test_selected(self):
        rng=np.random.default_rng(5);a=rng.integers(-3,4,(4,3));b=rng.integers(-3,4,(3,6))
        x,y=map(SparseMatrix.from_dense,(a,b));p=MatrixEngine().selected_plan(x,y,[(0,0),(3,5)])
        for pos,val in p.evaluate(x,y).items():self.assertEqual(val,(a@b)[pos])
        huge=1<<500
        p=MatrixEngine().selected_plan(SparseMatrix.from_entries((huge,huge),{(huge-1,9):2} ),SparseMatrix.from_entries((huge,huge),{(9,huge-1):3}),[(huge-1,huge-1),(0,0)])
        self.assertEqual(list(p.evaluate(SparseMatrix.from_entries((huge,huge),{(huge-1,9):4}),SparseMatrix.from_entries((huge,huge),{(9,huge-1):5})).values()),[20,0])
    def test_chain(self):
        a=np.arange(60).reshape(3,20);b=np.arange(40).reshape(20,2);c=np.arange(100).reshape(2,50)
        p=matrix_chain_plan([a.shape,b.shape,c.shape]);self.assertEqual(p["cost"],420)
        r,rep=multiply_chain(map(SparseMatrix.from_dense,[a,b,c]))
        np.testing.assert_allclose(r.to_dense(),a@b@c)
    def test_split(self):
        rows=[{"x":1,"g":"a"},{"x":2,"g":"a"},{"x":2,"g":"b"},{"x":3,"g":"b"},{"x":4,"g":"c"},{"x":5,"g":"d"}]
        r=grouped_split(rows,feature_keys=["x"],group_key="g",seed=1)
        self.assertEqual(r["exact_duplicate_overlap"],0)
        self.assertTrue(set(range(4))<=set(r["train"]) or set(range(4))<=set(r["test"]))
    def test_optimization(self):
        p=ProblemIR(sense="max")
        for k in "ab":p.add_variable(k,vtype="binary")
        p.add_constraint("capacity",{"a":1,"b":1},"<=",1);p.set_objective({"a":2,"b":1})
        q=ProblemIR.from_dict(p.to_dict());q.set_objective({"a":0,"b":3})
        self.assertEqual(len(pareto_exact(p,[("max",{"a":1}),("max",{"b":1})])["points"]),2)
        self.assertEqual(scenario_exact(p,[p,q])["solution"],{"a":0,"b":1})
        self.assertEqual(repair_override(p,{"a":1,"b":0},{"b":1})["changed_count"],2)
        self.assertEqual(business_kpi(baseline_cost=20,new_cost=10,implementation_cost=5,periods=2)["net_savings"],15)
    def test_industry(self):
        r=synthetic_cases("retail.assortment_optimization",cases=2)
        self.assertEqual(len(r),2);self.assertTrue(all(x["verified"] for x in r))
        self.assertNotEqual(r[0]["input_digest"],r[1]["input_digest"])
    def test_data_connector(self):
        from sansqrit.data_a12 import parse_dimacs_edges,read_connector,connector_manifest
        self.assertEqual(parse_dimacs_edges("c test\np edge 3 2\ne 1 3\ne 2 3")["edges"],[(0,2),(1,2)])
        with self.assertRaises(SansqritError):parse_dimacs_edges("p edge 2 2\ne 1 2\ne 2 1")
        self.assertTrue(any(x["name"]=="csv" and x["implemented_read"] for x in connector_manifest()))
        with tempfile.TemporaryDirectory() as d:
            from pathlib import Path
            p=Path(d)/"x.dimacs";p.write_text("p edge 2 1\ne 1 2")
            self.assertEqual(read_connector("dimacs",p)["vertices"],2)
    def test_generated_replay(self):
        import sansqrit as sq
        import contextlib,io
        inputs={"values":[6,5,4],"weights":[3,2,2],"capacity":4}
        r=sq.run("optimization.knapsack",**inputs)
        code=sq.generate_code("optimization.knapsack",inputs)
        namespace={}
        with contextlib.redirect_stdout(io.StringIO()):exec(compile(code,"generated","exec"),namespace)
        self.assertTrue(namespace["result"].feasible)
        self.assertEqual(namespace["result"].objective,r.objective)
if __name__=="__main__":unittest.main()
