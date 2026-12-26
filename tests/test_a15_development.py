from contextlib import closing
import unittest,tempfile,sqlite3
import numpy as np
from sansqrit.errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from sansqrit.quantum import CircuitIR,Parameter
from sansqrit.quantum.simulator import StatevectorSimulator,equivalent
from sansqrit.matrix_a9 import *
from sansqrit.matrix_a15 import CoordinateQuery
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.compiler import CompilerTarget,compile_circuit
from sansqrit.compiler_a15 import PersistentTemplates,linear_superopt,defer_measurements
from sansqrit.compiler_a7 import equivalent_instrument
from sansqrit.noise_a15 import idle_kraus,timed_density
from sansqrit.quantum.information import apply_channel,partial_trace
from sansqrit.emulator import Emulator
from sansqrit.business_a15 import *
from sansqrit.science_a15 import *
from sansqrit.ml_a15 import NystromQuantum,heldout_nystrom
from sansqrit.tensor_a15 import optimized_amplitude
from sansqrit.release_a15 import artifact_manifest,check_artifacts,dependency_inventory

class A15(unittest.TestCase):
    def test_coordinates(self):
        rng=np.random.default_rng(15)
        a=matrix(rng.normal(size=(3,2))+1j*rng.normal(size=(3,2)))
        b=matrix(rng.normal(size=(2,3)))
        p=permutation([2,0,1]);e=multiply(kron(a,b),kron(adjoint(a),adjoint(b)))
        q=MatrixEngine().coordinate_query()
        for x in (e,adjoint(e),block_diag(e,p),multiply(p,p),multiply(add(diagonal([2,3]),identity(2)),matrix([[1,2],[3,4]])),kron(a,b)):
            pos=[(i,j) for i in range(x.shape[0]) for j in range(x.shape[1])]
            r=q.query(x,pos)
            for coord,v in r["values"].items():self.assertAlmostEqual(v,materialize(x)[coord])
            self.assertEqual(q.query(x,pos)["work"],0)
    def test_500_coordinates(self):
        q=CoordinateQuery()
        for n in range(1,501):
            a=kron(identity(1<<(n-1)),matrix([[0,1],[1,0]]));b=kron(identity(1<<(n-1)),diagonal([1,1j]));e=multiply(a,b)
            pos=[(1,0),(0,1),((1<<n)-2,(1<<n)-1),(0,0)]
            self.assertEqual(q.query(e,pos)["values"],{(1,0):1+0j,(0,1):1j,((1<<n)-2,(1<<n)-1):1j,(0,0):0j})
        a=kron(matrix(np.ones((8,8))),matrix(np.ones((8,8))))
        with self.assertRaises(ResourceLimitExceeded):CoordinateQuery(max_support=8).query(multiply(a,a),[(0,0)])
    def test_rebinding_no_stale(self):
        q=CoordinateQuery()
        for c in (1,2,3):
            a=kron(identity(1<<100),matrix([[1,c],[0,1]]));b=kron(identity(1<<100),matrix([[1,0],[1,1]]))
            self.assertEqual(q.query(multiply(a,b),[(0,0)])["values"][0,0],1+c)
    def test_persistent(self):
        p=Parameter("p",bounds=(-1.,1.));c=CircuitIR(3).rx(p,0).cx(0,2).rz(p*p,2)
        with tempfile.TemporaryDirectory() as d:
            f=d+"/t.db";s=PersistentTemplates(f);target=CompilerTarget(coupling=((0,1),(1,2)))
            r=s.sweep(c,[[.1],[.7]],target=target);self.assertEqual(s.stats()["hits"],1)
            self.assertFalse(equivalent(r[0],r[1]));z=PersistentTemplates(f)
            self.assertTrue(equivalent(z.bind(c,[.5],target=target),c.bind([.5])))
            self.assertEqual(z.stats()["hits"],1)
            z.bind(c,[.2],target=target,tenant="b");self.assertEqual(z.stats()["misses"],1)
            z.bind(c,[.2],target=CompilerTarget());self.assertEqual(z.stats()["misses"],2)
            with self.assertRaises(ValidationError):z.bind(c,[2],target=target)
            with closing(sqlite3.connect(f)) as db, db:db.execute("UPDATE templates SET raw=?",(b"corrupt",))
            with self.assertRaises(ValidationError):z.bind(c,[.5],target=target)
    def test_linear(self):
        rng=np.random.default_rng(12)
        for n in (2,3,4):
            for _ in range(8):
                c=CircuitIR(n)
                for _ in range(15):
                    a,b=map(int,rng.choice(n,2,replace=False));c.cx(a,b)
                r=linear_superopt(c);self.assertTrue(r["reference_verified"]);self.assertLessEqual(len(r["circuit"]),len(c))
        r=linear_superopt(CircuitIR(3).cx(0,1).cx(1,2).cx(0,1).cx(1,2));self.assertEqual(len(r["circuit"]),1)
    def test_defer(self):
        for bit in (0,1):
            c=CircuitIR(3,2).h(0).measure(0,0).x(1,condition=(0,bit)).append("Ry",[2],[.37],condition=(0,bit)).measure(2,1)
            r=defer_measurements(c);self.assertTrue(equivalent_instrument(c,r["circuit"]))
        with self.assertRaises(FeatureNotAvailableError):defer_measurements(CircuitIR(1,1).measure(0,0).h(0))
        with self.assertRaises(FeatureNotAvailableError):defer_measurements(CircuitIR(2,1).measure(0,0).measure(1,0))
    def test_dynamic_routing(self):
        c=CircuitIR(3,2).h(0).measure(0,0).cx(0,2,condition=(0,1)).reset(0).measure(2,1)
        target=CompilerTarget(coupling=((0,1),(1,2)),basis=frozenset(["H","CNOT"]))
        r=compile_circuit(c,target=target,verify=True)
        self.assertEqual(r.verification,"exact_instrument")
    def test_idle(self):
        rho=apply_channel(np.array([0,1]),idle_kraus(2,1.,2.));self.assertAlmostEqual(rho[1,1].real,np.exp(-2))
        rho=apply_channel(np.array([1,1])/np.sqrt(2),idle_kraus(.7,2.,1.));self.assertAlmostEqual(rho[0,1].real,.5*np.exp(-.7))
        c=CircuitIR(2).x(0).h(1);r=Emulator().timed_density(c,{"X":0,"H":2},{0:(1.,2.),1:(1.,2.)})
        self.assertAlmostEqual(partial_trace(r["density"],[0])[1,1].real,np.exp(-2))
        with self.assertRaises(ValidationError):idle_kraus(1,1,3)
        with self.assertRaises(FeatureNotAvailableError):timed_density(CircuitIR(1,1).measure(0,0).x(0),{"X":1},{0:(1.,2.)})
    def test_business(self):
        p=ProblemIR(sense="max")
        for k in ["a","b","c"]:p.add_variable(k,vtype="binary")
        p.set_objective({"a":10,"b":2,"c":1});p.add_constraint("cap",{"a":1,"b":1,"c":1},"<=",1)
        r=repair_binary(p,{"a":1,"b":1,"c":1});self.assertEqual(r["distance"],2);self.assertEqual(r["solution"]["a"],1)
        r=repair_binary(p,{"a":1,"b":1,"c":1},pins={"a":0});self.assertEqual(r["solution"]["a"],0);self.assertEqual(r["solution"]["b"],1)
        p.add_constraint("lower",{"a":1,"b":1,"c":1},">=",2)
        self.assertTrue(infeasibility_certificate(p)["certified"])
        self.assertEqual(set(conflict_rows(p)["conflict"]),{"cap","lower"})
        p=ProblemIR();p.add_variable("x",vtype="binary");p.add_constraint("half",{"x":1},"==",.5)
        self.assertFalse(infeasibility_certificate(p)["certified"]);self.assertTrue(conflict_rows(p)["minimal"])
    def test_adder(self):
        for n in (1,2,3,4,5):self.assertTrue(verify_adder(n)["inverse_verified"])
    def test_bb84(self):
        for p,q in [(0,0),(1,0),(.4,.1)]:
            r=bb84(40000,intercept_probability=p,channel_bitflip=q,seed=15);lo,hi=r["qber_95_interval"];self.assertLessEqual(lo-1e-12,r["expected_qber"]);self.assertGreaterEqual(hi+1e-12,r["expected_qber"])
    def test_e91(self):
        for v in (1.,.5,0.):
            r=e91(40000,visibility=v,seed=15);self.assertLess(abs(r["chsh"]-r["expected_chsh"]),.04);self.assertLess(abs(r["qber"]-r["expected_qber"]),.02)
    def test_isometry(self):
        rng=np.random.default_rng(15);a=np.linalg.qr(rng.normal(size=(8,3))+1j*rng.normal(size=(8,3)))[0]
        r=isometry_complete(a);sim=StatevectorSimulator()
        for j in range(3):
            v=np.eye(8)[:,j];np.testing.assert_allclose(sim.statevector(r["circuit"],v),a[:,j],atol=1e-9)
        with self.assertRaises(ValidationError):isometry_complete(np.ones((4,2)))
    def test_nystrom(self):
        rng=np.random.default_rng(15);x=rng.normal(size=(24,2));y=np.array([0]*12+[1]*12);x[y==1]+=1
        r=heldout_nystrom(x,y,landmarks=4,seed=15)
        self.assertFalse(set(r["train_indices"])&set(r["test_indices"]))
        self.assertTrue(set(r["landmark_global_indices"])<=set(r["train_indices"]))
        self.assertLess(r["approx_pairs"],r["reference_pairs"])
    def test_tensor(self):
        rng=np.random.default_rng(15);sim=StatevectorSimulator()
        for _ in range(8):
            c=CircuitIR(4)
            for j in range(4):c.ry(float(rng.random()),j)
            for j in range(8):
                a,b=map(int,rng.choice(4,2,replace=False));c.cx(a,b)
            basis=int(rng.integers(16));r=optimized_amplitude(c,basis,trials=2)
            self.assertAlmostEqual(r["result"].amplitude,sim.statevector(c)[basis])
            self.assertLessEqual(r["plan"].work,r["candidates"][0]["estimated_work"])
    def test_large_structures(self):
        n=500;e=Emulator(max_dense_bytes=8<<20);g=CircuitIR(n).h(0)
        for q in range(n-1):g.cx(q,q+1)
        r=e.selected_state(g,[0,(1<<n)-1,1],[{0:"Z",499:"Z"},{q:"X" for q in range(n)}])
        np.testing.assert_allclose([x["amplitude"] for x in r["amplitudes"]],[2**-.5,2**-.5,0])
        np.testing.assert_allclose([x["expectation"] for x in r["expectations"]],[1,1])
        p=CircuitIR(n)
        for q in range(n):p.h(q)
        a=e.selected_state(p,[0,3],[{0:"X",499:"X"}]);np.testing.assert_allclose([v["amplitude"]/2**(-n/2) for v in a["amplitudes"]],[1,1])
        for q in range(n-1):p.cz(q,q+1)
        a=e.selected_state(p,[0,3],[{0:"X",1:"Z"}]);np.testing.assert_allclose([v["amplitude"]/2**(-n/2) for v in a["amplitudes"]],[1,-1])
        self.assertAlmostEqual(a["expectations"][0]["expectation"],1)
        with self.assertRaises(ResourceLimitExceeded):e.state(p,backend="dense")
        with self.assertRaises(ResourceLimitExceeded):Emulator(max_support=32).state(p,backend="sparse")
    def test_data(self):
        from sansqrit.data_io import Schema,Field
        from sansqrit.data_a15 import mapping_preview,validated_mapping
        from sansqrit.data_flows import sqlite_batches
        schema=Schema("orders",[Field("amount",aliases=("price","cost")),Field("item",type="str")])
        self.assertFalse(mapping_preview(["price","cost","item"],schema)["ready"])
        r=validated_mapping([{"price":3,"cost":4,"item":"pen"}],schema,overrides={"amount":"price"})
        self.assertEqual(r["rows"],[{"amount":3.0,"item":"pen"}])
        with tempfile.TemporaryDirectory() as d:
            p=d+"/db.sqlite"
            with closing(sqlite3.connect(p)) as db, db:db.execute("CREATE TABLE orders(item TEXT, secret TEXT)");db.execute("INSERT INTO orders VALUES('pen','private')")
            self.assertEqual(list(sqlite_batches(p,"SELECT item FROM orders",allowed_columns={"orders":["item"]})),[[{"item":"pen"}]])
            with self.assertRaises(sqlite3.DatabaseError):list(sqlite_batches(p,"SELECT secret FROM orders",allowed_columns={"orders":["item"]}))
            with self.assertRaises(sqlite3.DatabaseError):list(sqlite_batches(p,"SELECT item FROM orders WHERE secret='private'",allowed_columns={"orders":["item"]}))
    def test_artifacts(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a";p.write_bytes(b"abc");m=artifact_manifest([p]);self.assertTrue(check_artifacts(m,[p]));p.write_bytes(b"abcd");self.assertFalse(check_artifacts(m,[p]))
        self.assertTrue(dependency_inventory(["numpy"])["packages"][0]["installed"])

if __name__=="__main__":unittest.main()
