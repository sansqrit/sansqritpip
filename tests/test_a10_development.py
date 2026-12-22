from contextlib import closing
import unittest, tempfile, sqlite3, json
from pathlib import Path
import numpy as np
from sansqrit import matrix_a9 as m,matrix_a10 as e,compiler_a10 as c,ml_a10 as ml,industry_a10 as ind
from sansqrit.errors import ValidationError,ResourceLimitExceeded
from sansqrit.quantum import CircuitIR
from sansqrit.compiler_passes import CompilerPass
from sansqrit.compiler_a9 import zx_local
from sansqrit.qml_a9 import local_executor

class Matrix(unittest.TestCase):
    def test_persistence(self):
        a=m.matrix([[1,2],[3,4]]);x=m.add(m.multiply(a,a),m.adjoint(a))
        raw=e.encode_expression(x);y=e.decode_expression(raw);self.assertEqual(x.digest,y.digest)
        np.testing.assert_allclose(m.materialize(x),m.materialize(y));self.assertEqual(raw,e.encode_expression(y))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'expr.db';key=e.ExpressionStore(path).put(x);self.assertEqual(e.ExpressionStore(path).get(key),x)
            with closing(sqlite3.connect(path)) as db, db:db.execute("UPDATE expr SET checksum='bad'")
            with self.assertRaises(ValidationError):e.ExpressionStore(path).get(key)
    def test_version_corruption(self):
        raw=json.loads(e.encode_expression(m.identity(2)));raw['schema']='bad'
        with self.assertRaises(ValidationError):e.decode_expression(json.dumps(raw).encode())
        raw=json.loads(e.encode_expression(m.identity(2)));raw['nodes'][raw['root']]['shape']=[3,3]
        with self.assertRaises(ValidationError):e.decode_expression(json.dumps(raw).encode())
    def test_binding(self):
        a=e.parameter('A',(2,2));b=e.parameter('B',(2,2));x=m.add(m.multiply(a,a),m.multiply(b,b))
        binder=e.ExpressionBinder();x1=binder.bind(x,{'A':np.eye(2),'B':np.eye(2)});hits=binder.hits
        x2=binder.bind(x,{'A':2*np.eye(2),'B':np.eye(2)})
        self.assertGreater(binder.hits,hits);np.testing.assert_allclose(m.materialize(x1),2*np.eye(2));np.testing.assert_allclose(m.materialize(x2),5*np.eye(2))
        with self.assertRaises(ValidationError):binder.bind(x,{'A':np.eye(3),'B':np.eye(2)})
    def test_selected(self):
        rng=np.random.default_rng(7);a=m.matrix(rng.normal(size=(2,3))+1j*rng.normal(size=(2,3)));b=m.matrix(rng.normal(size=(3,2)));x=m.multiply(a,b)
        for y in [x,m.adjoint(x),m.kron(x,m.diagonal([1,2])),m.block_diag(x,x),m.controlled(x)]:
            dense=m.materialize(y);r=e.selected(y,np.ndindex(y.shape))['values']
            for ij,v in r.items():self.assertAlmostEqual(v,dense[ij])
        self.assertAlmostEqual(e.trace(x),np.trace(m.materialize(x)))
    def test_huge(self):
        x=m.kron(m.identity(2**499),m.diagonal([1,-1]))
        self.assertEqual(e.selected(x,[(2**500-1,2**500-1),(0,1)])['values'],{(2**500-1,2**500-1):-1,(0,1):0})
        self.assertEqual(e.trace(m.identity(2**500)),2**500)
        with self.assertRaises(ResourceLimitExceeded):e.selected(m.multiply(m.kron(m.identity(2**499),m.diagonal([1,-1])),m.identity(2**500)),[(0,0)],max_work=1)

class Compiler(unittest.TestCase):
    def test_pass_replay(self):
        x=CircuitIR(1).h(0).z(0).h(0);p=CompilerPass('zx',zx_local);y,r=c.replayable_passes(x,[p])
        self.assertEqual(c.digest(c.replay(r[0],p)),c.digest(y));self.assertNotEqual(r[0]['before']['fingerprint'],r[0]['after']['fingerprint'])
        self.assertGreater(r[0]['before']['depth'],r[0]['after']['depth'])
        r[0]['input']=CircuitIR(1).x(0).to_json()
        with self.assertRaises(ValidationError):c.replay(r[0],p)
    def test_cycle(self):
        def toggle(x):return CircuitIR(1).x(0) if not len(x) else CircuitIR(1)
        _,r=c.fixed_point(CircuitIR(1),toggle);self.assertEqual(r['status'],'cycle')
        _,r=c.fixed_point(CircuitIR(1).h(0).h(0),zx_local);self.assertEqual(r['status'],'fixed_point')
    def test_corruption(self):
        a=CircuitIR(2).h(0).cx(0,1)
        self.assertFalse(c.semantic_check(a,CircuitIR(2).h(1).cx(1,0)))
        b=a.copy();b.global_phase=.1;self.assertFalse(c.semantic_check(a,b))
        d=CircuitIR(2,2).x(0).measure(0,0).measure(1,1);f=CircuitIR(2,2).x(0).measure(0,1).measure(1,0);self.assertFalse(c.semantic_check(d,f))
    def test_export(self):
        x=CircuitIR(2).h(0).cx(0,1);r=c.export_manifest(x);self.assertTrue(c.verify_manifest(r));self.assertTrue(all(z['status']=='verified' for z in r['artifacts']))
        r['artifacts'][0]['payload']+=' ';self.assertRaises(ValidationError,c.verify_manifest,r)
    def test_placement(self):
        r=c.placement_report(CircuitIR(2).cx(0,1),[[0,1,3],[1,0,1],[3,1,0]],pinned={0:0},reserved=[2])
        self.assertEqual(r['forward'],{0:0,1:1});self.assertEqual(r['reverse'],{0:0,1:1});self.assertEqual(r['cost'],1)
        with self.assertRaises(ValidationError):c.placement_report(CircuitIR(2),[[0,1],[1,0]],pinned={0:0,1:0})
    def test_duration(self):
        x=CircuitIR(1,1).h(0).measure(0,0)
        with self.assertRaises(ValidationError):c.strict_schedule(x,{'H':2})
        r=c.strict_schedule(x,{'H':2},measurement_latency=3,unit='ns');self.assertEqual(r['makespan'],5);self.assertEqual(r['unit'],'ns')

class ML(unittest.TestCase):
    def test_preprocess(self):
        x=np.array([[1.,2],[3,np.nan],[999,999]])
        p=ml.PreprocessingGraph().fit(x,train_indices=[0,1]);np.testing.assert_allclose(p.median,[2,2])
        q=ml.PreprocessingGraph.from_dict(p.to_dict());np.testing.assert_allclose(p.transform(x),q.transform(x));self.assertGreater(p.transform(x)[-1,0],100)
    def test_temporal_group(self):
        a=ml.temporal_group_split(range(10),[0,0,1,1,2,2,3,3,4,4]);self.assertLess(max(a['train']),min(a['validation']))
        with self.assertRaises(ValidationError):ml.temporal_group_split(range(10),[0]*10)
    def test_psd(self):
        k=np.array([[1,2],[2,1]]);p=ml.KernelPSD().fit(k);self.assertGreaterEqual(np.linalg.eigvalsh(p.train_kernel()).min(),-1e-10)
        np.testing.assert_allclose(p.cross_kernel(k),p.train_kernel())
    def test_fidelity(self):
        cs=[CircuitIR(1),CircuitIR(1).h(0),CircuitIR(1).x(0)]
        exact=ml.fidelity_kernel(cs)['kernel'];self.assertAlmostEqual(exact[0,1],.5)
        r=ml.fidelity_kernel(cs,shots=10000,seed=2);np.testing.assert_allclose(r['kernel'],exact,atol=.02);np.testing.assert_allclose(r['kernel'],r['kernel'].T)
        self.assertGreater(r['standard_errors'][0,1],0)
    def test_metrics(self):
        r=ml.binary_metrics([0,1],[.1,.9]);self.assertEqual(r['accuracy'],1);self.assertEqual(r['auc'],1);self.assertEqual(r['f1'],1)
        self.assertAlmostEqual(ml.regression_metrics([0,1],[1,2])['rmse'],1)
        self.assertTrue(ml.drift_alert([[0],[1]],[[4],[5]])['alert'])
    def test_adaptive(self):
        r=ml.adaptive_z(local_executor(),CircuitIR(1).x(0),[0],half_width=.2,max_shots=2000);self.assertEqual(r['expectation'],-1);self.assertTrue(r['target_met'])
    def test_gradients(self):
        r=ml.gradient_batch(local_executor(),lambda a:CircuitIR(1).ry(float(a[0]),0),[[.2],[.6]],qubits=[0],shots=10000,seed=0)
        self.assertEqual(r['shots'],40000);np.testing.assert_allclose(r['gradients'].ravel(),-np.sin([.2,.6]),atol=.04)

class Industry(unittest.TestCase):
    def test_all_66_reference(self):
        rows=ind.benchmark_catalog();self.assertEqual(len(rows),66);self.assertTrue(all(r['verified'] for r in rows))
    def test_quantum_compare(self):
        r=ind.benchmark_case('finance.settlement_netting',{'payments':[[0,1,1],[1,0,1]],'opening_cash':[0,0]},compare_quantum=True)
        self.assertEqual(r['quantum']['status'],'executed');self.assertAlmostEqual(r['reference_objective'],2)

class AdditionalAcceptance(unittest.TestCase):
    def test_order_and_replace(self):
        x=CircuitIR(1)
        p=CompilerPass("first",lambda c:c.h(0));q=CompilerPass("second",lambda c:c.z(0))
        y,r=c.replayable_passes(x,[p,q]);self.assertEqual([z["pass"] for z in r],["first","second"])
        self.assertEqual(len(x),0);self.assertEqual([i.name for i in y],["H","Z"])
        z,_=c.replayable_passes(x,[p,CompilerPass("replacement",lambda c:c.x(0))]);self.assertEqual([i.name for i in z],["H","X"])
    def test_parameter_corruption(self):
        self.assertFalse(c.semantic_check(CircuitIR(1).ry(.3,0),CircuitIR(1).ry(.4,0)))
    def test_enumerated_placement(self):
        from itertools import permutations
        d=np.array([[0,1,3,2],[1,0,1,4],[3,1,0,1],[2,4,1,0]])
        x=CircuitIR(3).cx(0,1).cx(0,1).cx(1,2)
        r=c.placement_report(x,d,pinned={0:0})
        want=min(2*d[a,b]+d[b,cc] for a,b,cc in permutations(range(4),3) if a==0)
        self.assertEqual(r["cost"],want)
    def test_100_rows(self):
        import sansqrit as sq
        from sansqrit.catalog.status_a10 import CHANGES
        self.assertEqual(len(CHANGES),100)
        for id,(state,apis,note) in CHANGES.items():
            self.assertIn(sq.catalog.get(id)["status"], ("partial","available") if state=="partial" else (state,))
            self.assertTrue(apis and note)
