from contextlib import closing
import json,os,sqlite3,subprocess,sys,tempfile,unittest
from pathlib import Path
from itertools import product
import numpy as np
import sansqrit as sq
from sansqrit.errors import ValidationError,ResourceLimitExceeded
from sansqrit.matrix_a20 import *
from sansqrit.stream_a20 import *
from sansqrit.qml_a20 import *
from sansqrit.network_a20 import *
from sansqrit.qec_a20 import *
from sansqrit.control_a20 import *
from sansqrit.cutting_a20 import cut_observable
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.parameters import Parameter
from sansqrit.quantum.simulator import StatevectorSimulator

class MatrixTests(unittest.TestCase):
    def test_version_and_public_api(self):
        self.assertTrue(sq.__version__.startswith("2."))
        self.assertIs(sq.SparseChunkStore,SparseChunkStore)
        self.assertIs(sq.SQLiteCDC,SQLiteCDC)
    def test_packed_values_and_widths(self):
        for bits in (1,7,64,500):
            cols=sorted(set([0,1,(1<<bits)-1]));vs=[complex(i%2+1,-0.) for i in range(len(cols))]
            r=decode_row(encode_row(cols,vs,coordinate_bits=bits))
            self.assertEqual(r["columns"],cols);self.assertEqual(r["values"],vs)
        r=decode_row(encode_row(range(111),[2+3j]*111,coordinate_bits=500))
        self.assertEqual(r["delta_bits"],1);self.assertEqual(r["unique_values"],1)
        self.assertLess(r["encoded_bytes"],200)
    def test_invalid_packing(self):
        raw=encode_row([0,2],[1,3],coordinate_bits=4)
        with self.assertRaises(ValidationError):decode_row(raw[:-1])
        with self.assertRaises(ValidationError):decode_row(b"NOPE"+raw[4:])
        with self.assertRaises(ValidationError):decode_row(raw[:-1]+bytes([raw[-1]|1]))
        with self.assertRaises(ValidationError):encode_row([1,1],[1,1],coordinate_bits=4)
        with self.assertRaises(ResourceLimitExceeded):decode_row(raw,max_bytes=2)
    def test_wide_chunk_store(self):
        with tempfile.TemporaryDirectory() as p:
            path=Path(p)/"x.db";d=1<<500;s=SparseChunkStore(path,chunk_entries=2)
            a=SparseMatrix.from_entries((d,d),{(0,0):1,(0,d-1):2j,(d-1,0):1,(d-1,d-1):2j})
            k=s.put(a);self.assertEqual(s.get(k),a);self.assertEqual(s.row(k,d-1),{0:1,d-1:2j});self.assertEqual(s.row(k,501),{})
            self.assertEqual(s.stats()["chunks"],1);self.assertEqual(s.put(a),k)
            self.assertEqual(SparseChunkStore(path).get(k),a)
    def test_corrupt_chunk_and_root(self):
        with tempfile.TemporaryDirectory() as p:
            path=Path(p)/"x.db";s=SparseChunkStore(path);k=s.put(SparseMatrix.from_entries((2,2),{(1,1):1}))
            with closing(sqlite3.connect(path)) as c, c:c.execute("UPDATE sq20_chunks SET raw = ?",(b"bad",))
            with self.assertRaises(ValidationError):s.get(k)
            with closing(sqlite3.connect(path)) as c, c:c.execute("UPDATE sq20_roots SET raw = ?",(b"bad",))
            with self.assertRaises(ValidationError):s.row(k,0)
    def test_quota_rolls_back(self):
        with tempfile.TemporaryDirectory() as p:
            path=Path(p)/"x.db";s=SparseChunkStore(path,max_bytes=4096,chunk_entries=4);a=SparseMatrix.from_entries((300,300),{(i,i):i+1 for i in range(300)})
            with self.assertRaises(ResourceLimitExceeded):s.put(a)
            self.assertEqual(s.stats()["chunks"],0);self.assertEqual(s.stats()["roots"],0)
    def test_chunk_formula_pattern_reuse(self):
        with tempfile.TemporaryDirectory() as p:
            engine=sq.MatrixEngine();s=engine.sparse_chunk_store(Path(p)/"x.db");d=1<<500
            a=SparseMatrix.from_entries((d,d),{(0,0):1,(0,d-1):2});b=SparseMatrix.from_entries((d,d),{(0,0):3,(d-1,0):4})
            ar,br=s.put(a),s.put(b);plan=engine.chunk_formula_plan(s,ar,br,[(0,0),(1,1)])
            self.assertEqual(plan.evaluate(s,ar,br),{(0,0):11,(1,1):0})
            a2=s.put(SparseMatrix.from_entries(a.shape,{(0,0):2,(0,d-1):3,(99,3):17}))
            self.assertEqual(plan.evaluate(s,a2,br)[0,0],18)
            changed=s.put(SparseMatrix.from_entries(a.shape,{(0,0):2}))
            with self.assertRaises(ValidationError):plan.evaluate(s,changed,br)
    def test_formula_provenance(self):
        e=sq.MatrixEngine();a=SparseMatrix.from_dense([[1,2],[0,1]]);b=SparseMatrix.from_dense([[3,0],[4,1]])
        p=e.selected_plan(a,b,[(0,0),(1,0)])
        self.assertEqual(e.formula_source(p,(0,0))["expression"],"A[0,0]*B[0,0] + A[0,1]*B[1,0]")
        self.assertEqual(e.formula_source(p,(0,1))["status"],"outside_plan")
    def test_implicit_gate_small_and_wide(self):
        engine=sq.MatrixEngine();h=np.array([[1,1],[1,-1]])/np.sqrt(2)
        g=engine.implicit_gate(500,(499,),h);result=g.apply({0:1})
        self.assertEqual(set(result),{0,1<<499});self.assertAlmostEqual(g.entry(1<<499,0),result[1<<499])
        self.assertEqual(g.entry(1,0),0)
        # 500-wire GHZ using only shared implicit recipes, peak two amplitudes.
        from sansqrit.quantum.matrices import gate_matrix
        state=g.apply({0:1})
        for q in range(499):state=engine.implicit_gate(500,(499,q),gate_matrix("CNOT",(),2)).apply(state,max_support=2)
        self.assertEqual(set(state),{0,(1<<500)-1})
        self.assertAlmostEqual(sum(abs(v)**2 for v in state.values()),1)
        c=CircuitIR(3).h(2);ref=c.unitary_matrix()
        gg=engine.implicit_gate(3,(2,),h);np.testing.assert_allclose([[gg.entry(i,j) for j in range(8)] for i in range(8)],ref)
        with self.assertRaises(ResourceLimitExceeded):g.apply({0:1},max_support=1)
    def test_storage_benchmark(self):
        with tempfile.TemporaryDirectory() as p:
            r=storage_benchmark(p);self.assertEqual(len(r["rows"]),12)
            self.assertGreater(r["store"]["sqlite_file_bytes"],r["store"]["logical_bytes_including_digests"])

class StreamTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/"x.db"
    def tearDown(self):self.tmp.cleanup()
    @staticmethod
    def change(e,k,v):return {"event_id":e,"id":k,"op":"upsert","row":{"value":v}}
    def test_cdc_tombstones_and_order(self):
        db=SQLiteCDC(self.path);a=self.change("1","a",1);b=self.change("2","a",2)
        db.write([a,b]);db.consume(batch_size=1);self.assertEqual(db.snapshot()["a"]["value"],1)
        db.consume();self.assertEqual(db.snapshot()["a"]["value"],2)
        db.write([a]);self.assertEqual(db.consume()["processed"],0)
        db.write([{"event_id":"3","id":"a","op":"delete"}]);db.consume();self.assertEqual(db.snapshot(),{})
        self.assertEqual([x["op"] for x in db.read_outbox()],["upsert","upsert","delete"])
        with self.assertRaises(ValidationError):db.write([self.change("1","a",8)])
    def test_crash_recovery(self):
        db=SQLiteCDC(self.path);db.write([self.change("1","a",3),self.change("2","b",4)])
        code="from sansqrit.stream_a20 import SQLiteCDC; import os,sys; SQLiteCDC(sys.argv[1]).consume(_after_apply=lambda seq:os._exit(37))"
        r=subprocess.run([sys.executable,"-c",code,str(self.path)],timeout=20)
        self.assertEqual(r.returncode,37);fresh=SQLiteCDC(self.path)
        self.assertEqual(fresh.stats()["sequence"],0);self.assertEqual(fresh.snapshot(),{});self.assertEqual(fresh.read_outbox(),[])
        self.assertEqual(fresh.consume()["processed"],2);self.assertEqual(fresh.consume()["processed"],0)
        self.assertEqual(fresh.snapshot(),{"a":{"value":3},"b":{"value":4}})
        self.assertEqual(len(fresh.read_outbox()),2);fresh.acknowledge(1);fresh.acknowledge(1);self.assertEqual(len(fresh.read_outbox()),1)
    def test_backpressure_and_quota(self):
        db=SQLiteCDC(self.path,max_event_bytes=128,max_pending_bytes=256,max_pending_events=2)
        db.write([self.change("1","a",1),self.change("2","b",2)])
        pending=db.stats()
        with self.assertRaises(ResourceLimitExceeded):db.write([self.change("3","c",3)])
        self.assertEqual(db.stats(),pending);db.consume()
        with self.assertRaises(ResourceLimitExceeded):db.write([self.change("3","c",3)])
        db.acknowledge(1);db.write([self.change("3","c",3)]);db.consume();self.assertEqual(len(db.snapshot()),3)
    def test_atomic_inbox(self):
        root=Path(self.tmp.name);(root/"incomplete.partial").write_bytes(b"half")
        p=write_ready(root,"order",b'{"n":1}');self.assertTrue(p.is_file());r=list(read_atomic_inbox(root));self.assertEqual(len(r),1);self.assertEqual(r[0]["bytes"],b'{"n":1}')
        with self.assertRaises(FileExistsError):write_ready(root,"order",b"new")
        self.assertEqual(p.read_bytes(),b'{"n":1}')
        with self.assertRaises(ResourceLimitExceeded):list(read_atomic_inbox(root,max_bytes=2))

class QMLTests(unittest.TestCase):
    def test_basis_and_angle_analytic(self):
        self.assertEqual(np.argmax(abs(StatevectorSimulator().statevector(basis_map([1,0,1])))),5)
        theta=.47;c=feature_map([theta]);self.assertAlmostEqual(abs(c.statevector()[1])**2,np.sin(theta/2)**2)
        with self.assertRaises(ValidationError):basis_map([0,2])
        with self.assertRaises(ValidationError):feature_map([float("nan")])
    def test_iqp_analytic(self):
        theta=.82;c=feature_map([theta],kind="iqp");self.assertAlmostEqual(abs(c.statevector()[1])**2,np.sin(theta/2)**2)
        # Independent dense diagonal phase construction for a two-wire map.
        a,b=.51,-.83;h=np.array([[1,1],[1,-1]])/np.sqrt(2);hh=np.kron(h,h)
        diag=np.diag([np.exp(-.5j*(a*s0+b*s1+a*b*s0*s1)) for s1,s0 in product((1,-1),repeat=2)])
        np.testing.assert_allclose(feature_map([a,b],kind="iqp").unitary_matrix(),hh@diag@hh,atol=1e-12)
    def test_sparse_preparation(self):
        for w in (3,5,24):
            r=sparse_preparation(w,{0:.5,3:.5j,(1<<w)-1:np.sqrt(.5)})
            self.assertGreater(r["fidelity"],1-1e-10);self.assertLess(r["l2_error"],1e-9)
            if w<8:self.assertLess(r["dense_l2_error"],1e-9)
        with self.assertRaises(ValidationError):sparse_preparation(3,{0:.2})
    def test_chronological_no_future(self):
        v=np.arange(50.);r=chronological_windows(v,window=3,horizon=2,train_end=25,validation_end=38)
        self.assertTrue(np.all(r["window_end"]<r["target_index"]))
        np.testing.assert_equal(r["X"][0],[0,1,2]);self.assertEqual(r["y"][0],4)
        altered=v.copy();altered[25:]+=1000
        b=chronological_windows(altered,window=3,horizon=2,train_end=25,validation_end=38)
        np.testing.assert_equal(r["X"][r["train"]],b["X"][b["train"]])
    def test_forecast_baselines(self):
        x=np.sin(np.arange(90)/7);r=forecast_backtest(x,train_end=45,validation_end=65)
        self.assertLess(r["linear"]["rmse"],.03);self.assertEqual(len(r["targets"]),25)
        self.assertLess(r["train_target_end"],r["validation_target_end"])
        self.assertTrue(np.isfinite(r["quantum"]["rmse"]))
        y=x.copy();y[65:]+=30;rr=forecast_backtest(y,train_end=45,validation_end=65)
        self.assertEqual(r["scaler_mean"],rr["scaler_mean"]);self.assertEqual(r["quantum"]["alpha"],rr["quantum"]["alpha"])
    def test_born_training_baseline(self):
        rng=np.random.default_rng(33);train=rng.choice(4,1000,p=[.44,.06,.05,.45]);test=rng.choice(4,500,p=[.44,.06,.05,.45])
        r=born_train(train,test,seed=1)
        self.assertLess(r["training_loss"],r["initial_loss"]);self.assertLess(r["quantum_exact"]["total_variation"],.15)
        self.assertAlmostEqual(r["quantum_exact"]["total_variation"],r["classical_categorical"]["total_variation"],places=3)
        self.assertGreater(r["classical_independent_bits"]["total_variation"],r["quantum_exact"]["total_variation"])
        changed=born_train(train,np.zeros(500,dtype=int),seed=1)
        np.testing.assert_allclose(r["probabilities"],changed["probabilities"])
    def test_adjoint_random_and_noise(self):
        rng=np.random.default_rng(7)
        for n in (2,3,4):
            p=Parameter("p");q=Parameter("q");c=CircuitIR(n).ry(p,0).rx(q,1).cx(0,1).rz(p+q,1)
            r=verified_adjoint(c,PauliSum(n,{"I"*(n-2)+"ZZ":1}),{p:rng.normal(),q:rng.normal()})
            self.assertLess(r["comparison"]["max_error"],1e-7)
        with self.assertRaises(ValidationError):verified_adjoint(c,PauliSum(n,{"I"*(n-1)+"Z":1}),{p:0,q:0},noise={})
    def test_adaptive_success_and_budget_failure(self):
        r=adaptive_study(seeds=(1,2));self.assertEqual(r["target_met"],6)
        b=adaptive_study(seeds=(1,),half_width=.001,max_shots=128);self.assertEqual(b["target_met"],0)
    def test_gradient_batch(self):
        r=gradient_benchmark(rows=3,shots=128);self.assertEqual(r["max_error"],0);self.assertEqual(r["shots_per_run"],2304)
    def test_gradient_variance(self):
        r=gradient_variance_study(draws=12,shots=256,seeds=(1,2));self.assertEqual(len(r["runs"]),6)
        self.assertIn("inconclusive",r["conclusion"])
        self.assertTrue(all(x["empirical_bootstrap95_variance"][0]<=x["empirical_bootstrap95_variance"][1] for x in r["runs"]))

class NetworkTests(unittest.TestCase):
    def test_network_route_and_swap_fidelity(self):
        n=QuantumNetwork([Link("a","b",1,.001,.9),Link("b","c",1,.001,.8),Link("a","c",1,.1,.99)])
        r=n.distribute("a","c",trials=4000,seed=3)
        self.assertEqual(r["path"],["a","b","c"]);self.assertEqual(r["attempts"],8000)
        self.assertAlmostEqual(r["bell_fidelity_expected"],.79);self.assertLess(abs(r["bell_fidelity_sampled"]-.79),.03)
    def test_loss_memory_and_censor(self):
        n=QuantumNetwork([Link("a","b",.4,.001,.95,.004),Link("b","c",.6,.002,.9,.004)],swap_chance=.8)
        r=n.distribute("a","c",trials=1000,seed=7,max_attempts=10,max_cycles=6)
        self.assertLess(r["bell_fidelity_expected"],(1+3*.95*.9)/4);self.assertGreater(r["attempts"],2000)
        bad=QuantumNetwork([Link("a","b",1e-8,.1)]).distribute("a","b",trials=50,max_cycles=1,max_attempts=1)
        self.assertEqual(bad["completed"],0);self.assertIsNone(bad["bell_fidelity_expected"])
    def test_teleport_noisy(self):
        n=QuantumNetwork([Link("a","b",1,.001,.7)])
        r=teleport_link([.6,.8j],n,"a","b",trials=4000,seed=3)
        self.assertAlmostEqual(r["teleport_expected_fidelity"],.85)
        self.assertLess(abs(r["teleport_observed_fidelity"]-.85),.03)
    def test_bb84_loss(self):
        r=bb84_link(sent=40000,transmission=.6,intercept_probability=.4,bit_error=.03)
        self.assertLess(abs(r["qber"]-r["expected_qber"]),.025);self.assertLess(abs(r["sifted"]-r["expected_sifted"]),400)
        self.assertIsNone(bb84_link(sent=1000,transmission=0)["qber"])
    def test_graph_families(self):
        for edges in ([(0,1),(1,2),(2,3)],[(0,1),(0,2),(0,3)],list(__import__("itertools").combinations(range(4),2))):
            r=graph_stabilizers(4,edges);self.assertLess(r["amplitude_error"],1e-10);np.testing.assert_allclose(r["stabilizers"],1)
    def test_cluster_measurement_pattern(self):
        for state in ([1,0],[0,1],[.6,.8j]):
            r=cluster_teleport(state);self.assertEqual(len(r["branches"]),4)
            for b in r["branches"]:self.assertAlmostEqual(b["probability"],.25);self.assertAlmostEqual(b["fidelity"],1)

class QuantumResearchTests(unittest.TestCase):
    def test_steane_all_gates(self):
        for gate in ("X","Z","H","S","Sdg","CNOT","CZ","SWAP"):
            n=2 if gate in ("CNOT","CZ","SWAP") else 1;c=CircuitIR(n).append(gate,tuple(range(n)))
            self.assertLess(verify_steane(c)["operator_isometry_error"],1e-9);r=transversal_faults(c)
            self.assertEqual(r["failed_faults"],0);self.assertEqual(r["max_per_block_weight"],1)
    def test_steane_sequence(self):
        c=CircuitIR(2).h(0).cx(0,1).s(1).z(0)
        self.assertLess(verify_steane(c)["operator_isometry_error"],1e-9)
        with self.assertRaises(ValidationError):compile_steane(CircuitIR(1).t(0))
    def test_syndromes(self):
        for code in ("steane7","five_qubit"):
            r=syndrome_extraction(code);self.assertEqual(r["correct_syndromes"],r["known_faults"]);self.assertEqual(r["correct_logical"],r["known_faults"])
    def test_cut_4_to_8(self):
        for n in (4,6,8):
            c=CircuitIR(n)
            for q in range(n):c.ry(.21+.17*q,q)
            c.cx(n//2-1,n//2).h(n-1).rz(.2,0)
            # Noncommuting local measurement validates complex bra-ket decomposition.
            for word in ("Z"*n,"Y"+"I"*(n-2)+"X"):
                r=cut_observable(c,word,range(n//2),shots=4096,seed=4)
                self.assertAlmostEqual(r["exact_cut"],r["exact_reference"]);self.assertLessEqual(r["absolute_error"],r["conservative_error_radius"])
    def test_heisenberg_expansion_and_pruning(self):
        from sansqrit.heisenberg_a20 import observable_query
        c=CircuitIR(6)
        for q in range(6):c.ry(.3+.1*q,q).rz(.7,q)
        for q in range(5):c.cx(q,q+1)
        o=PauliSum(6,{"ZIIIII":1})
        exact=o.expectation(StatevectorSimulator().statevector(c))
        r=observable_query(c,o)
        self.assertAlmostEqual(r["expectation"],exact)
        with self.assertRaises(ResourceLimitExceeded):observable_query(c,o,max_terms=1)
        r=observable_query(c,o,max_terms=1,approximate=True)
        self.assertLessEqual(abs(r["expectation"]-exact),r["discarded_l1_operator_bound"]+1e-10)
        d=CircuitIR(500)
        for q in range(500):d.ry(.2,q)
        r=observable_query(d,PauliSum(500,{"I"*499+"Z":1}))
        self.assertEqual(r["skipped_gates"],499);self.assertAlmostEqual(r["expectation"],np.cos(.2))
    def test_cut_reject_multi_cross(self):
        with self.assertRaises(ValidationError):cut_observable(CircuitIR(4).cx(0,2).cx(1,3),"ZZZZ",[0,1])
    def test_echo_finite(self):
        r=echo_experiment(1.3,2,.05);self.assertGreater(r["echo_fidelity"],.99);self.assertGreater(r["echo_fidelity"],r["idle_fidelity"]);self.assertLess(r["reference_error"],1e-7)
    def test_grape_gradient(self):
        for seed in (1,3):
            r=grape_benchmark(seed=seed);self.assertLess(r["max_gradient_error"],1e-6)
            self.assertGreater(r["optimized_fidelity"],.999);self.assertAlmostEqual(r["optimized_fidelity"],r["independent_fidelity"])
    def test_drag_leakage(self):
        r=drag_experiment();self.assertLess(r["optimized_leakage"],r["baseline_leakage"]);self.assertLess(r["refinement_l2"],1e-4)
        self.assertLess(r["norm_error"],1e-9)
    def test_adiabatic_convergence(self):
        low=adiabatic_experiment(-X,-Z,1);high=adiabatic_experiment(-X,-Z,15)
        self.assertGreater(high["ground_probability"],low["ground_probability"]);self.assertGreater(high["ground_probability"],.99)
        self.assertLess(high["refinement_error"],1e-7)
if __name__=="__main__":unittest.main()
