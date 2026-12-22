"""Alpha 6 independent behavioral tests (unittest; optional C++ test branches)."""
import json,math,sqlite3,tempfile,unittest
from pathlib import Path
import numpy as np
import sansqrit as sq
from sansqrit.errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from sansqrit.weighted_dd import DDManager,circuit_state
from sansqrit.quantum import CircuitIR,StatevectorSimulator,PauliSum,Parameter,circuit_unitary,equivalent
from sansqrit.compiler_passes import lower_controlled,defer_single_measurement,lint,resource_metrics
from sansqrit.quantum.chemistry import *
from sansqrit.quantum.research_algorithms import *
from sansqrit.quantum.heisenberg import expectation_zero
from sansqrit.qec_research import SmallCode,detectors,distance_estimate
from sansqrit.durable_events import EventLog,apply_cdc
from sansqrit.enterprise_tools import *
from sansqrit.optimization_tools import neighborhood_search,stochastic_binary
from sansqrit.tensor_tools import tucker,tucker_reconstruct,circulant_matvec,toeplitz_matvec
from sansqrit.ml_tools import projected_features,projected_kernel,kernel_alignment,adaptive_expectation

class DDNative(unittest.TestCase):
    def test_random_products(self):
        rng=np.random.default_rng(444)
        for n in (2,4,8,16):
            for k in range(3):
                a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));b=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
                a[rng.random(a.shape)<.4]=0;b[rng.random(b.shape)<.6]=0
                m=DDManager();x=m.from_dense(a);y=m.from_sparse(sq.SparseMatrix.from_dense(b))
                np.testing.assert_allclose(sq.MatrixEngine().multiply_compressed(x,y).to_dense(),a@b,atol=1e-10)
                np.testing.assert_allclose((x+y).to_dense(),a+b,atol=1e-10)
                np.testing.assert_allclose(m.compact(x@y).to_dense(),a@b,atol=1e-10)
    def test_wide_identity(self):
        n=500;m=DDManager();a=m.identity(n);b=a@a
        self.assertEqual(b.node_count,500);self.assertEqual(b.entry((1<<n)-1,(1<<n)-1),1)
        self.assertEqual(b.entry(1,0),0)
        with self.assertRaises(ResourceLimitExceeded):b.to_dense()
        with self.assertRaises(ResourceLimitExceeded):DDManager(max_nodes=3).identity(4)
    def test_dense_circuit(self):
        rng=np.random.default_rng(36)
        for _ in range(8):
            c=CircuitIR(5)
            for q in range(5):c.ry(float(rng.normal()),q)
            c.cx(4,0).cz(2,1).swap(0,3).rz(.6,4).ccx(4,1,0);c.global_phase=.3
            d=circuit_state(c)
            np.testing.assert_allclose([d.entry(i,0) for i in range(32)],StatevectorSimulator().statevector(c),atol=1e-10)
    def test_full_support_cluster(self):
        n=60;c=CircuitIR(n)
        for q in range(n):c.h(q)
        for q in range(n-1):c.cz(q,q+1)
        d=circuit_state(c);self.assertLess(d.node_count,2*n+1)
        for v in (0,1,3,7,123456,(1<<n)-1):
            sign=(-1)**((v&(v>>1)).bit_count()%2)
            self.assertAlmostEqual(d.entry(v,0).real*2**(n/2),sign,places=10)
        self.assertEqual(sum(d.manager.sample_column(d,10,seed=4).values()),10)
    def test_sampling_measurement(self):
        c=CircuitIR(3,1).h(0).cx(0,2).measure(2,0)
        r=sq.Emulator().run(c,backend="dd",shots=100,seed=6)
        self.assertEqual(set(r.counts),{"0","1"});self.assertEqual(sum(r.counts.values()),100)
        with self.assertRaises(ValidationError):sq.Emulator().run(CircuitIR(1).reset(0),backend="dd")
    def test_native_binding(self):
        rng=np.random.default_rng(7)
        for _ in range(6):
            a=rng.normal(size=(8,5))+1j*rng.normal(size=(8,5));b=rng.normal(size=(5,7))+1j*rng.normal(size=(5,7))
            sa,sb=map(sq.SparseMatrix.from_dense,(a,b));p=sq.MatrixEngine().plan(sa,sb)
            av=[t[2] for t in sa.entries];bv=[t[2] for t in sb.entries]
            coords,v=p.bind_values(av,bv,method="numpy")
            np.testing.assert_allclose(v,np.array([ (a@b)[i,j] for i,j in coords]),atol=1e-12)
            try:coords,w=p.bind_values(av,bv,method="cpp")
            except FeatureNotAvailableError:continue
            np.testing.assert_allclose(v,w,atol=1e-12)
    def test_adversarial_fill(self):
        a=sq.SparseMatrix.from_entries((1000,1),{(i,0):1 for i in range(1000)})
        b=sq.SparseMatrix.from_entries((1,1000),{(0,i):1 for i in range(1000)})
        with self.assertRaises(ResourceLimitExceeded):sq.MatrixEngine(max_terms=3000).multiply_adaptive(a,b,method="formula")
        with self.assertRaises(ResourceLimitExceeded):DDManager(max_work=1).identity(2)

class CompilerResearch(unittest.TestCase):
    def test_controlled(self):
        rng=np.random.default_rng(34);basis=frozenset({"H","CNOT","Ry","Rz","Phase"})
        for name,k in (("CRx",1),("CRy",1),("CRz",1),("CP",1),("CU",3)):
            for _ in range(4):
                c=CircuitIR(3).append(name,(2,0),rng.normal(size=k))
                self.assertTrue(equivalent(c,lower_controlled(c),up_to_global_phase=False))
                self.assertEqual(sq.compile_circuit(c,target=sq.CompilerTarget(basis=basis),verify=True).verification,"exact_unitary")
        t=Parameter("t");c=CircuitIR(2).append("CRY",(0,1),[t])
        a=lower_controlled(c)
        self.assertTrue(equivalent(c.bind({t:.7}),a.bind({t:.7}),up_to_global_phase=False))
    def test_aliases(self):
        self.assertTrue(equivalent(CircuitIR(2).append("CX",(0,1)),CircuitIR(2).append("CNOT",(0,1))))
        self.assertTrue(equivalent(CircuitIR(3).append("CCX",(0,1,2)),CircuitIR(3).append("Toffoli",(0,1,2))))
    def test_deferral(self):
        c=CircuitIR(2,2).h(0).measure(0,0);c.append("X",(1,),condition=(0,1));c.measure(1,1)
        d=defer_single_measurement(c)
        self.assertEqual(set(StatevectorSimulator(seed=3).run(c,100)),{"00","11"})
        self.assertEqual(set(StatevectorSimulator(seed=3).run(d,100)),{"00","11"})
        with self.assertRaises(ValidationError):defer_single_measurement(CircuitIR(1,1).measure(0,0).x(0))
    def test_lint_metrics(self):
        t=Parameter("t");c=CircuitIR(2,1).ry(t,0);c.append("X",(1,),condition=(0,1))
        self.assertEqual({x["code"] for x in lint(c)},{"SQ-L002","SQ-L003"})
        m=resource_metrics(CircuitIR(2).t(0).t(1).cx(0,1).t(0))
        self.assertEqual(m["t_count"],3);self.assertEqual(m["t_dependency_depth"],2)
    def test_heisenberg(self):
        c=CircuitIR(4).h(0).cx(0,2).s(2).h(1).cz(1,3);o=PauliSum(4,{"IIIZ":1,"IYIX":.6,"ZZII":-.5})
        self.assertAlmostEqual(expectation_zero(c,o),o.expectation(StatevectorSimulator().statevector(c)))
        c=CircuitIR(500).h(0)
        for q in range(1,500):c.cx(0,q)
        self.assertAlmostEqual(expectation_zero(c,PauliSum(500,{"X"*500:1})),1)
    def test_vqd(self):
        t=Parameter("t");c=CircuitIR(1).ry(t,0);res=vqd(PauliSum(1,{"Z":1}),c,penalty=4,seed=2,restarts=2)
        np.testing.assert_allclose([r["energy"] for r in res["states"]],[-1,1],atol=1e-5)
        self.assertLess(res["states"][1]["overlaps"][0],1e-6)
    def test_block_and_imaginary(self):
        a=np.array([[.4,.2j],[-.2j,-.5]])
        r=block_encoding(a);u=r["unitary"]
        np.testing.assert_allclose(u[:2,:2]*r["scale"],a);np.testing.assert_allclose(u.conj().T@u,np.eye(4),atol=1e-12)
        r=imaginary_time_reference(np.diag([-1.,1.]),np.ones(2)/np.sqrt(2),3.)
        self.assertLess(r["energy"],-.999)
        self.assertEqual(symmetry_postselection({"00":8,"01":2},[(3,0)])["accepted"],8)
    def test_fermionic(self):
        n=4;terms=hubbard_terms(2,[(0,1)],1.,4.)
        basis,h=sector_hamiltonian(n,2,terms);q=hermitian_pauli(n,terms).to_matrix()
        np.testing.assert_allclose(q[np.ix_(basis,basis)],h,atol=1e-12)
        self.assertAlmostEqual(fci(n,2,terms)["ground_energy"],(4-np.sqrt(32))/2)
        self.assertEqual(jordan_wigner(1,[(1,[(0,True),(0,False)])]),{"I":.5,"Z":-.5})
        self.assertEqual(active_space(6,2,[1,3,4])["n_active"],3)
    def test_rhf_xyz(self):
        r=rhf([[-1]],[[1]],[[[[.5]]]],2);self.assertTrue(r["converged"]);self.assertAlmostEqual(r["energy"],-1.5)
        x=read_xyz("2\nH2\nH 0 0 0\nH 0 0 .74");self.assertEqual(x["units"],"angstrom")
        self.assertAlmostEqual(np.linalg.norm(x["positions"][1]-x["positions"][0]),.74)

class ErrorData(unittest.TestCase):
    def test_qec_single_faults(self):
        for name in ("steane7","shor9","five_qubit"):
            s=SmallCode(name);t=s.table(1)
            for q in range(s.n):
                for p in "XYZ":self.assertEqual(s.correct("I"*q+p+"I"*(s.n-q-1),t)["logical"],"I")
            self.assertEqual(s.experiment(0,trials=100)["logical_failures"],0)
    def test_syndrome_rounds(self):
        from sansqrit.qec import get_code
        s=SmallCode(get_code("repetition3"));c=s.syndrome_circuit(2)
        r=sq.Emulator().run(c,shots=8,seed=4);self.assertEqual(r.counts,{"0000":8})
        np.testing.assert_array_equal(detectors([[0,0],[1,0],[1,1]]),[[0,0],[1,0],[0,1]])
    def test_resource_model(self):
        a=distance_estimate(.001,.01,1000,.01);b=distance_estimate(.002,.01,1000,.01)
        self.assertGreaterEqual(b["distance"],a["distance"]);self.assertLessEqual(a["union_bound"],.01)
    def test_durable_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"events.db";e=EventLog(p)
            self.assertEqual(e.append([("a",{"value":3}),("b",{"value":5})]),2)
            self.assertEqual(e.append([("a",{"value":3})]),0)
            with self.assertRaises(ValidationError):e.append([("c",{}),("a",{"value":4})])
            def fail(state,event):raise RuntimeError("failure")
            with self.assertRaises(RuntimeError):e.consume("total",fail,initial=0)
            self.assertIsNone(e.checkpoint("total"))
            reducer=lambda state,event:state+event["payload"]["value"]
            self.assertEqual(e.consume("total",reducer,initial=0,batch_size=1)["state"],3)
            e=EventLog(p);self.assertEqual(e.consume("total",reducer)["state"],8)
            self.assertEqual(e.consume("total",reducer)["processed"],0)
    def test_cdc(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=EventLog(Path(tmp)/"cdc.db");e.append([("1",{"op":"upsert","id":"a","row":{"x":1}}),("2",{"op":"upsert","id":"b","row":{"x":2}}),("3",{"op":"delete","id":"a"})])
            self.assertEqual(e.consume("cdc",apply_cdc)["state"],{"s:b":{"x":2}})
    def test_manifest(self):
        key=b"a"*32;rec=signed_manifest("plugin","1",b"data",key)
        self.assertTrue(verify_manifest(rec,b"data",key));self.assertFalse(verify_manifest(rec,b"changed",key));self.assertFalse(verify_manifest(rec,b"data",b"b"*32))
        rec["payload"]["version"]="2";self.assertFalse(verify_manifest(rec,b"data",key))
        self.assertFalse(readiness({})["ready"]);self.assertEqual(len(ConnectorRegistry.local().manifest()),2)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"test";p.write_bytes(b"abc");self.assertEqual(stable_file_snapshot(p)["data"],b"abc")
    def test_neighborhood_stochastic(self):
        r=neighborhood_search([-3,-2,1],[0,1,0],A=[[1,1,1]],b=[1],neighborhood=3,iterations=2,seed=0)
        self.assertEqual(r["assignment"],[1,0,0]);self.assertTrue(all(a>=b for a,b in zip(r["history"],r["history"][1:])))
        r=stochastic_binary([[1,5],[5,1]],[.8,.2],A=[[-1,-1]],b=[-1])
        self.assertEqual(r["assignment"],[1,0]);self.assertAlmostEqual(r["expected_cost"],1.8)
    def test_tensor_structured(self):
        from scipy.linalg import circulant,toeplitz
        rng=np.random.default_rng(1);a=rng.normal(size=(4,3,2));core,fs,meta=tucker(a,[4,3,2])
        np.testing.assert_allclose(tucker_reconstruct(core,fs),a,atol=1e-12)
        c=np.array([1,2,3]);v=np.array([.3,.7,.4]);np.testing.assert_allclose(circulant_matvec(c,v),circulant(c)@v)
        b=np.array([1,5,6,7]);v=np.arange(4);np.testing.assert_allclose(toeplitz_matvec(c,b,v),toeplitz(c,b)@v,atol=1e-12)
    def test_qml(self):
        cs=[CircuitIR(1).ry(x,0) for x in (0,.5,1.)];x=projected_features(cs,[PauliSum(1,{"Z":1})]);np.testing.assert_allclose(x[:,0],np.cos([0,.5,1]))
        k=projected_kernel(x);np.testing.assert_allclose(k.diagonal(),1)
        self.assertAlmostEqual(kernel_alignment(np.array([[1,-1],[-1,1]]),[1,-1]),1)
        r=adaptive_expectation(lambda n:np.ones(n),half_width=.5,max_shots=1000,batch=100);self.assertEqual(r["expectation"],1);self.assertTrue(r["target_met"])

class Industry(unittest.TestCase):
    def test_models(self):
        fixtures=[
        ("energy.unit_commitment",dict(demand=[2,3],max_output=[4],min_output=[1],running_cost=[1],startup_cost=[2],variable_cost=[1],initial_on=[0]),9),
        ("retail.promotion_planning",dict(incremental_value=[5,6,4],campaign_cost=[1,2,1],budget=2,product_group=["a","a","b"]),9),
        ("agriculture.irrigation_scheduling",dict(benefit_per_unit=[[4,1],[2,3]],water_available=[2,2],min_water=[1,1],max_water=[[2,2],[2,2]],total_water=3),11),
        ("finance.collateral_allocation",dict(asset_inventory=[3,4],required_value=[2],eligible_value=[[1],[.5]],unit_cost=[[1],[2]]),2),
        ("logistics.network_design",dict(demand=[2],site_capacity=[4,4],unit_cost=[[1],[3]],opening_cost=[2,0]),4),
        ("aerospace.maintenance_planning",dict(duration=[1,1],slot_cost=[[1,2],[1,3]],slot_capacity=[1,1],earliest_start=[0,0],latest_finish=[2,2]),3),
        ("security.pqc_migration_planning",dict(duration=[1,1],slot_cost=[[1,2],[1,3]],slot_capacity=[1,1],earliest_start=[0,0],latest_finish=[2,2]),3),
        ]
        for name,p,obj in fixtures:
            with self.subTest(name=name):
                r=sq.run(name,**p);self.assertTrue(r.feasible);self.assertAlmostEqual(r.objective,obj)

class ExtraExecution(unittest.TestCase):
    def test_dd_encoding(self):
        from sansqrit.weighted_dd import encode_dd,decode_dd
        c=CircuitIR(6).h(0).cx(0,5).ry(.27,3);a=circuit_state(c)
        data=encode_dd(a);b=decode_dd(data)
        np.testing.assert_array_equal(a.to_dense(),b.to_dense());self.assertEqual(a.node_count,b.node_count)
        with self.assertRaises(ValidationError):decode_dd(data[:-1]+bytes([data[-1]^1]))
        with self.assertRaises(ResourceLimitExceeded):decode_dd(data,max_nodes=1)
    def test_batch(self):
        from sansqrit.batch_execution import run_batch
        cs=[CircuitIR(2).h(0).cx(0,1),CircuitIR(2).x(1)]
        self.assertEqual([r["counts"] for r in run_batch(cs,workers=1,seed=3)],[r["counts"] for r in run_batch(cs,workers=2,seed=3)])
    def test_gpu_refusal_or_sample(self):
        from sansqrit.gpu_typed import available
        if not available():
            with self.assertRaises(FeatureNotAvailableError):sq.Emulator().run(CircuitIR(1),backend="gpu")
        else:self.assertEqual(sq.Emulator().run(CircuitIR(1).x(0),backend="gpu",shots=4).counts,{"1":4})

class ExtraResearch(unittest.TestCase):
    def test_amplitude_mle(self):
        p=.23;c=CircuitIR(1).ry(2*np.arcsin(np.sqrt(p)),0)
        r=maximum_likelihood_amplitude(c,[1],shots=1500,seed=2)
        self.assertAlmostEqual(r["exact_preparation_probability"],p);self.assertLess(abs(r["probability"]-p),.02)
    def test_integrals(self):
        from sansqrit.quantum.chemistry import molecular_terms
        r=molecular_terms(np.diag([1,2]),np.zeros((2,2,2,2)),constant=.5)
        self.assertEqual(r["units"],"hartree");self.assertAlmostEqual(fci(2,1,r["terms"])["ground_energy"],1.5)
    def test_projected_experiment(self):
        from sansqrit.ml_tools import projected_experiment
        X=np.arange(30).reshape(-1,1)/10;y=np.array([0]*15+[1]*15)
        r=projected_experiment(X,y,seed=2)
        self.assertEqual(r["circuit_evaluations"],30);self.assertFalse(set(r["split"]["train"])&set(r["split"]["test"]));self.assertTrue(0<=r["projected_accuracy"]<=1)
