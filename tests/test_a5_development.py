"""Executable Alpha 5 regression suite, dependency-light unittest."""
from contextlib import closing
import unittest, tempfile, sqlite3
from pathlib import Path
import numpy as np
import sansqrit as sq
from sansqrit.errors import ValidationError,ResourceLimitExceeded
from sansqrit.quantum import *
from sansqrit.quantum.information import density
from sansqrit.quantum.matrices import pauli_string_matrix
from sansqrit.matrix_codec import scalar_dictionary,restore_scalars,encode_matrix,decode_matrix,multiply_encoded
from sansqrit.tensor_tools import tensor_train,reconstruct_train,kron_apply,kron_entry
from sansqrit.compiler_passes import commute_cancel,compress_single_qubit,linear_map,synthesize_linear
from sansqrit.device_profile import thermal_relaxation
from sansqrit.data_flows import sqlite_batches
from sansqrit.optimization_tools import binary_frontier,robust_binary,repair_binary
from sansqrit.ml_tools import split_indices,Standardizer,nystrom_features,amplitude_circuit

class FactorCodec(unittest.TestCase):
    def test_bell_500(self):
        c=sq.CircuitIR(500)
        for q in range(0,500,2):c.h(q).cx(q,q+1)
        r=sq.Emulator().run(c,shots=30,seed=5)
        self.assertEqual(r.backend,"matrix-factor");self.assertEqual(r.metadata["stored_amplitudes"],1000)
        self.assertTrue(all(all(k[i]==k[i+1] for i in range(0,500,2)) for k in r.counts))
    def test_factor_against_dense(self):
        rng=np.random.default_rng(83)
        for j in range(12):
            c=CircuitIR(6)
            for q in range(6):c.ry(float(rng.normal()),q)
            c.cx(0,3).cx(1,5).swap(2,5).cx(2,4).rz(.7,0).swap(1,3);c.global_phase=.6
            f=sq.FactorState.from_circuit(c)
            np.testing.assert_allclose([f.amplitude(i) for i in range(64)],StatevectorSimulator().statevector(c),atol=1e-12)
    def test_factor_refusal(self):
        c=CircuitIR(15).h(0)
        for q in range(1,15):c.cx(0,q)
        with self.assertRaises(ResourceLimitExceeded):sq.FactorState.from_circuit(c)
    def test_scalar_signed_zero(self):
        a=np.array([complex(-0.,0.),complex(0.,-0.),complex(0.,0.),complex(-0.,0.)],dtype='<c16')
        table,ids=scalar_dictionary(a);self.assertEqual(len(table),3);self.assertEqual(restore_scalars(table,ids).tobytes(),a.tobytes())
        with self.assertRaises(ValidationError):scalar_dictionary([float('nan')])
    def test_codec_wide(self):
        n=1<<500;a=sq.SparseMatrix.from_entries((n,n),{(0,0):1,(n-1,n-1):2,(n-2,4):2})
        self.assertEqual(decode_matrix(encode_matrix(a)),a)
        b=encode_matrix(a); bad=b[:-1]+bytes([b[-1]^1])
        with self.assertRaises(ValidationError):decode_matrix(bad)
        with self.assertRaises(ValidationError):decode_matrix(b[:-1])
    def test_codec_dictionary_and_multiply(self):
        a=sq.SparseMatrix.from_dense(np.eye(20));b=encode_matrix(a)
        self.assertEqual(decode_matrix(b),a);self.assertEqual(decode_matrix(multiply_encoded(b,b)),a)
        with self.assertRaises(ResourceLimitExceeded):decode_matrix(b,max_entries=2)
    def test_tensor_train(self):
        rng=np.random.default_rng(32);a=rng.normal(size=(3,4,5))+1j*rng.normal(size=(3,4,5))
        cores,meta=tensor_train(a);np.testing.assert_allclose(reconstruct_train(cores),a,atol=1e-12)
        cores,meta=tensor_train(a,max_rank=2)
        self.assertLessEqual(np.linalg.norm(reconstruct_train(cores)-a),meta["discarded_frobenius_bound"]+1e-10)
    def test_kron(self):
        a=np.array([[1,2],[3,4]]);b=np.array([[0,1],[1,0]]);v=np.arange(4)
        np.testing.assert_allclose(kron_apply([a,b],v),np.kron(a,b)@v)
        self.assertEqual(kron_entry([b]*500,0,(1<<500)-1),1)
    def test_dag(self):
        d=sq.AmplitudeDAG.uniform(500);self.assertEqual(len(d.nodes),501);self.assertAlmostEqual(d.norm_squared(),1)
        self.assertEqual(sum(d.sample(20,0).values()),20)
        a=np.array([1,0,0,1])/np.sqrt(2);d=sq.AmplitudeDAG.from_dense(a)
        np.testing.assert_array_equal([d.amplitude(i) for i in range(4)],a);self.assertEqual(set(d.sample(100,0)),{"00","11"})

class QuantumResearch(unittest.TestCase):
    def test_bell_information(self):
        v=np.array([1,0,0,1])/np.sqrt(2)
        np.testing.assert_allclose(partial_trace(v,[0]),np.eye(2)/2)
        self.assertAlmostEqual(entropy(partial_trace(v,[0])),1)
        self.assertAlmostEqual(mutual_information(v,[0],[1]),2)
        self.assertAlmostEqual(concurrence(v),1);self.assertAlmostEqual(negativity(v,[1]),.5)
        self.assertAlmostEqual(mutual_information([1,0,0,0],[0],[1]),0)
    def test_fidelity_schmidt(self):
        self.assertAlmostEqual(fidelity([1,0],[0,1]),0)
        self.assertAlmostEqual(fidelity([1,0],[1,0]),1)
        rng=np.random.default_rng(13);v=rng.normal(size=8)+1j*rng.normal(size=8);v/=np.linalg.norm(v)
        u,s,vh=schmidt(v,[2,1]);np.testing.assert_allclose((u*s)@vh,v.reshape(4,2),atol=1e-12)
    def test_channel_roundtrip(self):
        k=amplitude_damping(.3);j=kraus_to_choi(k);k2=choi_to_kraus(j)
        np.testing.assert_allclose(kraus_to_choi(k2),j,atol=1e-12)
        np.testing.assert_allclose(apply_channel([0,1],k2),np.diag([.3,.7]),atol=1e-12)
        self.assertAlmostEqual(process_fidelity(j,j),1,places=7)
        labels,m=pauli_transfer([np.eye(2)]);self.assertEqual(labels,list("IXYZ"));np.testing.assert_allclose(m,np.eye(4))
        with self.assertRaises(ValidationError):kraus_to_choi([np.eye(2)*2])
    def test_lindblad_relaxation(self):
        g=.4;t=1.5;L=np.array([[0,np.sqrt(g)],[0,0]])
        out=lindblad([0,1],np.zeros((2,2)),[L],t)
        np.testing.assert_allclose(out,np.diag([1-np.exp(-g*t),np.exp(-g*t)]),atol=1e-12)
        k=thermal_relaxation(1,2,3);out=apply_channel([1/np.sqrt(2)]*2,k);self.assertAlmostEqual(out[0,1].real,.5*np.exp(-1/3))
    def test_operator(self):
        a={"XX":2,"IZ":3};b={"YX":1,"ZI":4};v=operator_product(a,b)
        dense=lambda p:sum(x*pauli_string_matrix(k) for k,x in p.items())
        np.testing.assert_allclose(dense(v),dense(a)@dense(b))
        np.testing.assert_allclose(dense(commutator(a,b)),dense(a)@dense(b)-dense(b)@dense(a))
        np.testing.assert_allclose(povm_probabilities([1,0],[np.diag([1,0]),np.diag([0,1])]),[1,0])
    def test_derivatives(self):
        t=Parameter("theta");c=CircuitIR(1).ry(t,0);z=PauliSum(1,{"Z":1})
        self.assertAlmostEqual(gradient(c,z,[.4]).gradient[0],-np.sin(.4),places=8)
        self.assertAlmostEqual(hessian(c,z,[.4])["hessian"][0,0],-np.cos(.4),places=6)
        self.assertAlmostEqual(jacobian(c,[z,z],[.4])["jacobian"][1,0],-np.sin(.4),places=8)
        self.assertAlmostEqual(quantum_metric(c,[.4])["metric"][0,0],.25,places=7)
        self.assertAlmostEqual(natural_gradient(c,z,[.4],regularization=.1)["direction"][0],-np.sin(.4)/.35,places=6)
    def test_oracle_and_increment(self):
        self.assertEqual(deutsch_jozsa_table([0,1,1,0])["answer"],"balanced")
        self.assertEqual(deutsch_jozsa_table([1]*4)["answer"],"constant")
        for amt in range(8):
            u=circuit_unitary(increment(3,amt))
            self.assertEqual(list(np.argmax(abs(u),axis=0)),[(i+amt)%8 for i in range(8)])
    def test_protocol(self):
        self.assertAlmostEqual(entanglement_swapping()["bell_fidelity"],1)
        r=repetition_experiment(3,.1,trials=20000,seed=3)
        self.assertAlmostEqual(r["ideal_binomial_reference"],.028)
        self.assertLess(abs(r["logical_error_rate"]-.028),.006)

class CompilerData(unittest.TestCase):
    def test_cancel_and_fence(self):
        c=CircuitIR(3).h(0).x(1).h(0)
        a=sq.compile_circuit(c,verify=True);self.assertEqual(len(a.circuit),1)
        c=CircuitIR(2).h(0).cx(0,1).h(0);self.assertEqual(len(commute_cancel(c)),3)
        self.assertEqual(a.manifest(),sq.compile_circuit(CircuitIR(3).h(0).x(1).h(0),verify=True).manifest())
    def test_fusion_and_linear(self):
        c=CircuitIR(2).rx(.2,0).h(0).rz(.7,0).cx(0,1).ry(.3,1).x(1)
        a=compress_single_qubit(c);self.assertLess(len(a),len(c));self.assertTrue(equivalent(c,a,up_to_global_phase=False))
        rng=np.random.default_rng(42)
        for _ in range(12):
            c=CircuitIR(5)
            for __ in range(20):
                x,y=map(int,rng.choice(5,2,replace=False));c.cx(x,y)
            a=linear_map(c);np.testing.assert_array_equal(linear_map(synthesize_linear(a)),a)
    def test_reset_and_condition(self):
        c=CircuitIR(1).x(0).reset(0);self.assertEqual(sq.Emulator().run(c,shots=10).counts,{"0":10})
        c=CircuitIR(1,1);c.append("X",[0],condition=(0,0));c.measure(0,0)
        self.assertEqual(sq.Emulator().run(c,shots=10).counts,{"1":10})
    def test_device(self):
        d=sq.DeviceProfile("synthetic",2,("H","CNOT"),((0,1),),{"H":1e-9,"CNOT":2e-9},(1.,1.),(1.,1.))
        p=sq.DeviceProfile.from_json(d.to_json());a=p.compile(CircuitIR(2).h(0).cx(0,1),verify=True)
        self.assertAlmostEqual(p.timing(a)["makespan"],3e-9)
        with self.assertRaises(ValidationError):sq.DeviceProfile("bad",1,("H",),(),{"H":1.},(1.,),(3.,))
    def test_transform_sql(self):
        plan=sq.TransformPlan(({"op":"scale","field":"x","factor":2},{"op":"rename","mapping":{"x":"y"}}))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"data.db"
            with closing(sqlite3.connect(p)) as c, c:c.execute("create table a(x)");c.executemany("insert into a values(?)",[(1,),(2,)])
            b=list(sqlite_batches(p,"select x from a order by x",batch_size=1))
            r=sq.TransformPlan.from_json(plan.to_json()).apply(x for batch in b for x in batch)
            self.assertEqual(r,[{"y":2.},{"y":4.}])
            with self.assertRaises(sqlite3.DatabaseError):list(sqlite_batches(p,"delete from a"))
    def test_event_windows(self):
        w=sq.EventWindows(10,max_events=3);w.add("b",9,2);w.add("a",1,4);self.assertFalse(w.add("a",1,4))
        self.assertEqual(w.advance(10)[0]["sum"],6)
        with self.assertRaises(ValidationError):w.add("late",3,1)
        w.add("c",11,6)
        with self.assertRaises(ResourceLimitExceeded):w.add("d",12,1)
    def test_robust_repair(self):
        r=robust_binary([[1,5],[5,1]],A=[[-1,-1]],b=[-1])
        self.assertEqual(r["worst_cost"],5);self.assertEqual(sum(r["assignment"]),1)
        a=repair_binary([2,1],[1,1],A=[[1,1]],b=[1],fixed={0:0})
        self.assertEqual(a["assignment"],[0,1]);self.assertEqual(a["changes"],1)
        r=binary_frontier([[1,-1],[-1,1]])
        self.assertEqual(len(r["frontier"]),3)
    def test_ml(self):
        s=split_indices(12,groups=np.repeat(np.arange(6),2),seed=4)
        self.assertFalse(set(s["train"]//2)&set(s["test"]//2))
        s=split_indices(12,temporal=True);self.assertLess(max(s["train"]),min(s["validation"]))
        x=Standardizer().fit([[1,2],[3,2]]);y=Standardizer.from_dict(x.to_dict());np.testing.assert_allclose(y.transform([[3,2]]),[[1,0]])
        W=np.array([[1,.25],[.25,1]]);f=nystrom_features(W,W);np.testing.assert_allclose(f@f.T,W,atol=1e-12)
        v=np.array([1,2,3,4],float);np.testing.assert_allclose(abs(StatevectorSimulator().statevector(amplitude_circuit(v))),v/np.linalg.norm(v))

class ReleaseAndIndustry(unittest.TestCase):
    def test_compiled_artifact(self):
        from sansqrit.quantum import ghz_circuit,qft_circuit,bell_circuit
        for c in (bell_circuit(),ghz_circuit(4),qft_circuit(3),CircuitIR(1).x(0).reset(0)):
            a=sq.compile_circuit(c);r=a.run(shots=8,seed=0);self.assertEqual(sum(r.counts.values()),8)
    def test_code_generation(self):
        import contextlib,io
        text=sq.generate_code("optimization.knapsack",values=[6,5,4],weights=[3,2,2],capacity=4,max_cost=0,seed=23)
        ns={}
        with contextlib.redirect_stdout(io.StringIO()):exec(compile(text,"generated","exec"),ns)
        self.assertEqual(ns["result"].objective,9)
        t=sq.generate_code("optimization.knapsack",{"values":[6,5],"weights":[2,3],"capacity":4,"extra":None})
        compile(t,"generated","exec")
    def test_models(self):
        fixtures=[
        ("agriculture.crop_planning",dict(profit_per_area=[5,2],max_area=[4,4],water_per_area=[2,1],labor_per_area=[1,1],land=3,water=4,labor=3),10),
        ("mobility.charging_coordination",dict(price=[1,4],energy_required=[2,2],available_energy=[[2,2],[2,2]],site_capacity=[3,3]),7),
        ("health.clinical_trial_site_allocation",dict(setup_cost=[5,2],cost_per_participant=[1,3],site_capacity=[4,4],min_enrollment=[1,1],total_enrollment=4),9),
        ("aerospace.aircraft_cargo_loading",dict(value=[4,6,5],mass=[2,3,2],volume=[3,2,2],mass_capacity=4,volume_capacity=5),9),
        ("technology.advertising_allocation",dict(return_per_spend=[4,2],min_spend=[0,1],max_spend=[3,4],budget=4),14)]
        for name,inputs,objective in fixtures:
            with self.subTest(name=name):
                r=sq.run(name,**inputs);self.assertTrue(r.feasible);self.assertAlmostEqual(r.objective,objective)

class ExportTests(unittest.TestCase):
    def test_sdk_source(self):
        import ast
        c=CircuitIR(2).h(0).cx(0,1)
        a=sq.compile_circuit(c)
        for fmt in ("qiskit-py","cirq-py"):
            node=ast.parse(a.export(fmt))
            value=node.body[-1].value.args[0].value
            self.assertTrue(equivalent(c,CircuitIR.from_qasm(value),up_to_global_phase=False))
