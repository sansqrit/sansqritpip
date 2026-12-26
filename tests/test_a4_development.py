from contextlib import closing
import unittest,tempfile
from pathlib import Path
from itertools import product
import numpy as np
from scipy.linalg import expm
import sansqrit as sq
from sansqrit.compiler import compile_circuit,CompilerTarget
from sansqrit.compiler_passes import CompilerPass,PassManager,schedule,single_qubit_euler,validate_target
from sansqrit.quantum.simulator import circuit_unitary
from sansqrit.quantum.advanced import *
from sansqrit.quantum.matrices import pauli_string_matrix
from sansqrit.errors import ValidationError,ResourceLimitExceeded,ExecutionModeError
from sansqrit.qml import QuantumKernelModel,angle_map,time_windows,project_kernel_psd

class MatrixTests(unittest.TestCase):
    def test_native_and_dispatch(self):
        rng=np.random.default_rng(31);eng=sq.MatrixEngine()
        for i in range(20):
            a=rng.normal(size=(7,6))+1j*rng.normal(size=(7,6));b=rng.normal(size=(6,8))+1j*rng.normal(size=(6,8))
            a[rng.random(a.shape)<.35]=0;b[rng.random(b.shape)<.35]=0
            A=sq.SparseMatrix.from_dense(a);B=sq.SparseMatrix.from_dense(b)
            p=eng.plan(A,B);coords,values=p.bind_values([v for _,_,v in A.entries],[v for _,_,v in B.entries])
            for (x,y),v in zip(coords,values):self.assertAlmostEqual(abs(v-(a@b)[x,y]),0,places=10)
            for method in ["formula","dense","csr","auto"]:
                output,_=eng.multiply_adaptive(A,B,method=method)
                np.testing.assert_allclose(output.to_dense(),a@b,atol=1e-11)
            self.assertAlmostEqual(abs(p.selected(A,B,[(0,0)])[0,0]-(a@b)[0,0]),0,places=10)
    def test_big_coordinates(self):
        N=1<<500;A=sq.SparseMatrix.from_entries((N,N),{(N-1,22):2j});B=sq.SparseMatrix.from_entries((N,N),{(22,N-2):3})
        eng=sq.MatrixEngine();p=eng.plan(A,B)
        self.assertEqual(p.bind_values([3j],[5])[1][0],15j)
        self.assertEqual(p.fingerprint(),eng.plan(A,B).fingerprint())
        out,kind=eng.multiply_adaptive(A,B)
        self.assertEqual(kind,"formula");self.assertEqual(out.entries,((N-1,N-2,6j),))
        with self.assertRaises(ResourceLimitExceeded):eng.multiply_adaptive(A,B,method="csr")
    def test_matrix_chain(self):
        rng=np.random.default_rng(6);f=[rng.normal(size=(10,2)),rng.normal(size=(2,20)),rng.normal(size=(20,3))]
        out,trace=sq.MatrixEngine().multiply_chain([sq.SparseMatrix.from_dense(a) for a in f])
        np.testing.assert_allclose(out.to_dense(),f[0]@f[1]@f[2],atol=1e-10)
        self.assertEqual(trace["estimated_dense_scalar_products"],180)
    def test_plan_persistence(self):
        import sqlite3
        A=sq.SparseMatrix.from_dense([[1,2],[3,4]]);B=sq.SparseMatrix.from_dense([[5,6],[7,8]])
        plan=sq.MatrixEngine().plan(A,B)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"plans.sqlite";store=sq.FormulaStore(path);key=store.put(plan)
            self.assertEqual(store.put(plan),key)
            restored=sq.FormulaStore(path).get(key)
            np.testing.assert_allclose(restored.evaluate_native(A,B).to_dense(),A.to_dense()@B.to_dense())
            with closing(sqlite3.connect(path)) as c, c:c.execute("UPDATE formula_plans SET payload=?",(b"bad",))
            with self.assertRaises(ValidationError):store.get(key)
    def test_factorized_500(self):
        c=sq.CircuitIR(500)
        for q in range(500):c.h(q)
        out=sq.Emulator().run(c,shots=12,seed=6)
        self.assertEqual(out.backend,"matrix-product")
        self.assertEqual(sum(out.counts.values()),12)
        self.assertTrue(all(len(k)==500 for k in out.counts))
        c2=sq.CircuitIR(2).x(0).swap(0,1)
        self.assertEqual(sq.Emulator().run(c2,backend="product",shots=10).counts,{"10":10})
    def test_tensor_and_empty(self):
        e=sq.MatrixEngine();a=sq.SparseMatrix.from_dense([[1,0],[0,2]])
        np.testing.assert_allclose(e.tensor_product(a,a).to_dense(),np.kron(a.to_dense(),a.to_dense()))
        b=sq.SparseMatrix.from_dense(np.zeros((2,2)))
        self.assertEqual(e.plan(a,b).bind_values([1,2],[])[1].size,0)
        self.assertEqual(e.multiply_adaptive(a,b,method="csr")[0].nnz,0)

class CompilerTests(unittest.TestCase):
    def test_decompose_and_direction(self):
        target=CompilerTarget(coupling=((0,1),(1,2)),basis=frozenset({"H","T","Tdg","CNOT"}),directed=True)
        for name in ["Toffoli","CCZ","Fredkin"]:
            c=sq.CircuitIR(3);c.append(name,[0,1,2]);r=compile_circuit(c,target=target,verify=True)
            self.assertTrue(validate_target(r.circuit,target))
            self.assertEqual(r.verification,"exact_unitary")
    def test_euler(self):
        rng=np.random.default_rng(1)
        for i in range(12):
            u=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))[0]
            p,t,f,l=single_qubit_euler(u);c=sq.CircuitIR(1).u(t,f,l,0);c.global_phase=p
            np.testing.assert_allclose(circuit_unitary(c),u,atol=1e-10)
            src=sq.CircuitIR(1).unitary(u,[0])
            compile_circuit(src,target=CompilerTarget(basis=frozenset({"U3"})),verify=True)
    def test_pass_schedule_artifact(self):
        c=sq.CircuitIR(2).h(0).x(1).cx(0,1)
        out,trace=PassManager([CompilerPass("identity",lambda a:a,postcondition=lambda a:len(a)==3)]).run(c)
        self.assertEqual(trace[0]["after"],3)
        with self.assertRaises(ValidationError):PassManager([CompilerPass("bad",lambda a:a,postcondition=lambda a:False)]).run(c)
        for mode in ("asap","alap"):
            report=schedule(out,{"H":2,"X":1,"CNOT":4},method=mode)
            self.assertEqual(report["makespan"],6)
            for row in report["instructions"]:
                for p in row["parents"]:
                    parent=report["instructions"][p];self.assertGreaterEqual(row["start"],parent["start"]+parent["duration"])
        r=compile_circuit(c,verify=True);self.assertEqual(len(r.manifest()["circuit_digest"]),64);self.assertIn("digraph",r.export("dot"))

class QuantumTests(unittest.TestCase):
    def test_pauli_and_trotter(self):
        for p in ["XI","YZ","IZ","II","YX"]:
            np.testing.assert_allclose(circuit_unitary(pauli_evolution(p,.37)),expm(-.37j*pauli_string_matrix(p)),atol=1e-10)
        h=PauliSum(2,{"XI":.7,"ZZ":.5,"II":.1})
        exact=expm(-1j*.9*h.to_matrix()) if hasattr(h,"to_matrix") else expm(-1j*.9*sum(v*pauli_string_matrix(k) for k,v in h.terms.items()))
        a=circuit_unitary(trotter_evolution(h,.9,steps=1));b=circuit_unitary(trotter_evolution(h,.9,steps=8,order=2))
        self.assertLess(np.linalg.norm(b-exact),np.linalg.norm(a-exact))
    def test_tomography_and_shadows(self):
        c=sq.CircuitIR(2).h(0).cx(0,1)
        res=state_tomography(c,shots=1000,seed=6);rho=res["density"];v=np.array([1,0,0,1])/np.sqrt(2)
        self.assertGreater(np.real(v@rho@v),.94);self.assertGreaterEqual(np.linalg.eigvalsh(rho).min(),-1e-10)
        shadow=classical_shadows(c,["XX","YY","ZZ","ZI"],shots=6000,seed=9)
        for p,target in {"XX":1,"YY":-1,"ZZ":1,"ZI":0}.items():self.assertLess(abs(shadow[p]["mean"]-target),.18)
    def test_adjoint_gradient_and_noise(self):
        from sansqrit.quantum.gradients import parameter_shift_gradient
        theta=sq.Parameter("t");phi=sq.Parameter("p");c=sq.CircuitIR(2).ry(theta,0).cx(0,1).rz(2*theta+phi,1).rx(phi,0).p(theta,1)
        obs=PauliSum(2,{"ZI":.4,"XX":.7})
        np.testing.assert_allclose(adjoint_gradient(c,obs,[.4,.6]).gradient,parameter_shift_gradient(c,obs,[.4,.6]).gradient,atol=1e-8)
        c=sq.CircuitIR(1).x(0)
        out=noisy_density(c,amplitude_damping=.25)
        np.testing.assert_allclose(out["probabilities"],[.25,.75]);self.assertAlmostEqual(out["trace"],1)
    def test_mitigation_and_walk(self):
        calibr=np.array([[.9,.2],[.1,.8]]);p=np.array([.75,.25])
        np.testing.assert_allclose(mitigate_readout(calibr@p,calibr)["probabilities"],p)
        with self.assertRaises(ValidationError):mitigate_readout([.5,.5],[[.5,.5],[.5,.5]])
        self.assertAlmostEqual(zero_noise_extrapolation([1,2,3],[.8,.6,.4])["estimate"],1)
        np.testing.assert_allclose(continuous_quantum_walk([[0,1],[1,0]],np.pi/2)["probabilities"],[0,1],atol=1e-10)

class MLTests(unittest.TestCase):
    def test_model_and_utils(self):
        X=[[0],[.1],[1],[1.1]];y=[0,0,1,1]
        m=QuantumKernelModel().fit(X,y);np.testing.assert_array_equal(m.predict(X),y)
        self.assertEqual(len(QuantumKernelModel(task="regression").fit(X,[0,.1,1,1.1]).predict([[.5]])),1)
        self.assertEqual(len(angle_map([.1,.2],reps=2)),6)
        x,y=time_windows(np.arange(10),3,2);np.testing.assert_array_equal(x[0],[0,1,2]);self.assertEqual(y[0],4)
        self.assertGreaterEqual(np.linalg.eigvalsh(project_kernel_psd([[1,2],[2,1]])["matrix"]).min(),-1e-10)
    def test_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            store=sq.CheckpointStore(Path(d)/"cp.sqlite")
            self.assertTrue(store.commit("stream",5,"a"))
            self.assertFalse(store.commit("stream",5,"a"))
            self.assertTrue(store.commit("stream",7,"b",expected=5))
            self.assertEqual(sq.CheckpointStore(Path(d)/"cp.sqlite").read("stream"),(7,"b"))
            with self.assertRaises(ValidationError):store.commit("stream",6,"c",expected=7)

class IndustryTests(unittest.TestCase):
    def test_all_new_models(self):
        from sansqrit.decision.industry_models import MODELS
        fixtures={
          "selection":({"values":[5,8,4],"resource_use":[[1,2,1]],"capacities":[2]},9),
          "assignment":({"costs":[[1,10],[10,2]],"task_load":[1,1],"worker_capacity":[1,1]},3),
          "blend":({"costs":[1,2],"quality":[[0,1]],"quality_min":[.5],"quality_max":[1],"total":10,"available":[10,10]},15),
          "coverage":({"coverage":[[1,0],[0,1]],"costs":[1,1],"weights":[2,3],"budget":1},3),
          "lot":({"demand":[1,1],"unit_cost":[1,1],"holding_cost":[0,0],"capacity":[2,2],"setup_cost":[2,2]},4),
          "storage":({"prices":[1,5],"capacity":1,"power_limit":1,"initial_energy":0},4),
          "coloring":({"vertices":2,"channels":2,"interference_edges":[[0,1]],"channel_values":[[3,1],[3,2]]},5)}
        for name,rid,_,builder,_ in MODELS:
            data,want=fixtures[builder.__name__]
            result=sq.run(name,**data)
            self.assertAlmostEqual(result.objective,want)
            self.assertTrue(result.passport.verified)
        with self.assertRaises(ExecutionModeError):sq.run("retail.assortment_optimization",**fixtures["selection"][0],mode="simulator")
if __name__=="__main__":unittest.main()
