import unittest,math,copy,time,threading
import numpy as np
from sansqrit.errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from sansqrit.quantum.circuit_ir import CircuitIR,bell_circuit
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.simulator import StatevectorSimulator
from sansqrit.compiler_a10 import semantic_check
from sansqrit.chemistry_a17 import *
from sansqrit.compiler_a17 import *
from sansqrit.execution_a17 import *
from sansqrit.science_a17 import *
from sansqrit.research_a17 import *
from sansqrit.qec_a17 import *
from sansqrit.matrix_a17 import *
from sansqrit.business_a17 import *
from sansqrit.problem.ir import ProblemIR
from sansqrit.emulator import Emulator

class Chemistry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.m=h2_model()
    def test_h2_energy(self):
        m=self.m;self.assertAlmostEqual(m["rhf_energy"],-1.1167593,places=6);self.assertAlmostEqual(m["fci_energy"],-1.1372838,places=6)
        self.assertEqual(m["energy_units"],"hartree");self.assertEqual(m["electrons"],2)
        H=m["qubit_hamiltonian"].to_matrix();ix=m["sector_basis"]
        np.testing.assert_allclose(np.linalg.eigvalsh(H[np.ix_(ix,ix)]),m["sector_energies"],atol=1e-10)
        self.assertAlmostEqual(m["constant_in_terms"],m["nuclear_repulsion"])
    def test_bohr(self):
        self.assertAlmostEqual(h2_model(.74/BOHR_ANGSTROM,units="bohr")["fci_energy"],self.m["fci_energy"],places=10)
        with self.assertRaises(ValidationError):h2_model(-.7)
    def test_integral_symmetries(self):
        I=self.m["integrals"];g=I["eri"]
        np.testing.assert_allclose(np.diag(I["overlap"]),1,atol=1e-10)
        np.testing.assert_allclose(g,g.transpose(2,3,0,1),atol=1e-10)
        np.testing.assert_allclose(g,g.transpose(1,0,2,3),atol=1e-10)
    def test_response(self):
        for p in ("distance","exponent","coefficient"):
            r=h2_response(parameter=p);self.assertLess(r["absolute_error"],1e-6)
    def test_dipole(self):
        m=self.m;self.assertLess(np.linalg.norm(m["dipole_au"]),1e-10)
        psi=np.eye(16)[:,3]
        np.testing.assert_allclose([o.expectation(psi) for o in h2_dipole_operators(m)],m["dipole_au"],atol=1e-10)
    def test_mapping(self):
        m=self.m;H=m["qubit_hamiltonian"].to_matrix()
        for e in ("parity","fenwick"):
            r=fermion_encoding(4,m["fermionic_terms"],encoding=e);U=r["encoding_circuit"].unitary_matrix()
            np.testing.assert_allclose(r["hamiltonian"].to_matrix(),U@H@U.conj().T,atol=1e-10)
            np.testing.assert_allclose(np.linalg.eigvalsh(r["hamiltonian"].to_matrix()),np.linalg.eigvalsh(H),atol=1e-10)
    def test_active(self):
        m=self.m;r=active_sector(4,2,m["fermionic_terms"],active=[2,3],frozen_occupied=[0,1])
        self.assertEqual(r["active_electrons"],0);self.assertAlmostEqual(r["ground_energy"],m["rhf_energy"],places=9)
        a=active_sector(4,2,m["fermionic_terms"],active=range(4))
        self.assertAlmostEqual(a["ground_energy"],m["fci_energy"],places=9)
        with self.assertRaises(ValidationError):active_sector(4,2,m["fermionic_terms"],active=[0],frozen_occupied=[0])
    def test_xyz_sdf(self):
        x="2\nhydrogen\nH 0 0 -0.37\nH 0 0 0.37"
        self.assertAlmostEqual(h2_from_xyz(x)["fci_energy"],self.m["fci_energy"],places=10)
        sdf="H2\nlocal\n\n  2  1  0  0  0  0            999 V2000\n"
        for z in (-.37,.37):sdf+=f"{0.:10.4f}{0.:10.4f}{z:10.4f} H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        sdf+="  1  2  1  0  0  0  0\nM  END\n$$$$\n"
        self.assertAlmostEqual(h2_from_sdf(sdf)["fci_energy"],self.m["fci_energy"],places=10)
        with self.assertRaises(ValidationError):h2_from_sdf(sdf.replace("M  END","M  CHG"))

class Compiler(unittest.TestCase):
    def test_presets(self):
        c=CircuitIR(3).h(0).h(0).cx(0,1).cx(0,1).rz(.2,2)
        for level in range(4):
            r=optimized_candidates(c,level=level)
            self.assertTrue(semantic_check(c,r["selected"]["circuit"]))
            self.assertLessEqual(r["selected"]["metrics"]["gates"],len(c))
    def test_cost_front(self):
        rows=[{"name":"a","metrics":{"gates":4,"depth":1}},{"name":"b","metrics":{"gates":1,"depth":4}},{"name":"c","metrics":{"gates":5,"depth":5}}]
        self.assertEqual({r["name"] for r in pareto(rows,["gates","depth"])},{"a","b"})
        self.assertEqual(ranked(rows,{"depth":1})[0]["name"],"a")
        self.assertEqual(ranked(rows,{"gates":1})[0]["name"],"b")
    def test_schedule(self):
        c=CircuitIR(4).h(0).rz(.3,1).cz(1,2).rz(.1,2).cx(0,3).h(3)
        r=commuting_schedule(c);self.assertTrue(semantic_check(c,r["circuit"]));self.assertEqual(sorted(r["order"]),list(range(len(c))))
    def test_conditional_refused(self):
        c=CircuitIR(1,1);c.append("X",[0],condition=(0,1))
        with self.assertRaises(FeatureNotAvailableError):commuting_schedule(c)
    def test_permutation(self):
        c=CircuitIR(3,3).x(0).x(2).measure(0,2).measure(1,0).measure(2,1)
        r=permute_program(c,[2,0,1]);self.assertEqual(StatevectorSimulator(seed=3).run(c,100),StatevectorSimulator(seed=3).run(r["circuit"],100))
        self.assertEqual([i.clbits for i in r["circuit"] if i.name=="measure"],[(2,),(0,),(1,)])
    def test_visual(self):
        d={"schema":"sansqrit.canvas/1","qubits":2,"clbits":0,"operations":[{"id":"a","column":0,"gate":"H","wires":[0]},{"id":"b","column":1,"gate":"CNOT","wires":[0,1]}]}
        self.assertTrue(semantic_check(visual_program(d),bell_circuit()))
        d["operations"][1]["column"]=0
        with self.assertRaises(ValidationError):visual_program(d)
    def test_proof(self):
        c=CircuitIR(2).h(0).h(0);r=proof_record(c,CircuitIR(2))
        self.assertTrue(verify_proof(r));r["result_digest"]="bad";self.assertFalse(verify_proof(r))
        with self.assertRaises(ValidationError):proof_record(c,CircuitIR(2).x(0))
    def test_random_synthesis(self):
        rng=np.random.default_rng(84)
        for n in (1,2,2,2,3):
            d=1<<n;U,_=np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))
            r=givens_synthesis(U)
            np.testing.assert_allclose(r["circuit"].unitary_matrix(max_qubits=3),U,atol=1e-9)
            self.assertTrue(all(i.name in ("Rz","H","S","Sdg","CNOT") for i in r["circuit"]))
        with self.assertRaises(ValidationError):givens_synthesis(np.ones((4,4)))
    def test_block_candidates(self):
        rng=np.random.default_rng(89)
        for _ in range(6):
            U,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
            c=CircuitIR(2).append("unitary",[0,1],matrix=U).rz(.3,1).cx(0,1)
            r=optimized_candidates(c,weights={"gates":1.,"depth":.5})
            score=lambda row:row["metrics"]["gates"]+.5*row["metrics"]["depth"]
            self.assertLessEqual(score(r["selected"]),score(r["candidates"][0]));self.assertTrue(semantic_check(c,r["selected"]["circuit"]))
    def test_device(self):
        from sansqrit.device_profile import DeviceProfile
        from sansqrit.compiler_passes import validate_target
        for dev in (custom_device(4),custom_device(4,topology="grid",columns=2)):
            dev=DeviceProfile.from_json(dev.to_json());c=CircuitIR(4).h(0).cx(0,3)
            r=dev.compile(c,verify=True)
            self.assertTrue(semantic_check(c,r.circuit))
        with self.assertRaises(ValidationError):custom_device(4,error=1.5)
        with self.assertRaises(ValidationError):custom_device(4,t2=.1)
    def test_constant_folding(self):
        n={"op":"*","args":[{"op":"+","args":[2,3]},4]}
        self.assertEqual(simplify_classical(n)["expression"],20)
        bit={"bit":2};self.assertEqual(simplify_classical({"op":"and","args":[True,bit]})["expression"],bit)
        with self.assertRaises(ValidationError):simplify_classical({"op":"+","args":[True,3]})
    def test_pauli_frame(self):
        from sansqrit.compiler_a9 import PauliFrame
        c=CircuitIR(2).h(0).cx(0,1)
        frame=PauliFrame(2);frame.inject(0,"X");frame.propagate(c)
        # X on 0 conjugated by H then CX is Z on 0, no extra correction.
        self.assertEqual(frame.word,"ZI")

class Execution(unittest.TestCase):
    def test_preflight(self):
        with self.assertRaises(FeatureNotAvailableError):checked_preflight(CircuitIR(1).t(0),backend="stabilizer")
        with self.assertRaises(FeatureNotAvailableError):checked_preflight(bell_circuit(),backend="product")
        c=CircuitIR(6).append("MCX",list(range(6)))
        with self.assertRaises(ResourceLimitExceeded):checked_preflight(c,backend="dd")
    def test_select(self):
        c=bell_circuit();r=select_method(c,shots=200)
        self.assertEqual(r["selected"],"stabilizer")
        for backend in ("dense","sparse","stabilizer"):
            q=sample(c,backend=backend,shots=200)
            self.assertEqual(set(q["counts"]),{"00","11"})
    def test_observe(self):
        r=observe(bell_circuit(),PauliSum(2,{"ZZ":1,"XX":1}),shots=1000)
        self.assertAlmostEqual(r["value"],2.)
        self.assertEqual(r["total_measurements"],2000)
    def test_adaptive(self):
        r=adaptive_observe(CircuitIR(1).h(0),PauliSum(1,{"X":1,"Z":2}),total_shots=10000,seed=7)
        self.assertEqual(r["pilot_shots"]+r["final_shots"],10000);self.assertGreater(r["allocation"]["Z"],r["allocation"]["X"]);self.assertAlmostEqual(r["value"],1.,delta=.08)
        with self.assertRaises(ValidationError):adaptive_observe(CircuitIR(1),PauliSum(1,{"Z":1}),total_shots=2)
    def test_batch_lock(self):
        circuits=[bell_circuit(),CircuitIR(2).h(0)]
        a=batch_sample(circuits,workers=2,shots=100,seed=10)
        b=[sample(c,shots=100,seed=10+i) for i,c in enumerate(circuits)]
        self.assertEqual([r["counts"] for r in a],[r["counts"] for r in b])
        lock=lock_experiment(circuits[0],shots=100)
        self.assertTrue(replay_lock(lock)["matches"])
        lock["body"]["seed"]=5
        with self.assertRaises(ValidationError):replay_lock(lock)
    def test_jobs(self):
        entered=threading.Event();release=threading.Event()
        def mock(c,**kw):entered.set();release.wait(2);return {"counts":{"0":kw["shots"]}}
        with LocalJobs(workers=1,executor=mock) as svc:
            a=svc.submit(CircuitIR(1),shots=20);self.assertTrue(entered.wait(1))
            self.assertEqual(svc.get(a)["state"],"running")
            b=svc.submit(CircuitIR(1),shots=20);self.assertEqual(svc.get(b)["state"],"submitted")
            self.assertEqual(svc.cancel(b)["state"],"cancelled");svc.cancel(a);release.set()
            self.assertEqual(svc.wait(a)["state"],"cancelled");self.assertEqual(svc.wait(b)["state"],"cancelled")
        def fail(*a,**k):raise RuntimeError("internal")
        with LocalJobs(executor=fail) as svc:self.assertEqual(svc.wait(svc.submit(CircuitIR(1)))["state"],"failed")
        with LocalJobs() as svc:self.assertEqual(svc.wait(svc.submit(bell_circuit(),shots=32))["state"],"succeeded")

class Science(unittest.TestCase):
    def test_zne(self):
        c=CircuitIR(1).x(0);r=zne_experiment(c,PauliSum(1,{"Z":1}),p=.04,shots=20000,seed=0)
        self.assertLess(r["mitigated_error"],r["raw_error"]);self.assertEqual(r["total_shots"],60000)
        self.assertTrue(semantic_check(c,fold_global(c,5)))
    def test_symmetry(self):
        m=h2_model();H=m["qubit_hamiltonian"];mat=H.to_matrix();ix=m["sector_basis"];e,u=np.linalg.eigh(mat[np.ix_(ix,ix)])
        psi=np.zeros(16,complex);psi[ix]=u[:,0];rho=.85*np.outer(psi,psi.conj())+.15*np.outer(np.eye(16)[:,0],np.eye(16)[:,0])
        r=symmetry_energy(rho,H,particles=2,shots=20000,seed=3)
        self.assertAlmostEqual(r["exact_postselected"],m["fci_energy"],places=10);self.assertAlmostEqual(r["postselected_energy"],m["fci_energy"],places=10)
        self.assertAlmostEqual(r["discarded_fraction"],.15,delta=.02)
    def test_ft(self):
        L={"logical_qubits":2,"logical_operations":1000,"logical_depth":200,"t_count":500}
        A={"physical_error":.001,"threshold":.01,"target_failure":.0011,"prefactor":.1,"cycle_seconds":1e-6,"patch_factor":2,"cycles_per_logical_layer":1,"factory_physical_qubits":1000,"factory_t_per_cycle":.02,"factories":2}
        r=ft_estimate(L,A);self.assertEqual(r["distance"],9);self.assertEqual(r["physical_qubits"],2324);self.assertEqual(r["factory_cycles"],12500)
        import json
        self.assertEqual(ft_estimate(json.loads(json.dumps(L)),json.loads(json.dumps(A))),r)
        self.assertGreater(ft_sensitivity(L,A,[.001,.002])[1]["distance"],r["distance"])

class Research(unittest.TestCase):
    def test_path_sum(self):
        c=CircuitIR(4).h(0).cx(0,1).h(0).rz(.32,1).h(3).cx(3,2)
        r=path_sum(c);v=np.array([r["amplitudes"].get(i,0) for i in range(16)])
        psi=StatevectorSimulator(max_qubits=4).statevector(c)
        np.testing.assert_allclose(v,psi,atol=1e-10)
        self.assertAlmostEqual(weighted_probability(c,{0,2})["probability"],sum(abs(psi[i])**2 for i in (0,2)))
    def test_magic(self):
        self.assertAlmostEqual(stabilizer_renyi2(bell_circuit())["renyi2_bits"],0.,places=9)
        c=CircuitIR(1).h(0).t(0);self.assertAlmostEqual(stabilizer_renyi2(c)["renyi2_bits"],-math.log2(.75),places=8)
    def test_synthesis(self):
        r=shortest_reversible([0,1,3,2]);self.assertTrue(r["optimal_in_library"]);self.assertEqual(r["gate_count"],1)
        with self.assertRaises(ValidationError):shortest_reversible([0,0,1,2])
    def test_hoare(self):
        c=CircuitIR(2).cx(0,1)
        self.assertTrue(hoare_subspace(c,[0,1],[0,3])["valid"])
        self.assertFalse(hoare_subspace(c,[0,1],[0,1])["valid"])
    def test_uncompute(self):
        a=CircuitIR(2).cx(0,1);b=CircuitIR(2).z(1)
        r=uncompute(a,b,ancillas=[1]);self.assertTrue(r["proof"]["valid"])
        with self.assertRaises(ValidationError):uncompute(a,CircuitIR(2).x(1),ancillas=[1])
    def test_dem(self):
        d={"schema":"sansqrit.dem/1","detectors":2,"observables":1,"faults":[{"detectors":[0],"observables":[0],"probability":.01},{"detectors":[0,1],"observables":[],"probability":.01},{"detectors":[1],"observables":[],"probability":.01}]}
        r=graphlike_logical_error(parse_dem(dem_json(d)))
        self.assertTrue(r["found"]);self.assertEqual(r["weight"],3.)
        d["detectors"]=3;d["faults"][0]["detectors"]=[0,1,2]
        with self.assertRaises(ValidationError):graphlike_logical_error(d)
class MatrixBusiness(unittest.TestCase):
    def test_symbolic(self):
        from sansqrit.matrix_a10 import parameter,ExpressionBinder
        from sansqrit.matrix_a9 import materialize
        a=parameter("x",(2,2));x=Expr("matmul",(2,2),(identity(2),a))
        r=simplify(x);self.assertEqual(r["expression"].digest,a.digest)
        for v in [np.zeros((2,2)),np.array([[1+2j,3],[4,5]])]:
            b=ExpressionBinder();np.testing.assert_array_equal(materialize(b.bind(x,{"x":v})),materialize(b.bind(r["expression"],{"x":v})))
        # Do not cancel general adjoint-product.
        e=Expr("matmul",(2,2),(adjoint(a),a));self.assertEqual(simplify(e)["expression"].op,"matmul")
    def test_priority(self):
        from sansqrit.matrix_a9 import matrix
        a=matrix(np.array([[3,2],[1,4]]));e=Expr("matmul",(2,2),(a,a))
        r=lookup_study(e,[(0,0),(1,1)],repeats=5,max_cache_entries=10)
        self.assertLess(r["results"][2]["work"],r["results"][0]["work"])
        self.assertGreater(r["results"][2]["hits"],0)
    def test_engine_priority(self):
        from sansqrit.matrix_engine import MatrixEngine
        from sansqrit.matrix_a9 import matrix
        engine=MatrixEngine();a=matrix(np.eye(3));e=Expr("matmul",(3,3),(identity(3),a))
        self.assertEqual(engine.simplify_expression(e)["expression"].digest,a.digest)
        q=engine.coordinate_query(policy="work_priority",max_cache_entries=10);q.query(e,[(0,0)]);q.query(e,[(0,0)])
        self.assertGreater(q.hits,0)
        with self.assertRaises(ValidationError):engine.coordinate_query(policy="invalid")
    def test_rolling(self):
        def p(cap):
            m=ProblemIR(sense="max")
            for i in range(4):m.add_variable(str(i),vtype="binary")
            m.set_objective({str(i):i+1 for i in range(4)});m.add_constraint("cap",{str(i):1 for i in range(4)},"<=",cap);return m
        a=rolling_reoptimize([p(2),p(1)],block_size=4)
        self.assertTrue(all(x["verified"] for x in a));self.assertTrue(all(x["absolute_gap"]<1e-9 for x in a))

if __name__=="__main__":unittest.main()
