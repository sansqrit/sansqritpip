import unittest,tempfile,os,importlib.util
import numpy as np
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.simulator import StatevectorSimulator
from sansqrit.errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from sansqrit import tensor_a9 as t,compiler_a9 as c,qec_a9 as q,control_a9 as p,matrix_a9 as m,qml_a9 as ml,interop_a9 as io,commercial_a9 as b,science_a9 as s

class Tensor(unittest.TestCase):
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,'plans.db');a=t.PlanStore(path);x=CircuitIR(3).h(0).cx(0,1).ry(.2,2);y=CircuitIR(3).h(0).cx(0,1).ry(.7,2)
            self.assertAlmostEqual(t.execute(x,0,store=a).amplitude,StatevectorSimulator().statevector(x)[0]);bb=t.PlanStore(path)
            self.assertAlmostEqual(t.execute(y,4,store=bb).amplitude,StatevectorSimulator().statevector(y)[4]);self.assertEqual(bb.hits,1)
    def test_batch(self):
        x=CircuitIR(3).h(0).cx(0,1).cx(1,2)
        np.testing.assert_allclose(t.batch_amplitudes(x,range(8),workers=2),StatevectorSimulator().statevector(x))
    def test_cache(self):
        x=CircuitIR(4)
        for j in range(4):x.h(j)
        cache=t.ExpressionCache();t.execute(x,0,cache=cache);hits=cache.hits;t.execute(x,0,cache=cache);self.assertGreater(cache.hits,hits)
    def test_budget(self):
        x=CircuitIR(2).cx(0,1)
        with self.assertRaises(ResourceLimitExceeded):t.plan(x,max_elements=4)
        with self.assertRaises(ValidationError):t.execute(CircuitIR(2).h(0),contraction_plan=t.plan(x))
        with self.assertRaises(ResourceLimitExceeded):t.plan(x,max_live_elements=2)
    def test_gpu(self):
        if not importlib.util.find_spec('cupy'):
            with self.assertRaises(FeatureNotAvailableError):t.execute(CircuitIR(1).h(0),backend='gpu')
        else:self.skipTest('CUDA hardware not assumed')

class Compiler(unittest.TestCase):
    def equivalent(self,a,b):
        sim=StatevectorSimulator()
        for j in range(1<<a.n_qubits):
            v=np.eye(1<<a.n_qubits)[j];np.testing.assert_allclose(sim.statevector(a,v),sim.statevector(b,v),atol=1e-10)
    def test_zx(self):
        x=CircuitIR(2).h(0).z(0).h(0).cx(0,1).cx(0,1).rx(.3,1).rx(.2,1)
        y=c.zx_local(x);self.equivalent(x,y);self.assertEqual(len(y),2)
    def test_fuse(self):
        x=CircuitIR(2).cx(0,1).rz(.1,0).cx(1,0).h(1).h(1)
        self.equivalent(x,c.block_resynthesis(x))
        self.equivalent(x,c.diagonal_fuse(x))
    def test_preset(self):
        import sansqrit as sq
        x=CircuitIR(1).h(0).z(0).h(0).x(0)
        self.assertEqual(len(sq.compile_circuit(x,compression_preset=2,verify=True).circuit),0)
    def test_permutation(self):
        x=c.permutation_circuit([2,0,1]);sim=StatevectorSimulator()
        for j,k in enumerate([4,1,2]):self.assertEqual(np.argmax(abs(sim.statevector(x,np.eye(8)[1<<j]))),k)
    def test_pauli(self):
        self.assertEqual(c.pauli_propagate(CircuitIR(2).cx(0,1),'XI'),(1,'XX'))
        self.assertEqual(c.pauli_propagate(CircuitIR(1).h(0),'Y'),(-1,'Y'))
        with self.assertRaises(ValidationError):c.pauli_propagate(CircuitIR(1).rz(.3,0),'X')
    def test_mapping(self):
        d=np.array([[0,1,3],[1,0,1],[3,1,0]])
        r=c.exact_placement(CircuitIR(2).cx(0,1),d,pinned={0:0});self.assertEqual(r['layout'],(0,1))
    def test_timing(self):
        a=CircuitIR(2,1).h(0).measure(0,0).append('X',[1],condition=(0,1))
        r=c.timing_report(a,{'H':1.1,'X':1},tick=1,measurement_latency=3);self.assertEqual(r['makespan'],6)

class QEC(unittest.TestCase):
    def test_weighted(self):
        from sansqrit.qec_a8 import toric_code
        h=toric_code(2)['hz'];s0=h[:,0];w=np.ones(h.shape[1]);w[0]=5
        r=q.weighted_decode(h,s0,w);self.assertLess(r['weight'],5);np.testing.assert_array_equal(h@r['correction']%2,s0)
        from itertools import product
        best=min(w@e for e in map(np.array,product([0,1],repeat=h.shape[1])) if np.array_equal(h@e%2,s0));self.assertEqual(r['weight'],best)
    def test_adaptive(self):
        r=q.adaptive_toric(3,.02,min_trials=10,max_trials=100,target_halfwidth=.15,seed=9);self.assertLessEqual(r['trials'],100);self.assertTrue(r['history'])
    def test_logical(self):
        x=q.repetition_encode(CircuitIR(2).x(0).cx(0,1));self.assertEqual(np.argmax(abs(StatevectorSimulator().statevector(x))),63)
        for j in range(5):
            e=np.eye(5,dtype=int)[j];np.testing.assert_array_equal(q.repetition_decode(q.repetition_syndrome(e)),e)
    def test_registry(self):
        h=np.array([[1],[1]])
        r=q.DecoderRegistry();r.register('bad',lambda *a,**kw:{'correction':[0]})
        with self.assertRaises(ValidationError):r.decode('bad',h,[1,1])

class Control(unittest.TestCase):
    def test_gradient(self):
        x=np.array([[0,1],[1,0]],complex);z=np.diag([1,-1]);a=np.array([[.2],[.4]])
        cost,g,_=p.pulse_gradient(z,[x],a,.3,x)
        for j in range(2):
            b=a.copy();b[j,0]+=1e-6;d=a.copy();d[j,0]-=1e-6
            self.assertAlmostEqual(g[j,0],(p.pulse_gradient(z,[x],b,.3,x)[0]-p.pulse_gradient(z,[x],d,.3,x)[0])/2e-6,places=6)
    def test_grape(self):
        x=np.array([[0,1],[1,0]],complex);r=p.grape(np.zeros((2,2)),[x],np.ones((4,1))*.2,.5,x)
        self.assertGreater(r['fidelity'],.99999)
    def test_drag(self):
        a=p.drag_envelope([-1,0,1],1,1,0,.3);self.assertAlmostEqual(a.imag[0],-a.imag[2]);self.assertEqual(a[1],1)
    def test_noise(self):
        a=p.telegraph_noise(100,.01,1,seed=7);self.assertTrue(np.isin(a,[-1,1]).all());np.testing.assert_array_equal(a,p.telegraph_noise(100,.01,1,seed=7))
        f,power=p.noise_spectrum(np.sin(2*np.pi*np.arange(128)/16),.1);self.assertAlmostEqual(f[np.argmax(power)],.625)
        self.assertAlmostEqual(p.filter_function([1,-1],1,[0])[0],0)
        np.testing.assert_allclose(p.coherent_error('X',np.pi),-1j*np.array([[0,1],[1,0]]),atol=1e-12)

class Matrix(unittest.TestCase):
    def test_expr(self):
        a=m.matrix([[1,2],[3,4]]);d=m.diagonal([2,3]);e=m.multiply(a,d)
        np.testing.assert_allclose(m.materialize(e),np.array([[2,6],[6,12]]))
        self.assertEqual(m.multiply(m.identity(2),a),a);self.assertEqual(m.adjoint(m.adjoint(a)),a)
        self.assertEqual(m.expression_stats(m.add(e,e))['unique_nodes'],4)
    def test_structures(self):
        a=m.diagonal([1,2]);b=m.diagonal([3,4])
        np.testing.assert_allclose(m.materialize(m.kronecker_sum(a,b)),np.diag([4,5,5,6]))
        np.testing.assert_allclose(m.materialize(m.block_diag(a,b)),np.diag([1,2,3,4]))
        p0=m.permutation([2,0,1]);p1=m.permutation([1,0,2])
        np.testing.assert_allclose(m.materialize(m.multiply(p0,p1)),m.materialize(p0)@m.materialize(p1))
    def test_width_and_encoding(self):
        self.assertEqual(m.width_descriptor(500)['dimension'],2**500)
        self.assertEqual(m.morton_decode(m.morton_index(123,454,10),10),(123,454))
        self.assertEqual(m.dyadic(3,2),.75)
        with self.assertRaises(ResourceLimitExceeded):m.materialize(m.identity(1<<100))
    def test_precision(self):
        r=m.mixed_precision_product([[.123456789]],[[.987654321]]);self.assertLess(r['relative_error'],1e-6)

class ML(unittest.TestCase):
    def test_executor(self):
        a=ml.local_executor();r=ml.z_expectation(a,CircuitIR(1).x(0),[0],shots=100);self.assertEqual(r['expectation'],-1)
        g=ml.parameter_shift(a,lambda x:CircuitIR(1).ry(float(x[0]),0),[.5],qubits=[0],shots=12000,seed=2)
        self.assertAlmostEqual(g['gradient'][0],-np.sin(.5),delta=.03)
    def test_geometry(self):
        g=ml.quantum_geometry(lambda a:CircuitIR(1).ry(float(a[0]),0),[.4]);self.assertAlmostEqual(g[0,0].real,.25,places=6)
        np.testing.assert_allclose(ml.tangent_kernel([[1,2],[3,4]]),[[5,11],[11,25]])
        self.assertAlmostEqual(ml.entangling_capability(CircuitIR(2).h(0).cx(0,1)),1)
    def test_born(self):
        np.testing.assert_allclose(ml.born_distribution(CircuitIR(2).h(0).cx(0,1)),[.5,0,0,.5])
        self.assertAlmostEqual(ml.distribution_loss([.5,.5],[.5,.5]),np.log(2))
        np.testing.assert_allclose(ml.drift_report([[0],[2]],[[2],[4]])['standardized_shift'],[2])
        np.testing.assert_allclose(ml.gradient_statistics([[0],[2]])['variance'],[2])

class InteropBusinessScience(unittest.TestCase):
    def test_exports(self):
        x=CircuitIR(2).h(0).cx(0,1);self.assertIn('CNOT 0 1',io.quil_source(x));self.assertIn('CNOT(qs[0], qs[1])',io.qsharp_source(x))
        for provider in ('qiskit','cirq'):
            result=io.external_conformance(x,provider)
            self.assertIn(result['status'],('passed','skipped'))
    def test_benchmark(self):
        r=b.maxcut_benchmark(3,[(0,1),(1,2),(0,2)],shots=64,maxiter=10);self.assertEqual(r['classical_objective'],2);self.assertLessEqual(-r['qaoa_result'].best_cost,2)
        r=b.classification_benchmark([[-2],[-1.8],[-1.6],[-1.4],[1.4],[1.6],[1.8],[2]],[0,0,0,0,1,1,1,1]);self.assertEqual(r['test_rows'],2)
        self.assertEqual(b.paired_evaluation([1,2],[0,0],[1,2])['paired_improvement'],1.5)
    def test_hadamard(self):
        self.assertAlmostEqual(s.hadamard_test(np.diag([1j,-1j]),imaginary=True)['expectation'],1)
    def test_fermion(self):
        a=s.jordan_wigner(2,0);bb=s.jordan_wigner(2,1);np.testing.assert_allclose(s.anticommutator(a,bb),0);np.testing.assert_allclose(s.anticommutator(a,a.T),np.eye(4));self.assertEqual(s.fermionic_swap()[3,3],-1)
    def test_ising(self):
        Q=np.array([[2,3],[0,-1]]);r=s.qubo_to_ising(Q)
        for j in range(4):
            x=np.array([j&1,j>>1]);self.assertAlmostEqual(x@Q@x,s.ising_energy(1-2*x,r['fields'],r['couplings'])+r['offset'])
    def test_adiabatic(self):
        z=np.diag([1,-1]);np.testing.assert_allclose(s.adiabatic_evolve([1,0],z,z,1,5),[np.exp(-1j),0])
    def test_witness(self):
        v=np.array([1,0,0,1])/np.sqrt(2);self.assertAlmostEqual(s.entanglement_witness(np.outer(v,v)),-.5);self.assertEqual(len(s.observable_groups(['XI','IX','ZZ'])),2)
    def test_teleport(self):
        c=s.teleportation_circuit(np.array([[0,1],[1,0]]));c.measure(2,0);counts=StatevectorSimulator(seed=2).run(c,100)
        self.assertTrue(all(k[-1]=='1' for k in counts))

class Sliced(unittest.TestCase):
    def test_sliced(self):
        a=CircuitIR(3).h(0).cx(0,1).ry(.2,2).cx(2,0);v=StatevectorSimulator().statevector(a)
        for basis in (0,3,5):self.assertAlmostEqual(t.sliced_amplitude(a,basis,slice_labels=[0,3],workers=2)['amplitude'],v[basis])

class MatrixExtra(unittest.TestCase):
    def test_width_catalog(self):
        self.assertEqual(len(m.width_catalog()),500);self.assertEqual(m.width_catalog()[-1]['dimension'],2**500)
        d=m.diagonal([1,1j]);np.testing.assert_allclose(m.materialize(m.controlled(d)),np.diag([1,1,1,1j]))
        np.testing.assert_allclose(m.apply_expression(m.permutation([2,0,1]),[1,2,3]),[2,3,1])

class Extended(unittest.TestCase):
    def test_fuzz(self):
        rows=c.differential_cases(seed=11,cases=20);self.assertTrue(all(r['passed'] for r in rows))
        self.assertTrue(c.candidate_frontier(CircuitIR(1).h(0).h(0)))
    def test_frame(self):
        f=c.PauliFrame(2).inject(0,'X').propagate(CircuitIR(2).cx(0,1));self.assertEqual(f.word,'XX')
        f.inject(0,'Z');self.assertEqual(f.word,'YX');self.assertAlmostEqual(f.phase,1j)
    def test_probe(self):
        r=ml.barren_plateau_probe(lambda a:CircuitIR(1).ry(float(a[0]),0),1,ml.local_executor(),qubits=[0],draws=3,shots=100)
        self.assertEqual(r['shots'],600);self.assertEqual(r['gradients'].shape,(3,1))
        self.assertEqual(ml.distribution_metrics([.5,.5],[.5,.5])['total_variation'],0)

class Integration(unittest.TestCase):
    def test_conflict_and_quantization(self):
        x=CircuitIR(3).h(0).h(1).h(2)
        r=c.timing_report(x,{'H':1.25},tick=.5,conflicts=[(0,1)])
        a,bb,d=r['operations'];self.assertEqual(a['end'],1.5);self.assertGreaterEqual(bb['start'],a['end']);self.assertEqual(d['start'],0)
        self.assertTrue(all(z['start']%0.5==z['end']%0.5==0 for z in r['operations']))
    def test_emulator_planned(self):
        import sansqrit as sq
        self.assertAlmostEqual(sq.Emulator().planned_amplitude(CircuitIR(1).h(0),1).amplitude,2**-.5)
        with self.assertRaises(ResourceLimitExceeded):sq.Emulator(max_dense_bytes=16).planned_amplitude(CircuitIR(1).h(0))
    def test_100_rows(self):
        import sansqrit as sq
        from sansqrit.catalog.status_a9 import CHANGES
        self.assertEqual(len(CHANGES),100)
        for id,(state,apis,note) in CHANGES.items():
            self.assertIn(sq.catalog.get(id)['status'], ('partial','available') if state=='partial' else (state,))
            self.assertTrue(apis and note)

class ScienceEvidence(unittest.TestCase):
    def test_witness_shots(self):
        r=s.witness_shots(ml.local_executor(),CircuitIR(2).h(0).cx(0,1),shots=32)
        self.assertAlmostEqual(r['witness'],-.5);self.assertAlmostEqual(r['standard_error'],0);self.assertEqual(r['shots'],96)
    def test_hadamard_shots(self):
        u=np.diag([np.exp(.4j),np.exp(-.4j)]);r=s.hadamard_test(u,shots=10000,seed=1)
        self.assertAlmostEqual(r['expectation'],np.cos(.4),delta=.02);self.assertGreater(r['standard_error'],0)
