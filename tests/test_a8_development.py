import unittest
import numpy as np
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.simulator import StatevectorSimulator,apply_matrix
from sansqrit.errors import ValidationError,ResourceLimitExceeded
from sansqrit.tensor_a8 import *
from sansqrit.qec_a8 import *
from sansqrit.dynamics_a8 import *
from sansqrit.qudit_a8 import *
from sansqrit.compiler_a8 import *

class TensorTests(unittest.TestCase):
    def test_differential(self):
        rng=np.random.default_rng(9);sim=StatevectorSimulator()
        for _ in range(8):
            c=CircuitIR(4,global_phase=.2)
            for j in range(12):
                a,b=map(int,rng.choice(4,2,replace=False))
                c.ry(float(rng.normal()),a).cx(a,b).rz(float(rng.normal()),b)
            state=sim.statevector(c)
            for k in (0,3,9,15):self.assertAlmostEqual(selected_amplitude(c,k).amplitude,state[k],places=12)
            p=apply_matrix(state,4,np.array([[0,1],[1,0]]),(2,))
            self.assertAlmostEqual(local_expectation(c,{2:'X'}),np.vdot(state,p).real,places=12)
    def test_500(self):
        c=CircuitIR(500)
        for i in range(500):c.h(i)
        for i in range(499):c.cz(i,i+1)
        r=selected_amplitude(c,0)
        self.assertAlmostEqual(r.amplitude/(2.**-250),1,places=12)
        self.assertEqual(r.peak_tensor_elements,16)
        self.assertAlmostEqual(local_expectation(CircuitIR(500).h(499),{499:'X'}),1)
    def test_limits(self):
        with self.assertRaises(ResourceLimitExceeded):selected_amplitude(CircuitIR(2).cx(0,1),0,max_elements=4)
        with self.assertRaises(ValidationError):selected_amplitude(CircuitIR(1,1).measure(0,0))
        with self.assertRaises(ResourceLimitExceeded):local_expectation(CircuitIR(3).cx(0,1).cx(1,2),{2:'Z'},max_qubits=2)
    def test_cut(self):
        c=CircuitIR(4).h(0).cx(0,3).ry(.3,2).cx(3,2).cx(2,1)
        state=StatevectorSimulator().statevector(c)
        for i in range(16):self.assertAlmostEqual(cut_amplitude(c,[0,1],i)['amplitude'],state[i],places=12)
        with self.assertRaises(ResourceLimitExceeded):cut_amplitude(c,[0,1],max_branches=1)
    def test_schmidt(self):
        rng=np.random.default_rng(5);m=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
        np.testing.assert_allclose(sum(np.kron(a,b) for a,b in operator_schmidt(m)),m,atol=1e-12)

class QECTests(unittest.TestCase):
    def test_toric(self):
        for d in (2,3,4):
            c=toric_code(d);hx,hz=c['hx'],c['hz']
            self.assertFalse(np.any(hx@hz.T%2))
            self.assertEqual(2*d*d-solve_gf2(hx,np.zeros(d*d))['rank']-solve_gf2(hz,np.zeros(d*d))['rank'],2)
            for i in range(2*d*d):
                e=np.eye(2*d*d,dtype=np.uint8)[i];s=hz@e%2
                r=graph_matching(hz,s)
                self.assertEqual(r['weight'],1);np.testing.assert_array_equal(hz@r['correction']%2,s)
                if d>=3:self.assertIsNotNone(solve_gf2(hx.T,e^r['correction']))
    def test_exact_matching(self):
        from itertools import combinations
        h=toric_code(2)['hz']
        for bits in range(16):
            s=np.array([(bits>>j)&1 for j in range(4)])
            if s.sum()%2:continue
            r=graph_matching(h,s)
            for k in range(r['weight']):
                for subset in combinations(range(8),k):self.assertFalse(np.array_equal(h[:,subset].sum(1)%2,s))
    def test_mc(self):
        r=toric_experiment(3,0,trials=20);self.assertEqual(r['rate'],0);self.assertGreater(r['wilson95'][1],0)
        r=toric_experiment(3,.1,trials=60,seed=10);self.assertEqual(r,toric_experiment(3,.1,trials=60,seed=10))
        with self.assertRaises(ResourceLimitExceeded):graph_matching(toric_code(3)['hz'],[1,1,0,0,0,0,0,0,0],max_defects=0)

class DynamicsTests(unittest.TestCase):
    def test_thermal(self):
        for g,p in ((.2,.7),(1,0),(1,1),(0,.4)):
            k=thermal_channel(g,p);np.testing.assert_allclose(sum(x.conj().T@x for x in k),np.eye(2),atol=1e-12)
        r=trajectories(CircuitIR(1).x(0),{0:thermal_channel(.3)},shots=4000,seed=5,observable=np.diag([1,-1]))
        self.assertLess(abs(r['probabilities'][0]-.3),.035)
        self.assertLess(abs(r['expectation']+.4),.07)
        self.assertGreater(r['standard_error'],0)
    def test_dephase(self):
        r=trajectories(CircuitIR(1).h(0),{0:dephasing_channel(.5)},shots=3000,seed=7,observable=np.array([[0,1],[1,0]]))
        self.assertLess(abs(r['expectation']),.08)
        with self.assertRaises(ValidationError):trajectories(CircuitIR(1).h(0),{0:[np.zeros((2,2))]})
    def test_evolution(self):
        z=np.diag([1,-1]);u=piecewise_evolution([(.3,z),(.4,z)])
        np.testing.assert_allclose(u,np.diag(np.exp(-.7j*np.array([1,-1]))))
        np.testing.assert_allclose(spin_echo(.8,12),np.eye(2),atol=1e-12)

class QuditTests(unittest.TestCase):
    def test_paulis(self):
        for d in (2,3,7):
            x,z=shift(d),clock(d)
            np.testing.assert_allclose(z@x,np.exp(2j*np.pi/d)*x@z,atol=1e-12)
            np.testing.assert_allclose(fourier(d).conj().T@fourier(d),np.eye(d),atol=1e-12)
    def test_mixed(self):
        q=QuditState([2,3,4]).apply(shift(3),[1]).apply(shift(4),[2])
        self.assertEqual(np.argmax(q.probabilities()),5)
        q.apply(np.kron(shift(4),shift(2)),[2,0]);self.assertEqual(np.argmax(q.probabilities()),18)
        with self.assertRaises(ResourceLimitExceeded):QuditState([1000,1000,1000])
    def test_photonic(self):
        q=QuditState([4,4]).apply(shift(4),[0]).apply(beamsplitter(4,np.pi/4),[0,1])
        self.assertAlmostEqual(q.probabilities()[1],.5);self.assertAlmostEqual(q.probabilities()[4],.5)
        self.assertAlmostEqual(cutoff_population(q.state,4,2),0)
        q=QuditState([10]).apply(squeezing(10,.2),[0])
        self.assertAlmostEqual(q.probabilities()[1::2].sum(),0)
        self.assertAlmostEqual(q.probabilities()[0],1/np.cosh(.2),places=6)

class CompilerTests(unittest.TestCase):
    def test_phase(self):
        rng=np.random.default_rng(6)
        for _ in range(12):
            c=CircuitIR(4,global_phase=.13)
            for j in range(12):
                q,r=map(int,rng.choice(4,2,replace=False));c.cx(q,r).rz(float(rng.normal()),r).swap(q,r).t(q)
            d=synthesize_phase_polynomial(extract_phase_polynomial(c));sim=StatevectorSimulator()
            for j in range(16):
                initial=np.eye(16)[j]
                np.testing.assert_allclose(sim.statevector(c,initial),sim.statevector(d,initial),atol=1e-12)
    def test_optimize(self):
        c=CircuitIR(2).cx(0,1).rz(.1,1).rz(.2,1).rz(.3,1).cx(0,1)
        d=phase_optimize(c);self.assertLess(len(d.instructions),len(c.instructions));self.assertEqual(circuit_cost(d)['wire_depth'],3)
        with self.assertRaises(ValidationError):extract_phase_polynomial(CircuitIR(1).h(0))

if __name__=='__main__':unittest.main()

class IntegrationTests(unittest.TestCase):
    def test_emulator_cache(self):
        import sansqrit as sq
        from sansqrit.matrix_engine import MatrixEngine
        engine=MatrixEngine()
        e=sq.Emulator(engine=engine)
        c=CircuitIR(20)
        for q in range(20):c.h(q)
        self.assertAlmostEqual(e.amplitude(c).amplitude,2**-10)
        self.assertGreaterEqual(engine.stats['block_hits'],19)
        self.assertAlmostEqual(e.expectation(c,{19:'X'}),1)
    def test_compiler_pass(self):
        import sansqrit as sq
        c=CircuitIR(2).cx(0,1).rz(.1,1).rz(.2,1).rz(.3,1).cx(0,1)
        r=sq.compile_circuit(c,phase_polynomial=True,verify=True)
        self.assertEqual(r.verification,'exact_unitary')
        self.assertLess(len(r.circuit.instructions),len(c.instructions))
