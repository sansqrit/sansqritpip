import unittest
import numpy as np
from itertools import product
from sansqrit.information_a19 import *
from sansqrit.qec_a19 import *
from sansqrit.dynamics_a19 import *
from sansqrit.models_a19 import *
from sansqrit.quantum.circuit_ir import CircuitIR,bell_circuit
from sansqrit.errors import ValidationError,ResourceLimitExceeded

class InformationTests(unittest.TestCase):
    def setUp(self):
        self.v=np.array([1,0,0,1])/np.sqrt(2);self.r=.8*np.outer(self.v,self.v)+.2*np.eye(4)/4
    def test_tomography_born(self):
        a=density_tomography(self.r,shots=4096,seed=7)
        self.assertAlmostEqual(np.trace(a["density"]),1)
        self.assertGreaterEqual(np.linalg.eigvalsh(a["density"]).min(),-1e-10)
        self.assertLess(a["frobenius_error"],.08)
        self.assertEqual(a["shots"],15*4096)
    def test_nonlinear_information(self):
        r=information_experiment(self.r,np.eye(4)/4,shots=8192,seeds=(1,2,3,4))
        self.assertEqual(len(r["metrics"]),7)
        self.assertEqual(r["total_shots"],4*2*15*8192)
        for m in r["metrics"].values():self.assertLess(m["mean_absolute_error"],.09)
        self.assertAlmostEqual(r["metrics"]["negativity"]["exact"],.35)
    def test_povm(self):
        r=povm_sample([1,0],[np.diag([.7,.2]),np.diag([.3,.8])],shots=4096)
        self.assertEqual(sum(r["counts"]),4096)
        self.assertAlmostEqual(r["exact"][0],.7)
        self.assertLess(abs(r["probabilities"][0]-.7),.04)
    def test_discrimination(self):
        r=discrimination_experiment([1,0],[2**-.5,2**-.5]);self.assertAlmostEqual(r["exact"],(1+2**-.5)/2)
        self.assertLess(abs(r["observed"]-r["exact"]),.03)
    def test_chsh(self):
        r=chsh_experiment(self.v,[Z,X,(Z+X)/np.sqrt(2),(Z-X)/np.sqrt(2)])
        self.assertTrue(r["violation_certified"]);self.assertAlmostEqual(r["exact"],2*np.sqrt(2))
        self.assertFalse(chsh_experiment([1,0,0,0],[Z,X,(Z+X)/np.sqrt(2),(Z-X)/np.sqrt(2)])["violation_certified"])
    def test_qfi(self):
        r=pure_qfi_pauli(self.v,"ZI");self.assertAlmostEqual(r["exact"],1)
        self.assertLess(abs(r["exact"]-r["estimate"]),.02)
        self.assertAlmostEqual(pure_qfi_pauli([1,0],"Z")["estimate"],0)
    def test_grouped_covariance(self):
        # Z0 and Z1 perfectly correlated on Bell: group variance ~4/shots not 2/shots.
        r=grouped_expectation(bell_circuit(),PauliSum(2,{"ZI":1,"IZ":1,"XX":.3}),shots=4096)
        self.assertEqual(r["shots"],8192)
        self.assertLess(abs(r["value"]-.3),.09)
        self.assertGreater(r["standard_error"],.028)
    def test_shadow_widths(self):
        for n in range(2,7):
            c=CircuitIR(n).h(0)
            for q in range(1,n):c.cx(0,q)
            r=shadow_experiment(c,["Z"+"I"*(n-2)+"Z","X"*n],shots=2048,seeds=(1,2))
            for run in r["runs"]:
                for x in run["measurements"].values():self.assertLessEqual(x["absolute_error"],x["hoeffding95_radius"])
    def test_invalid_measurements(self):
        with self.assertRaises(ValidationError):povm_sample([1,0],[np.eye(2)*.4])
        with self.assertRaises(ValidationError):grouped_expectation(CircuitIR(1,1).measure(0,0),PauliSum(1,{"Z":1}))
        with self.assertRaises(ResourceLimitExceeded):density_tomography(np.ones(16)/4)

class QECTests(unittest.TestCase):
    def test_codes(self):
        for code in ("five_qubit","steane7","shor9"):
            r=stabilizer_benchmark(code,.04,trials=2500,seed=42)
            self.assertEqual(r["distance"]["distance"],3)
            self.assertEqual(r["single_fault_successes"],len(r["single_faults"]))
            self.assertEqual(r["correctable_erasures"],r["erasure_cases"])
            self.assertFalse(r["uncorrectable_erasure"]["correctable"])
            self.assertLess(abs(r["logical_rate"]-r["exact_logical_rate"]),.025)
            self.assertGreater(r["decoder_seconds_quantiles"]["p95"],0)
    def test_repetition(self):
        for d in (3,5,7):
            r=repetition_benchmark(d,.15,trials=2000,seed=4)
            self.assertLess(abs(r["logical_rate"]-r["exact_logical_rate"]),.03)
        self.assertEqual(repetition_benchmark(5,0,trials=20)["logical_failures"],0)
    def test_distance_selection(self):
        r=repetition_distance(.1,100,.01)
        self.assertLessEqual(r["union_bound"],.01)
        d=r["distance"]-2
        if d>=3:self.assertGreater(100*repetition_benchmark(d,.1,trials=10)["exact_logical_rate"],.01)
    def test_matching_boundaries(self):
        h=np.array([[1,1,0],[0,1,1]])
        self.assertEqual(boundary_matching(h,[1,0],[1,4,2])["correction"].tolist(),[1,0,0])
        self.assertEqual(boundary_matching(h,[1,1],[1,4,2])["correction"].tolist(),[1,0,1])
        self.assertEqual(boundary_matching(h,[1,1],[1,.5,2])["correction"].tolist(),[0,1,0])
    def test_matching_exact(self):
        h=np.array([[1,1,0,0,1],[0,1,1,0,0],[0,0,1,1,1]])
        w=np.array([.1,.7,.3,.9,1.1]);best={}
        for bits in product((0,1),repeat=len(w)):
            b=np.array(bits);s=tuple(h@b%2);best[s]=min(best.get(s,float("inf")),w@b)
        for s,v in best.items():self.assertAlmostEqual(boundary_matching(h,s,w)["weight"],v)
    def test_matching_faults(self):
        r=matching_benchmark(7,.11,trials=200)
        self.assertEqual(r["exact_syndromes_checked"],64)
    def test_decoders_common_data(self):
        r=compare_decoders(trials=300)
        for v in r["decoders"].values():
            self.assertEqual(v["known_single_fault_successes"],5)
            self.assertLessEqual(v["unresolved"],v["failures"])
    def test_reject_matching_unsupported(self):
        with self.assertRaises(ValidationError):boundary_matching([[1],[1],[1]],[1,1,1])
        with self.assertRaises(ValidationError):boundary_matching([[1],[1]],[1,0])
        with self.assertRaises(ResourceLimitExceeded):repetition_distance(.49,10000,1e-8,max_distance=5)

class DynamicsTests(unittest.TestCase):
    def test_analytic_dynamics(self):
        for kwargs in ({},{"duration":.7,"ground":.2,"t1":1.8,"t2":1.2}):
            r=dynamics_reference(**kwargs)
            for k,v in r.items():
                if k.endswith("error"):self.assertLess(v,1e-7,k)
            self.assertGreaterEqual(r["choi_min_eigenvalue"],-1e-10)
    def test_noncommuting_refinement(self):
        r=verified_evolution([1,0],[0,1,2],[X,Z,X],tolerance=1e-7)
        self.assertLess(r["refinement_error"],1e-7);self.assertLess(r["max_trace_error"],1e-8)
    def test_rabi_ramsey(self):
        r=rabi_ramsey([0,.001,.002,.003],drive_rad_per_second=1000,detuning_rad_per_second=300,pulse_seconds=np.pi/2000)
        self.assertLess(max(v["max_error"] for v in r["rows"]),1e-7)
    def test_telegraph_spectrum(self):
        r=spectroscopy_benchmark()
        self.assertLess(max(abs(np.array(r["lag_reference"])-r["lag_estimate"])),.05)
        self.assertLess(abs(r["mean_psd_integral"]-1),.03)
        self.assertLess(r["filter_quadrature_error"],1e-10)
        self.assertLess(r["echo_dc"],1e-15)
    def test_invalid_dynamics(self):
        with self.assertRaises(ValidationError):evolve([1,0],[0,0],[X,X])
        with self.assertRaises(ValidationError):evolve([1,0],[0,1],[X,1j*X])
        with self.assertRaises(ValidationError):evolve([[2,0],[0,-1]],[0,1],[X,X])

class ModelTests(unittest.TestCase):
    def test_mixed_dimensions(self):
        c=QuditCircuit((2,3,5)).append(fourier(3),(1,)).append(shift(5),(2,))
        s=c.statevector().reshape(2,3,5)
        np.testing.assert_allclose(s[0,:,1],np.ones(3)/np.sqrt(3))
        self.assertAlmostEqual(np.linalg.norm(s),1)
        counts=c.sample(3000,7)
        self.assertEqual(set(counts),{(0,j,1) for j in range(3)})
        self.assertEqual(sum(counts.values()),3000)
    def test_top_level(self):
        import sansqrit as sq
        self.assertRegex(sq.__version__,r"^2\.0\.0a[0-9]+$")
        self.assertIs(sq.QuditCircuit,QuditCircuit)
        self.assertIs(sq.stabilizer_benchmark,stabilizer_benchmark)
    def test_qudit_composition(self):
        a=QuditCircuit((3,)).append(shift(3),(0,))
        c=a.then(a).then(a)
        np.testing.assert_allclose(c.statevector(),[1,0,0])
        self.assertEqual(c.resources()["state_bytes"],48)
    def test_reversed_subsystem_order(self):
        c=QuditCircuit((2,3)).append(np.kron(shift(3),shift(2)),(1,0))
        self.assertEqual(np.argmax(abs(c.statevector())),4)
    def test_qudit_reject(self):
        with self.assertRaises(ValidationError):QuditCircuit((2,3)).append(np.eye(2),(1,))
        with self.assertRaises(ResourceLimitExceeded):QuditCircuit((16,16,16),max_elements=128)
    def test_fock_convergence(self):
        r=fock_convergence()
        self.assertLess(max(x["splitter_probability_l1"] for x in r["rows"]),1e-10)
        self.assertLess(r["rows"][-1]["squeezed_probability_tv_including_tail"],1e-4)
        self.assertLess(r["rows"][-1]["analytic_omitted_tail"],r["rows"][0]["analytic_omitted_tail"])
if __name__=="__main__":unittest.main()
