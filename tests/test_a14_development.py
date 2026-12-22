from contextlib import closing
import unittest,tempfile,sqlite3,time
import numpy as np
from scipy.linalg import toeplitz,circulant
from sansqrit.quantum import CircuitIR,Parameter
from sansqrit.quantum.simulator import StatevectorSimulator
from sansqrit.quantum.information import amplitude_damping
from sansqrit.compiler_a14 import route_candidates,idle_schedule
from sansqrit.matrix_a9 import matrix,kron,adjoint,permutation,add,multiply,block_diag,materialize,identity,diagonal
from sansqrit.matrix_a14 import MerkleExpressionStore,apply_structured,FFTMatvec
from sansqrit.noise_a14 import trajectories
from sansqrit.noise_a11 import NoiseModel,exact_noisy
from sansqrit.dynamics_a8 import thermal_channel,dephasing_channel
from sansqrit.qml_a14 import geometry,expectation_gradient,tangent_kernel,natural_direction
from sansqrit.governance_a14 import LocalApprovalOutbox
from sansqrit.errors import ValidationError,ResourceLimitExceeded

class A14(unittest.TestCase):
    def test_routes(self):
        rng=np.random.default_rng(7)
        for n in range(3,6):
            for _ in range(5):
                c=CircuitIR(n).h(0)
                for _ in range(8):
                    a,b=map(int,rng.choice(n,2,replace=False));c.cx(a,b).rz(.2,a)
                r=route_candidates(c,[(i,i+1) for i in range(n-1)])
                self.assertTrue(all(x["exact_verified"] for x in r["candidates"]))
                self.assertLessEqual(r["selected"]["metrics"]["weighted_two_qubit_cost"],r["candidates"][0]["metrics"]["weighted_two_qubit_cost"])
    def test_bridge_dirty(self):
        c=CircuitIR(3).cx(0,2)
        r=route_candidates(c,[(0,1),(1,2)])
        self.assertEqual(r["selected"]["metrics"]["swaps"],0)
        self.assertEqual(r["selected"]["metrics"]["cnot_equivalent_cost"],4)
    def test_idle(self):
        c=CircuitIR(2).h(0).x(1).cx(0,1)
        r=idle_schedule(c,{"H":3,"X":1,"CNOT":2})
        self.assertEqual(r["duration"],5)
        self.assertEqual(r["idle"],[{"qubit":1,"start":1.,"end":3.,"duration":2.}])
    def test_matrix(self):
        rng=np.random.default_rng(41)
        a=matrix(rng.normal(size=(3,2))+1j*rng.normal(size=(3,2)));b=matrix(rng.normal(size=(2,3)))
        for e in (kron(a,b),adjoint(kron(a,b)),multiply(a,b),block_diag(a,b,identity(2)),permutation([2,0,1]),adjoint(permutation([2,0,1])),add(diagonal([1,2]),identity(2))):
            v=rng.normal(size=e.shape[1])+1j*rng.normal(size=e.shape[1])
            np.testing.assert_allclose(apply_structured(e,v)[0],materialize(e)@v,atol=1e-12)
        with self.assertRaises(ResourceLimitExceeded):apply_structured(kron(a,b),np.ones(6),max_work=1)
    def test_merkle(self):
        with tempfile.TemporaryDirectory() as d:
            p=d+"/x.db";s=MerkleExpressionStore(p);a=matrix([[1,2],[3,4]])
            e=kron(a,a);r=s.put(e);self.assertEqual(r["new_nodes"],2)
            t=s.put(add(e,e));self.assertEqual(t["new_nodes"],1)
            self.assertEqual(MerkleExpressionStore(p).get(e.digest).digest,e.digest)
            with closing(sqlite3.connect(p)) as db, db:db.execute("UPDATE nodes SET raw=? WHERE digest=?",(b"bad",a.digest))
            with self.assertRaises(ValidationError):s.get(e.digest)
    def test_fft(self):
        a=np.arange(7)+1j;b=np.arange(3)*2+1j
        for op,dense in [(FFTMatvec(a),circulant(a)),(FFTMatvec(a,b),toeplitz(a,b))]:
            x=np.arange(dense.shape[1])+1j
            np.testing.assert_allclose(op.apply(x),dense@x,atol=1e-11)
    def test_qml(self):
        p=Parameter("p");q=Parameter("q");c=CircuitIR(2).ry(p*p,0).cx(0,1).rz(p+q,1)
        v={p:.4,q:.8};r=geometry(c,v);sim=StatevectorSimulator()
        for j,k in enumerate(r["parameters"]):
            a=v.copy();b=v.copy();a[k]+=1e-6;b[k]-=1e-6
            finite=(sim.statevector(c.bind(a))-sim.statevector(c.bind(b)))/2e-6
            np.testing.assert_allclose(r["jacobian"][:,j],finite,atol=2e-9)
        one=CircuitIR(1).ry(p,0);z=np.diag([1,-1]);self.assertAlmostEqual(geometry(one,[.4])["fisher"][0,0],1)
        self.assertAlmostEqual(expectation_gradient(one,[.4],z)["gradient"][0],-np.sin(.4))
        self.assertAlmostEqual(tangent_kernel([one,one],[.4],z)["kernel"][0,1],np.sin(.4)**2)
        self.assertAlmostEqual(natural_direction(one,[.4],z)["direction"][0],-np.sin(.4)/.2501)
    def test_noise(self):
        for c,channel in [(CircuitIR(1).x(0),amplitude_damping(.3)),(CircuitIR(1).h(0).h(0),dephasing_channel(.2)),(CircuitIR(1).x(0),thermal_channel(.4,.7)),(CircuitIR(1).x(0),[np.array([[np.cos(.2),-np.sin(.2)],[np.sin(.2),np.cos(.2)]])])]:
            model=NoiseModel(calibration_id="synthetic",gate_channels={c.instructions[0].name:channel})
            a=exact_noisy(c,model);b=trajectories(c,model,shots=3000,seed=41)
            for key,v in a["probabilities"].items():self.assertLess(abs(b["counts"].get(key,0)/3000-v),b["simultaneous_95_halfwidth"])
    def test_outbox(self):
        with tempfile.TemporaryDirectory() as d:
            s=LocalApprovalOutbox(d+"/x.db");expiry=time.time()+100
            self.assertEqual(s.submit("a","k","alice",{"x":3},expires_at=expiry),"pending")
            with self.assertRaises(ValidationError):s.commit("a","k","alice")
            with self.assertRaises(ValidationError):s.approve("a","k","alice")
            with self.assertRaises(ValidationError):s.approve("b","k","bob")
            s.approve("a","k","bob");s.commit("a","k","bob");s.commit("a","k","bob")
            self.assertEqual(s.output("a","k"),{"x":3});self.assertEqual(len(s.audit("a")),3)
            with self.assertRaises(KeyError):s.output("b","k")
            with self.assertRaises(ValidationError):s.submit("a","k","alice",{"x":4},expires_at=expiry)
            with closing(sqlite3.connect(s.path)) as db, db:db.execute("UPDATE requests SET expiry=0")
            self.assertEqual(s.purge_expired("a"),1);self.assertEqual(s.audit("a"),[])
            with self.assertRaises(KeyError):s.output("a","k")
    def test_qec(self):
        from sansqrit.qec_a14 import distance,erasure_check,degenerate_decoder
        from sansqrit.qec_research import SmallCode,masks
        for code in ("five_qubit","steane","shor"):
            r=distance(code);self.assertEqual(r["distance"],3)
            self.assertTrue(erasure_check(code,[0,1])["correctable"])
        r=degenerate_decoder("five_qubit",.1);self.assertEqual(r["syndromes"],16);self.assertAlmostEqual(r["failure_probability"],.079508148148148,places=5)
        self.assertAlmostEqual(degenerate_decoder("five_qubit",0)["failure_probability"],0)
        self.assertFalse(erasure_check("five_qubit",range(5))["correctable"])
    def test_dynamic_noise(self):
        c=CircuitIR(2,2).h(0).measure(0,0).x(1,condition=(0,1)).reset(0).measure(1,1)
        m=NoiseModel(calibration_id="synthetic",readout={0:[[.9,.2],[.1,.8]]})
        a=exact_noisy(c,m);b=trajectories(c,m,shots=3000,seed=8)
        for key,v in a["probabilities"].items():self.assertLess(abs(b["counts"].get(key,0)/3000-v),b["simultaneous_95_halfwidth"])
    def test_matrix_core(self):
        from sansqrit.matrix_engine import MatrixEngine
        e=MatrixEngine();np.testing.assert_allclose(e.apply_expression(identity(2),[1,2])[0],[1,2])
        with tempfile.TemporaryDirectory() as d:self.assertEqual(e.expression_store(d+"/a.db").put(identity(2))["new_nodes"],1)
        np.testing.assert_allclose(e.fft_operator([1,2]).apply([1,0]),[1,2])
if __name__=="__main__":unittest.main()
