"""Scoped Alpha 7 regression, including every newly runnable industry entry."""
import math, shutil, tempfile, unittest
from pathlib import Path
import numpy as np
import sansqrit as sq
from sansqrit.errors import ValidationError,FeatureNotAvailableError,ResourceLimitExceeded
from sansqrit.compiler_a7 import *
from sansqrit.quantum import *
from sansqrit.qec_a7 import *
from sansqrit.matrix_engine import SparseMatrix,MatrixEngine

class CompilerTests(unittest.TestCase):
    def test_dynamic_instrument(self):
        c=CircuitIR(2,1).h(0).measure(0,0).x(1,condition=(0,1))
        r=sq.compile_circuit(c,verify=True)
        self.assertEqual(r.verification,"exact_instrument")
        d=CircuitIR(2,1).h(0).measure(0,0).x(1,condition=(0,0))
        self.assertFalse(equivalent_instrument(c,d))
        self.assertFalse(equivalent_instrument(CircuitIR(1).x(0).reset(0),CircuitIR(1).x(0)))
        with self.assertRaises(ResourceLimitExceeded):instrument(CircuitIR(6))
    def test_multicontrol(self):
        for n in (3,4,5,6):
            for gate in ("MCX","MCZ"):
                c=CircuitIR(n).append(gate,list(range(n)))
                target=sq.CompilerTarget(basis=frozenset({"H","CNOT","Phase"}))
                a=sq.compile_circuit(c,target=target,verify=True)
                self.assertEqual(a.verification,"exact_unitary")
                self.assertTrue(all(i.name in target.basis for i in a.circuit))
    def test_cache_and_composite(self):
        t=Parameter("t");c=CircuitIR(1).rx(t,0).rx(t,0)
        ambiguous=CircuitIR(1).rx(Parameter("z"),0).rx(Parameter("z"),0)
        with self.assertRaises(ValidationError):ambiguous.bind({"z":.2})
        cache=CircuitTemplates(max_entries=1)
        for t in (.2,.9):self.assertEqual(len(cache.bind(c,{"t":t})),1)
        self.assertEqual(cache.stats()["hits"],1)
        copy=cache.compile(c);copy.x(0);self.assertEqual(len(cache.compile(c)),1)
        lib=CompositeLibrary();lib.register("bell",CircuitIR(2).h(0).cx(0,1))
        out=CircuitIR(3);lib.append(out,"bell",[2,0]);lib.append(out,"bell",[2,0],inverse=True)
        self.assertTrue(equivalent(out,CircuitIR(3)))
        with self.assertRaises(ValidationError):lib.append(out,"bell",[0,0])
    def test_roundtrip_diagram(self):
        c=CircuitIR(2,2).h(0).cx(0,1).measure(0,0).measure(1,1)
        for r in roundtrip_report({"bell":c}):self.assertEqual(r["status"],"passed",r)
        import xml.etree.ElementTree as ET
        self.assertEqual(ET.fromstring(sq.compile_circuit(c).export("svg")).tag.split("}")[-1],"svg")
        self.assertFalse(format_manifest()["svg"]["import"])
    def test_provider_contract(self):
        from sansqrit.provider_contracts import local_capabilities
        sv,dd=local_capabilities();self.assertEqual(dd.validate(CircuitIR(500).h(0),shots=1)["qubits"],500)
        with self.assertRaises(FeatureNotAvailableError):dd.validate(CircuitIR(1).reset(0),shots=2)
        with self.assertRaises(ResourceLimitExceeded):dd.validate(CircuitIR(6).append("MCX",list(range(6))),shots=1)

class MatrixTests(unittest.TestCase):
    def test_palette_formula(self):
        rng=np.random.default_rng(10);a=SparseMatrix.from_dense(rng.choice([1,2j,-1],(8,9)));b=SparseMatrix.from_dense(rng.choice([1,-1j,2],(9,6)))
        v=[x[2] for x in a.entries];w=[x[2] for x in b.entries];plan=MatrixEngine().plan(a,b);p=plan.prepare_palette(v,w)
        coords,z=p.bind();self.assertEqual(p.stats()["unique_products"],9)
        np.testing.assert_allclose(z,(a.to_dense()@b.to_dense()).ravel())
        np.testing.assert_allclose(p.bind_slots(np.array(v)*2,np.array(w)*3)[1],z*6)
        changed=np.array(v);changed[0]+=5
        with self.assertRaises(ValidationError):p.bind_slots(changed,w)
        with self.assertRaises(ResourceLimitExceeded):plan.prepare_palette(v,w,max_terms=2)

class ResearchTests(unittest.TestCase):
    def test_qsp_lcu(self):
        x=np.linspace(-1,1,9);r=qsp_response(x,[0,0,0]);np.testing.assert_allclose(r["response"],2*x*x-1,atol=1e-12)
        u=np.array([np.eye(2),[[0,1],[1,0]]]);p=lcu_block(u,[1,2j]);np.testing.assert_allclose(p["block"],(u[0]+2j*u[1])/3)
        np.testing.assert_allclose(p["unitary"].conj().T@p["unitary"],np.eye(4),atol=1e-10)
    def test_hhl_shor(self):
        a=np.array([[1.5,-.5],[-.5,1.5]]);r=hhl_demo(a,[1,0],scale=.25)
        self.assertAlmostEqual(r["fidelity"],1.,places=10);self.assertAlmostEqual(r["success_probability"],.15625)
        self.assertLess(r["postselected_phase_leakage"],1e-10)
        with self.assertRaises(ValidationError):hhl_demo(a,[1,0],scale=.3)
        self.assertEqual(set(shor_order_demo(15,2,shots=128,seed=1)["factors"]),{3,5})
    def test_adapt_krylov_subspace(self):
        r=adapt_vqe(PauliSum.from_dict({"X":1,"Z":1}),["Y"]);self.assertAlmostEqual(r["energy"],-np.sqrt(2),places=6)
        a=np.diag([1,2,4]);r=krylov_ritz(a,np.ones(3),steps=3);np.testing.assert_allclose(r["eigenvalues"],[1,2,4])
        s=subspace_eigensystem(np.eye(3)[:,:2],a);np.testing.assert_allclose(s["eigenvalues"],[1,2])
    def test_information(self):
        bell=np.array([1.,0,0,1])/np.sqrt(2)
        self.assertAlmostEqual(renyi_entropy(np.eye(2)/2,2),1)
        self.assertEqual(relative_entropy([1,0],[0,1]),float("inf"))
        self.assertAlmostEqual(holevo([[1,0],[0,1]],[.5,.5]),1)
        self.assertAlmostEqual(conditional_entropy(bell,[0]),-1)
        self.assertAlmostEqual(logarithmic_negativity(bell,[0]),1)
        self.assertAlmostEqual(helstrom([1,0],[0,1])["success_probability"],1)
        self.assertAlmostEqual(quantum_fisher_unitary([1,0],[[0,.5],[.5,0]]),1)
        X=np.array([[0,1],[1,0]]);Z=np.diag([1,-1])
        self.assertAlmostEqual(chsh(bell,[Z,X,(Z+X)/np.sqrt(2),(Z-X)/np.sqrt(2)])["value"],2*np.sqrt(2))
        from sansqrit.quantum.information import apply_channel
        np.testing.assert_allclose(apply_channel([1/np.sqrt(2)]*2,phase_damping(1)),np.eye(2)/2)
        c=graph_state(3,[(0,1),(1,2)]);self.assertEqual(len(c),5)
    def test_qec(self):
        r=hypergraph_product([[1,1]],[[1,1]]);self.assertEqual(r["logical_qubits"],1);self.assertFalse(np.any((r["hx"]@r["hz"].T)%2))
        h=[[1,1,0],[0,1,1]]
        self.assertEqual(erasure_decode(h,[1,0],[0])["correction"].tolist(),[1,0,0])
        self.assertTrue(belief_propagation(h,[1,0],[.05]*3)["converged"])
        self.assertIsNone(solve_gf2([[1],[1]],[0,1]))
    def test_kernel_leakage(self):
        from sansqrit.science_experiments import supervised_kernel
        with self.assertRaises(ValidationError):supervised_kernel([[1],[2],[3]],[0,0,1],[[1]],[0])
    def test_nonfinite_constraint(self):
        p=sq.ProblemIR.from_arrays([1],bounds=[(0,1)])
        self.assertFalse(p.check({"x0":float("nan")}).feasible)

class BusinessModels(unittest.TestCase):
    def test_all_new_lp_models(self):
        from sansqrit.decision import industry_a7 as m
        schedule=dict(duration=[1,1],start_cost=[[0,1,2],[0,1,2]],resource_capacity=[[1,1,1]],resource_use=[[1],[1]],earliest=[0,0],latest_finish=[3,3],precedence=[[0,1]])
        fixtures={
          m.settlement:(dict(payments=[[0,1,5],[1,0,5]],opening_cash=[0,0]),10),
          m.resource_schedule:(schedule,1),
          m.sequence:(dict(position_cost=[[0,1],[1,0]],precedence=[[0,1]]),0),
          m.multi_flow:(dict(nodes=3,edges=[[0,1],[1,2],[0,2]],capacity=[5,5,5],edge_cost=[1,1,6],commodities=[[0,2,3]]),6),
          m.restoration:(dict(nodes=3,edges=[[0,1],[1,2]],capacity=[4,4],repair_cost=[1,1],demand=[0,1,3],priority=[0,1,2],source=0,budget=2,supply=4),7),
          m.trade:(dict(unit_cost=[1,2],volume_capacity=[3,3],quantity=3,inventory_cost=[0,0]),3),
          m.stock:(dict(scenario_demand=[[1],[3]],scenario_probability=[.5,.5],unit_cost=[1],shortage_cost=[3],capacity=[3],budget=3),3),
          m.thermal:(dict(ambient=[30],unit_price=[1],heat_load=[0],cooling_capacity=[10],min_temperature=[20],max_temperature=[25],retention=0,cooling_effect=1,initial_temperature=25),5),
          m.stowage:(dict(slot_cost=[[0,2],[2,0]],mass=[1,1],slot_mass_limit=[1,1],slot_lever_arm=[-1,1],max_abs_moment=0,allowed=[[1,1],[1,1]]),0),
          m.mine:(dict(ore_grade=[1,2],period_output=[2],extraction_cost=[[1],[2]],extraction_capacity=[[4],[4]],ore_reserve=[4,4],min_grade=[1.5]),3),
          m.set_partition:(dict(covers=[[1,0,1],[0,1,1]],candidate_cost=[2,2,3],resource_limits=[2],resource_usage=[[1,1,1]]),3),
          m.minimax_reinsurance:(dict(scenario_loss=[[10],[20]],premium_per_fraction=[2],max_share=[1],premium_budget=2),2),
          m.coverage:(dict(coverage=[[1,0],[0,1]],costs=[1,1],weights=[2,3],budget=1),3),
          m.fixed_charge_transport:(dict(demand=[2],site_capacity=[2],unit_cost=[[1]],opening_cost=[3]),5),
          m.blend:(dict(costs=[1,2],quality=[[1,2]],quality_min=[1],quality_max=[2],total=2,available=[2,2]),2),
          m.flowsheet:(dict(net_material=[[1]],unit_cost=[2],process_capacity=[5],feed_available=[0],product_required=[3]),6),
          m.inverse_fit:(dict(response=[[1,0],[0,1]],observations=[1,2],prior=[0,0],lower=[0,0],upper=[3,3],regularization=.1),.3),
          m.dose_synthetic:(dict(influence=[[1]],min_output=[2],max_output=[3],max_intensity=[4],unit_cost=[1]),2),
          m.choose_candidate:(dict(candidate_properties=[[1],[2]],candidate_cost=[1,2],property_min=[2],property_max=[3]),2),
          m.quadratic_layout:(dict(interaction=[[0,1],[1,0]],distance=[[0,2],[2,0]],placement_cost=[[0,1],[1,0]]),4)
        }
        self.assertEqual(len(m.MODELS),40)
        for name,rid,scope,fn,fields in m.MODELS:
            with self.subTest(name=name):
                inputs,objective=fixtures[fn];r=sq.run(name,**inputs)
                self.assertTrue(r.feasible);self.assertAlmostEqual(r.objective,objective,places=6)
    def test_all_new_science_models(self):
        from sansqrit.decision.science_a7 import MODELS
        data=dict(train_features=[[0],[1],[2],[3]],train_labels=[0,0,1,1],test_features=[[.1],[2.9]],test_labels=[0,1])
        fixtures={"classification":data,"regression":data,"energy":{"terms":{"Z":1}},"pricing":{"terminal_prices":[10,20],"probability":[.5,.5],"strike":15,"discount":1,"option_kind":"call"},"expectation":{"values":[0,4],"probability":[.5,.5]}}
        for name,rid,scope,kind in MODELS:
            with self.subTest(name=name):
                r=sq.run(name,**fixtures[kind]);self.assertTrue(r.feasible);self.assertTrue(np.isfinite(r.objective));self.assertIsNotNone(r.passport.baseline_objective)
    def test_special(self):
        from sansqrit.decision.special_a7 import MODELS
        cases={
          "finance.market_risk_var":dict(losses=[0,5,10],probability=[.3,.5,.2],confidence=.7),
          "insurance.reserve_estimation":dict(cumulative_triangle=[[10,20],[15]]),
          "chemistry.reaction_barriers":dict(reactant_terms={"Z":1},transition_terms={"Z":.5}),
          "chemistry.excited_states":dict(terms={"Z":1}),
          "telecom.quantum_network_planning":dict(link_probability=[.5,.5],swap_probability=.9,rounds=3,trials=2000),
          "security.cryptographic_inventory":dict(inventory=[{"asset":"demo","algorithm":"RSA-2048"}]),
          "security.pqc_interoperability":dict(algorithm="ML-KEM-768"),
          "security.qkd_protocol_evaluation":dict(pulses=100,intercept_resend=False)}
        for name,*_ in MODELS:
            if name=="security.pqc_interoperability" and not shutil.which("openssl"):continue
            with self.subTest(name=name):
                try:r=sq.run(name,**cases[name],seed=1)
                except FeatureNotAvailableError:
                    if name=="security.pqc_interoperability":continue
                    raise
                self.assertTrue(r.feasible);self.assertTrue(np.isfinite(r.objective))
        self.assertEqual(len(sq.list_functions()),113)
        self.assertEqual(sq.list_functions(),sq.list_functions(include_unavailable=True))
    def test_industry_qaoa(self):
        r=sq.run("finance.settlement_netting",payments=[[0,1,1],[1,0,1]],opening_cash=[0,0],compare_quantum=True,seed=1)
        self.assertTrue(r.feasible);self.assertTrue(r.quantum["ran"]);self.assertEqual(r.quantum["exact_qubo_objective"],2)
        with self.assertRaises(Exception):sq.plan("construction.building_energy_control",ambient=[30],unit_price=[1],heat_load=[0],cooling_capacity=[10],min_temperature=[20],max_temperature=[25],retention=0,cooling_effect=1,initial_temperature=25,compare_quantum=True)

    def test_workbook(self):
        from sansqrit.business_wizard import create_template,run_workbook
        try:import openpyxl
        except ImportError:self.skipTest("optional openpyxl unavailable")
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"test.xlsx";create_template("optimization.knapsack",p,example={"values":[6,5,4],"weights":[3,2,2],"capacity":4})
            self.assertEqual(run_workbook(p,dry_run=False).objective,9)
            wb=openpyxl.load_workbook(p);wb["Request"]["B3"]="=1+1";wb.save(p);wb.close()
            with self.assertRaises(ValidationError):run_workbook(p,dry_run=False)
