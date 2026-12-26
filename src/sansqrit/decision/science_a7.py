"""One-call small research comparisons on caller supplied scientific data.
These functions are educational experiments rather than deployment decisions."""
import time
import numpy as np
from ..contracts import ExecutionMode,Maturity,ResourceEstimate
from ..errors import ValidationError
from ..registry import DecisionFunction,register
from ..solvers.base import SolveOutcome
from ..evidence import Check
from ._common import manifest,spec,make_plan,assemble
from ..science_experiments import supervised_kernel,energy_experiment,discrete_expectation

class ScienceExperiment(DecisionFunction):
    def __init__(self,name,rid,scope,kind):
        self.kind=kind
        if kind in ("classification","regression"):
            fields=["train_features","train_labels","test_features","test_labels"]
        elif kind=="energy":fields=["terms"]
        elif kind=="pricing":fields=["terminal_prices","probability","strike","discount","option_kind"]
        else:fields=["values","probability"]
        self.fields=fields
        self.manifest=manifest(name,scope,scope,domain=name.split(".")[0],inputs=[spec(k,{"terms":"dict[pauli] -> float","option_kind":"str"}.get(k,"array or scalar")) for k in fields],
         outputs=["research_metric","baseline","diagnostics"],solvers=["local-statevector-experiment"],register_ids=[rid],keywords=name.replace(".","_").split("_"),
         example=f'sq.describe("{name}")',limitations="Educational, caller-supplied bounded data/Hamiltonian; comparison is local simulation, not hardware advantage or commercial or clinical certification.",maturity=Maturity.EDUCATIONAL,modes=(ExecutionMode.SIMULATOR,))
        self.manifest.default_mode=ExecutionMode.SIMULATOR
    def validate(self,d):
        if set(self.fields)-set(d):raise ValidationError("missing required experiment inputs")
        return d
    def takes_time_limit(self,options):
        return False
    def plan(self,inputs,request):
        # Fixed maximum working envelope for bounded kernels/simulation. No hardware submission.
        return make_plan(self.manifest,request,solver="local-statevector-experiment",baseline="classical-reference",resources=ResourceEstimate(memory_bytes=32<<20,representation="bounded dense reference",notes="modeled conservative numeric working envelope; not process RSS"),reasons=["explicit educational statevector experiment with independent classical comparison"])
    def execute(self,d,request,plan):
        if request.time_limit is not None:raise ValidationError("these bounded educational experiments do not enforce wall time; omit time_limit")
        seed=request.seed if request.seed is not None else 0;t=time.perf_counter()
        if self.kind in ("classification","regression"):
            r=supervised_kernel(**d,classification=self.kind=="classification");q=r["quantum_metric"];b=r["baseline_metric"];sense="max" if self.kind=="classification" else "min"
            valid=np.isfinite([q,b]).all() and (0<=q<=1 and 0<=b<=1 if sense=="max" else q>=0 and b>=0)
            check=Check("finite held-out metrics and disjoint feature rows",bool(valid),"accuracy or RMSE independently evaluated on supplied holdout")
        elif self.kind=="energy":
            r=energy_experiment(d["terms"],seed=seed);q=r["variational_energy"];b=r["exact_energy"];sense="min"
            check=Check("variational lower bound",bool(np.isfinite([q,b]).all() and q>=b-1e-7),"variational energy must be above exact ground energy; convergence separately reported")
        else:
            if self.kind=="pricing":
                x=np.asarray(d["terminal_prices"],float);strike=float(d["strike"]);discount=float(d["discount"])
                if not np.isfinite([strike,discount]).all() or strike<0 or not 0<discount<=1 or np.any(x<0) or d["option_kind"] not in ("call","put"):raise ValidationError("invalid synthetic option payoff inputs")
                values=discount*np.maximum((x-strike) if d["option_kind"]=="call" else (strike-x),0)
            else:values=d["values"]
            r=discrete_expectation(values,d["probability"],seed=seed);q=r["estimate"];b=r["exact_mean"];sense="min"
            v=np.asarray(values,float)
            check=Check("payoff range and finite estimate",bool(np.isfinite([q,b]).all() and v.min()-1e-8<=q<=v.max()+1e-8),"finite-shot error is shown, not certified convergence")
        # Objective for these research experiments is metric, not a minimization action.
        elapsed=time.perf_counter()-t
        out=SolveOutcome("local-statevector-experiment","feasible",objective=q,runtime=elapsed)
        baseline=SolveOutcome("classical-reference","feasible",objective=b,runtime=float(r.get("baseline_seconds",0)))
        # Do not represent absent baseline timing as a measured zero time or use generic
        # positive gap language for signed energy/payoff; the report gives both values.
        result=assemble(self.manifest,plan,outcome=out,solution=r,objective=q,checks=[check],sense=sense,report=r,baseline=baseline,executed_mode=ExecutionMode.SIMULATOR,maturity=Maturity.EDUCATIONAL.value)
        if self.kind in ("pricing","expectation"):result.passport.gap_to_baseline=None
        result.passport.verdict=f"Educational experiment; quantum simulation metric {q:.8g}, classical reference {b:.8g}. Neither superiority nor domain validation established."
        return result

MODELS=[
("finance.credit_risk","IND-003","Binary classification of caller-provided synthetic feature vectors; not creditworthiness determination","classification"),
("insurance.claims_triage","IND-010","Binary synthetic claims feature classification; not adjudication","classification"),
("insurance.premium_modeling","IND-012","Held-out numerical regression on supplied premium target data; not pricing certification","regression"),
("chemistry.ligand_screening","IND-016","Binary provided-descriptor kernel experiment; no molecule generation or activity certification","classification"),
("chemistry.protein_ligand_scoring","IND-018","Numerical regression on caller-supplied descriptors and reference scores; no docking","regression"),
("health.medical_image_classification","IND-024","Educational classification of deidentified precomputed synthetic feature vectors; not medical diagnosis or image ingestion","classification"),
("energy.renewable_forecasting","IND-039","Precomputed historical future-free feature vectors and explicit chronological holdout regression; caller must enforce temporal semantics","regression"),
("mobility.crash_surrogate_modeling","IND-053","Regression on provided simulation descriptors; not a safety prediction or crash certification","regression"),
("manufacturing.predictive_maintenance","IND-060","Binary provided-feature held-out classification, not equipment control","classification"),
("manufacturing.quality_inspection","IND-063","Binary caller-supplied defect descriptors; no image extraction","classification"),
("retail.demand_forecasting","IND-073","Held-out regression on caller-prepared lagged features; no automated time-series feature generation","regression"),
("telecom.network_anomaly_detection","IND-079","Supervised binary classification on labelled telemetry features, not unsupervised anomaly detection","classification"),
("semiconductor.defect_classification","IND-084","Binary provided-defect-descriptor classification; no image or fab integration","classification"),
("climate.weather_surrogate","IND-104","Regression on caller-supplied simulated descriptors; not weather forecasting","regression"),
("technology.recommendation_ranking","IND-109","Provided features and target relevance regression; no ranking policy or user profile inference","regression"),
("chemistry.active_space_electronic_structure","IND-014","Small active-space Pauli Hamiltonian VQE vs exact diagonalization","energy"),
("chemistry.catalyst_design","IND-027","Ground energy of caller-supplied catalyst active-space Hamiltonian","energy"),
("chemistry.nitrogen_fixation","IND-028","Small supplied active-space Hamiltonian VQE reference, not full reaction calculation","energy"),
("chemistry.carbon_capture_sorbents","IND-029","Small provided sorbent Hamiltonian VQE reference, no sorption property prediction","energy"),
("materials.correlated_materials","IND-033","Small correlated model Pauli Hamiltonian VQE vs diagonalization","energy"),
("materials.defect_energetics","IND-034","Single supplied defect Hamiltonian ground-state estimate, not formation-energy workflow","energy"),
("energy.battery_electrolyte_design","IND-042","Small supplied electrolyte Hamiltonian ground energy, not electrolyte formulation","energy"),
("energy.hydrogen_catalysts","IND-043","Small supplied hydrogen catalyst Hamiltonian reference","energy"),
("mobility.ev_battery_chemistry","IND-049","Small supplied battery Hamiltonian reference, no electrochemical performance claim","energy"),
("semiconductor.electronic_materials","IND-085","Ground energy of supplied electronic model","energy"),
("agriculture.fertilizer_catalyst_research","IND-087","Supplied small catalyst Hamiltonian ground energy only","energy"),
("climate.carbon_capture_materials","IND-103","Supplied small materials Hamiltonian ground energy only","energy"),
("finance.derivative_pricing","IND-002","Discounted expected European call/put payoff on supplied finite scenarios; not market calibrated or investment guidance","pricing"),
("finance.counterparty_exposure","IND-007","Expected supplied scenario exposure; no netting-set or credit simulation","expectation"),
("insurance.catastrophe_risk","IND-009","Expected supplied finite scenario losses, not hazard modeling or actuarial certification","expectation"),
]
for m in MODELS:register(ScienceExperiment(*m))
