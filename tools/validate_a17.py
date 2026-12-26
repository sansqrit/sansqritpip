"""Reproduce bounded Alpha 17 numerical evidence; no external hardware calls."""
import json,sys,platform,time,tracemalloc,math
from pathlib import Path
import numpy as np,scipy
from sansqrit import __version__
from sansqrit.quantum.circuit_ir import CircuitIR,bell_circuit
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.simulator import StatevectorSimulator
from sansqrit.chemistry_a17 import *
from sansqrit.compiler_a17 import *
from sansqrit.execution_a17 import *
from sansqrit.science_a17 import *
from sansqrit.research_a17 import *
from sansqrit.matrix_a17 import lookup_study,Expr
from sansqrit.matrix_a9 import matrix
from sansqrit.business_a17 import rolling_reoptimize
from sansqrit.problem.ir import ProblemIR

def measured(fn):
    tracemalloc.start();t=time.perf_counter()
    try:
        result=fn();sec=time.perf_counter()-t;peak=tracemalloc.get_traced_memory()[1]
    finally:tracemalloc.stop()
    return result,{"seconds":sec,"python_peak_traced_bytes":peak}

def main(out):
    out=Path(out)
    m=h2_model();H=m["qubit_hamiltonian"].to_matrix();ix=m["sector_basis"]
    report={"version":__version__,"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"platform":platform.platform(),"timing_scope":"local single invocation; Python allocations only, excludes untraced native allocations; no speed guarantee"}
    chem={k:m[k] for k in ("distance","distance_units","basis","energy_units","electrons","active_spin_orbitals","nuclear_repulsion","constant_in_terms","rhf_energy","fci_energy")}
    chem["sector_eigenvalue_error"]=float(np.max(np.abs(np.linalg.eigvalsh(H[np.ix_(ix,ix)])-m["sector_energies"])))
    chem["response"]=[h2_response(parameter=p) for p in ("distance","exponent","coefficient")]
    chem["encoding"]={}
    for enc in ("parity","fenwick"):
        r=fermion_encoding(4,m["fermionic_terms"],encoding=enc)
        chem["encoding"][enc]=float(np.max(np.abs(np.linalg.eigvalsh(r["hamiltonian"].to_matrix())-np.linalg.eigvalsh(H))))
    chem["dipole_au"]=m["dipole_au"].tolist()
    chem["frozen_hf_energy"]=active_sector(4,2,m["fermionic_terms"],active=[2,3],frozen_occupied=[0,1])["ground_energy"]
    report["chemistry"]=chem
    c=CircuitIR(1).x(0)
    report["zne"]=zne_experiment(c,PauliSum(1,{"Z":1}),p=.04,shots=20000,seed=0)
    _,u=np.linalg.eigh(H[np.ix_(ix,ix)]);psi=np.zeros(16,complex);psi[ix]=u[:,0]
    rho=.85*np.outer(psi,psi.conj())+.15*np.outer(np.eye(16)[:,0],np.eye(16)[:,0])
    report["symmetry"]=symmetry_energy(rho,m["qubit_hamiltonian"],particles=2,shots=20000,seed=3)
    L={"logical_qubits":2,"logical_operations":1000,"logical_depth":200,"t_count":500}
    A={"physical_error":.001,"threshold":.01,"target_failure":.0011,"prefactor":.1,"cycle_seconds":1e-6,"patch_factor":2,"cycles_per_logical_layer":1,"factory_physical_qubits":1000,"factory_t_per_cycle":.02,"factories":2}
    report["ft"]={"base":ft_estimate(L,A),"sensitivity":ft_sensitivity(L,A,[.0005,.001,.002])}
    rng=np.random.default_rng(84);report["givens_synthesis"]=[]
    for n in [2]*10+[3]*2:
        d=1<<n;u,_=np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))
        r,measurement=measured(lambda:givens_synthesis(u))
        v=r["circuit"].unitary_matrix(max_qubits=3)
        error=float(np.max(np.abs(u-v)));assert error<1e-9
        report["givens_synthesis"].append({"qubits":n,"max_element_error":error,"cnot":sum(i.name=="CNOT" for i in r["circuit"]),"gates":len(r["circuit"]),**measurement})
    c=CircuitIR(4).h(0).h(0).rz(.3,1).cz(1,2).rz(.1,2).cx(0,3).h(3)
    schedule=commuting_schedule(c);report["commuting"]={k:v for k,v in schedule.items() if k!="circuit"}
    report["preset_candidates"]=[]
    for level in range(4):
        r=optimized_candidates(c,level=level)
        report["preset_candidates"].append({"level":level,"selected":r["selected"]["name"],"seconds":r["seconds"],"rows":[{k:v for k,v in q.items() if k!="circuit"} for q in r["candidates"]],"rejections":r["rejections"]})
    report["path_sum"]=[]
    for n in range(2,7):
        c=CircuitIR(n)
        for j in range(n):c.h(j).rz(float(rng.uniform(-2,2)),j)
        for j in range(n-1):c.cx(j,j+1)
        c.h(0)
        r,tm=measured(lambda:path_sum(c));v,base=measured(lambda:StatevectorSimulator(max_qubits=n).statevector(c))
        err=float(np.max(np.abs(v-np.array([r["amplitudes"].get(i,0) for i in range(1<<n)]))));assert err<1e-10
        mag,mt=measured(lambda:stabilizer_renyi2(c))
        report["path_sum"].append({"qubits":n,"max_element_error":err,"paths":r["paths"],"path_growth":r["path_growth"],"path":tm,"dense":base,"magic":{**mag,**mt}})
    report["magic_fixtures"]={"bell":stabilizer_renyi2(bell_circuit()),"T_state":stabilizer_renyi2(CircuitIR(1).h(0).t(0))}
    a=matrix(rng.normal(size=(4,4)));b=matrix(rng.normal(size=(4,4)));e=Expr("matmul",(4,4),(Expr("matmul",(4,4),(a,b)),a))
    report["lookup_study"]=[{"capacity":cap,**lookup_study(e,[(i,i) for i in range(4)],repeats=8,max_cache_entries=cap)} for cap in (16,64,512)]
    report["dispatch"]=[]
    for c in (bell_circuit(),CircuitIR(2).h(0).t(0),CircuitIR(2).h(0).cx(0,1).t(1)):
        row={"auto":select_method(c,shots=5000)["selected"],"backends":[]}
        psi=StatevectorSimulator(max_qubits=2).statevector(c);truth=np.abs(psi)**2
        for backend in ("auto","dense","sparse"):
            r=sample(c,backend=backend,shots=5000,seed=12)
            f=np.array([r["counts"].get(format(j,"02b"),0)/5000 for j in range(4)])
            tv=float(np.sum(np.abs(f-truth))/2);assert tv<.06
            row["backends"].append({"backend":backend,"selected":r["selected"],"seconds":r["seconds"],"tv_distance":tv})
        report["dispatch"].append(row)
    report["adaptive_observe"]=adaptive_observe(CircuitIR(1).h(0),PauliSum(1,{"X":1,"Z":2}),total_shots=10000,seed=7)
    def problem(cap):
        p=ProblemIR(sense="max")
        for i in range(4):p.add_variable(str(i),vtype="binary")
        p.set_objective({str(i):i+1 for i in range(4)});p.add_constraint("cap",{str(i):1 for i in range(4)},"<=",cap);return p
    report["rolling"]=rolling_reoptimize([problem(2),problem(1),problem(3)],block_size=4)
    lock=lock_experiment(bell_circuit(),shots=1000,seed=10)
    (out/"a17_experiment_lock.json").write_text(json.dumps(lock,indent=2));assert replay_lock(lock)["matches"]
    (out/"a17_science_compiler_benchmarks.json").write_text(json.dumps(report,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else None))
    print("Validated science, compiler, matrix lookup, dispatch and rolling optimization fixtures.")
if __name__=="__main__":main(sys.argv[1])
