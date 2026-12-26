"""Reproducible synthetic industry and linear-block differential evidence."""
import csv,json,pathlib,sys,time
from sansqrit.industry_a12 import synthetic_cases,cvrp_cases
from sansqrit.industry_a10 import fixture_catalog
from sansqrit.compiler import compile_circuit
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.compiler_a12 import linear_map
import numpy as np
def run(queue,out):
    selected={r["id"] for r in list(csv.DictReader(open(queue)))[:200]}
    report={"version":"2.0.0a12","industry":[],"linear":[]}
    for name,fixture in fixture_catalog().items():
        if fixture["id"] not in selected:continue
        try:
            cases=synthetic_cases(name,seed=123,cases=2)
            report["industry"].append({"id":fixture["id"],"name":name,"status":"passed" if cases else "no_objective_field","cases":cases})
        except Exception as e:report["industry"].append({"id":fixture["id"],"name":name,"status":"failed","reason":str(e)})
        print(fixture["id"],report["industry"][-1]["status"],flush=True)
    if "IND-051" in selected:
        try:report["industry"].append({"id":"IND-051","name":"logistics.vehicle_routing","status":"passed","cases":cvrp_cases()})
        except Exception as e:report["industry"].append({"id":"IND-051","name":"logistics.vehicle_routing","status":"failed","reason":str(e)})
    rng=np.random.default_rng(123)
    for n in (2,3,4,5,8,16,32):
        for trial in range(5):
            c=CircuitIR(n)
            for j in range(40):
                a,b=map(int,rng.choice(n,2,replace=False));c.cx(a,b)
            t=time.perf_counter();r=compile_circuit(c,optimize=False,linear_reversible=True,verify=n<=5)
            report["linear"].append({"width":n,"trial":trial,"before":len(c),"after":len(r.circuit),"depth_before":c.depth(),"depth_after":r.circuit.depth(),"exact_map":linear_map(n,c)==linear_map(n,r.circuit),"seconds":time.perf_counter()-t,"verification":r.verification})
    pathlib.Path(out).write_text(json.dumps(report,indent=2))
if __name__=="__main__":run(*sys.argv[1:])
