"""One-line API source LOC comparison for three equivalent synthetic models.
Only decision-call/model construction LOC counted; imports/data common excluded.
"""
import json,statistics
import numpy as np
import sansqrit as sq
from scipy.optimize import milp,Bounds,LinearConstraint,linprog

CASE=[
("knapsack",'''r=sq.run("optimization.knapsack", values=[6,5,4], weights=[3,2,2], capacity=4)
objective=r.objective''','''c=-np.array([6.,5.,4.])
A=np.array([[3.,2.,2.]])
constraint=LinearConstraint(A,-np.inf,4.)
res=milp(c,integrality=np.ones(3),bounds=Bounds(np.zeros(3),np.ones(3)),constraints=constraint)
if not res.success: raise RuntimeError(res.message)
objective=-res.fun'''),
("promotion",'''r=sq.run("retail.promotion_planning",incremental_value=[5,6,4],campaign_cost=[1,2,1],budget=2,product_group=["a","a","b"])
objective=r.objective''','''c=-np.array([5.,6.,4.])
A=np.array([[1.,2.,1.],[1.,1.,0.],[0.,0.,1.]])
constraint=LinearConstraint(A,-np.inf,[2.,1.,1.])
res=milp(c,integrality=np.ones(3),bounds=Bounds(np.zeros(3),np.ones(3)),constraints=constraint)
if not res.success: raise RuntimeError(res.message)
objective=-res.fun'''),
("advertising",'''r=sq.run("technology.advertising_allocation",return_per_spend=[4,2],min_spend=[0,1],max_spend=[3,4],budget=4)
objective=r.objective''','''c=-np.array([4.,2.])
A=np.array([[1.,1.]])
b=np.array([4.])
bounds=[(0.,3.),(1.,4.)]
res=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method="highs")
if not res.success: raise RuntimeError(res.message)
objective=-res.fun'''),
]
def main():
    rows=[]
    for name,a,b in CASE:
        x=dict(globals());y=dict(globals());exec(a,x);exec(b,y)
        assert abs(x["objective"]-y["objective"])<1e-8 and x["r"].feasible
        al=len(a.splitlines());bl=len(b.splitlines());rows.append({"case":name,"sansqrit_loc":al,"explicit_scipy_loc":bl,"objective":float(x["objective"]),"reduction":1-al/bl})
    print(json.dumps({"cases":rows,"median_loc_reduction":statistics.median(x["reduction"] for x in rows),"scope":"synthetic fixtures and one author-selected explicit SciPy implementation; excludes imports/data setup, not a formal usability study or universal code-size claim"},indent=2))
if __name__=="__main__":main()
