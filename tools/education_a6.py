"""Generate an executable small educational notebook and verify its code cells."""
import json
from pathlib import Path

cells=[
("markdown","# Sansqrit structured quantum simulation\nThese numerical exercises use local simulators. The statevector tests are bounded; structured 500-qubit results are not universal simulation."),
("code","import numpy as np\nimport sansqrit as sq\nfrom sansqrit.quantum import StatevectorSimulator, PauliSum, Parameter\nfrom sansqrit.weighted_dd import DDManager, circuit_state, encode_dd"),
("markdown","## Bell state and measurement\nExpected outcomes are 00 and 11; phase/amplitude check uses an independent statevector."),
("code","c=sq.CircuitIR(2).h(0).cx(0,1)\nd=circuit_state(c)\nassert np.allclose([d.entry(i,0) for i in range(4)],StatevectorSimulator().statevector(c))\nprint(sq.Emulator().run(c,backend='dd',shots=128,seed=7).counts)"),
("markdown","## Matrix engine\nThe weighted decision diagram stores a 2^500 by 2^500 identity as repeated structure; it does not enumerate the matrix."),
("code","m=DDManager()\nx=m.identity(500)\ny=x@x\nassert y.entry((1<<500)-1,(1<<500)-1)==1\nprint(y.node_count,len(encode_dd(y)))"),
("markdown","## Parameterized circuit\nThe exact small-state gradient is tested against the analytic derivative."),
("code","from sansqrit.quantum import gradient\nt=Parameter('theta')\np=sq.CircuitIR(1).ry(t,0)\nr=gradient(p,PauliSum(1,{'Z':1}),[.4])\nassert np.allclose(r.gradient,[-np.sin(.4)])\nprint(r.gradient)"),
("markdown","## One-line business optimization\nClassical knapsack reference; no quantum speedup claimed."),
("code","r=sq.run('optimization.knapsack',values=[6,5,4],weights=[3,2,2],capacity=4)\nassert r.feasible and r.objective==9\nprint(r.summary())"),
]
def main():
    p=Path("examples/v2/alpha6_workshop.ipynb");ns={}
    notebook=[]
    for idx,(kind,source) in enumerate(cells):
        cell={"cell_type":kind,"id":f"a6-{idx}","metadata":{},"source":source.splitlines(True)}
        if kind=="code":
            cell.update(execution_count=None,outputs=[]);exec(compile(source,f"cell-{idx}","exec"),ns)
        notebook.append(cell)
    p.write_text(json.dumps({"cells":notebook,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.12"}},"nbformat":4,"nbformat_minor":5},indent=2))
if __name__=="__main__":main()
