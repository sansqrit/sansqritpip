"""Bounded reversible-oracle circuits and entanglement protocols."""
import numpy as np
from .circuit_ir import CircuitIR
from .simulator import StatevectorSimulator
from .information import density,partial_trace,fidelity
from ..errors import ValidationError,ResourceLimitExceeded

def boolean_oracle(truth_table):
    """XOR truth-table oracle |x,y> -> |x,y xor f(x)> (input wires low bits)."""
    table=list(truth_table);n=len(table).bit_length()-1
    if not 1<=n<=8 or len(table)!=1<<n or any(v not in (0,1) for v in table):raise ValidationError("binary truth table for 1..8 inputs required")
    c=CircuitIR(n+1)
    for x,v in enumerate(table):
        if not v:continue
        zeros=[q for q in range(n) if not (x>>q)&1]
        for q in zeros:c.x(q)
        c.append("CNOT" if n==1 else "MCX",tuple(range(n+1)))
        for q in zeros:c.x(q)
    return c

def deutsch_jozsa_table(table,*,shots=32,seed=0):
    table=list(table);o=boolean_oracle(table);n=o.n_qubits-1
    if sum(table) not in (0,len(table)//2,len(table)):raise ValidationError("Deutsch-Jozsa constant/balanced promise violated")
    c=CircuitIR(n+1,n);c.x(n)
    for q in range(n+1):c.h(q)
    c.instructions.extend(o.instructions)
    for q in range(n):c.h(q)
    c.measure(list(range(n)),list(range(n)))
    counts=StatevectorSimulator(max_qubits=9,seed=seed).run(c,shots=shots)
    return {"answer":"constant" if counts.get("0"*n,0)==shots else "balanced","counts":counts,"circuit":c}

def increment(n,amount=1):
    """Modular constant addition on a little-endian register using controlled X."""
    if type(n)!=int or not 1<=n<=64 or type(amount)!=int:raise ValidationError("invalid modular addition")
    c=CircuitIR(n);amount%=1<<n
    for bit in range(n):
        if not (amount>>bit)&1:continue
        for target in range(n-1,bit,-1):
            wires=tuple(range(bit,target+1));c.append("CNOT" if len(wires)==2 else "MCX",wires)
        c.x(bit)
    return c

def entanglement_swapping():
    """Coherent Bell measurement + correction; qubits 0 and 3 end in Bell state."""
    c=CircuitIR(4).h(0).cx(0,1).h(2).cx(2,3).cx(1,2).h(1)
    c.cx(2,3).cz(1,3)
    state=StatevectorSimulator(max_qubits=4).statevector(c)
    r=partial_trace(state,[3,0]);bell=np.array([1,0,0,1])/np.sqrt(2)
    return {"circuit":c,"remote_density":r,"bell_fidelity":fidelity(r,bell),"method":"coherent ideal correction"}

def repetition_experiment(distance,probability,*,trials=10000,seed=0):
    """Independent bit flips + perfect majority correction, no circuit-level noise."""
    from math import comb
    if type(distance)!=int or not 3<=distance<=101 or distance%2!=1 or not 0<=probability<=1 or type(trials)!=int or not 1<=trials<=1_000_000:raise ValidationError("invalid repetition experiment")
    rng=np.random.default_rng(seed);errors=int(np.count_nonzero(rng.binomial(distance,probability,trials)>distance//2))
    p=errors/trials
    exact=sum(comb(distance,i)*probability**i*(1-probability)**(distance-i) for i in range(distance//2+1,distance+1))
    # Wilson 95% confidence interval handles zero events.
    z=1.95996398454;den=1+z*z/trials;center=(p+z*z/(2*trials))/den;radius=z*np.sqrt(p*(1-p)/trials+z*z/(4*trials**2))/den
    return {"logical_errors":errors,"trials":trials,"logical_error_rate":p,"ideal_binomial_reference":exact,"wilson_95":[max(0.,center-radius),min(1.,center+radius)],"seed":seed}
