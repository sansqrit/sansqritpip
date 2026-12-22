"""Native-gate state preparation, dynamic teleportation verification and arithmetic."""
from __future__ import annotations
import math
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import StatevectorSimulator,apply_matrix
from .quantum.textbook import teleport_state
from .compiler_a7 import instrument

def _multiplex(c,target,controls,angles,axis):
    """Gray-code uniformly controlled rotations, exact cyclic CNOT network."""
    size=1<<len(controls)
    if len(angles)!=size:raise ValidationError("multiplexed angle count")
    if not controls:
        c.append(axis,[target],[float(angles[0])]);return
    gray=[i^(i>>1) for i in range(size)]
    # Walsh coefficients; integer control word is little-endian.
    theta=[sum((-1 if (j&g).bit_count()%2 else 1)*float(angles[j]) for j in range(size))/size for g in gray]
    for i,g in enumerate(gray):
        c.append(axis,[target],[theta[i]])
        bit=(g^gray[(i+1)%size]).bit_length()-1
        c.cx(controls[bit],target)

def prepare_state(values,*,probabilities=False,max_qubits=8):
    """Prepare normalized complex amplitudes or real probabilities using only
    RY, RZ and CNOT. Fidelity, exact phase and native depth are verified.
    Arbitrary state preparation is inherently exponential, hence explicit cap.
    """
    if type(max_qubits)!=int or not 1<=max_qubits<=8:raise ValidationError("state prep width cap 1..8")
    raw=np.asarray(values)
    if raw.ndim!=1 or raw.size<2 or raw.size&(raw.size-1):raise ValidationError("power of two amplitude/probability vector required")
    n=raw.size.bit_length()-1
    if n>max_qubits:raise ResourceLimitExceeded("state preparation width")
    if probabilities:
        if np.iscomplexobj(raw) or not np.isfinite(raw).all() or np.any(raw<0) or not np.isclose(raw.sum(),1,atol=1e-12,rtol=0):raise ValidationError("normalized nonnegative probabilities required")
        v=np.sqrt(raw.astype(float)).astype(complex)
    else:
        v=np.asarray(raw,complex)
        if not np.isfinite(v).all() or not np.isclose(np.vdot(v,v).real,1,atol=1e-12,rtol=0):raise ValidationError("normalized finite amplitudes required")
    c=CircuitIR(n);mag=np.abs(v)
    for q in reversed(range(n)):
        a=[]
        for block in mag.reshape(-1,1<<(q+1)):
            left=np.linalg.norm(block[:1<<q]);right=np.linalg.norm(block[1<<q:])
            a.append(2*math.atan2(right,left) if left or right else 0.)
        _multiplex(c,q,list(range(q+1,n)),a,"Ry")
    phase=np.angle(v)
    for q in range(n):
        pairs=phase.reshape(-1,2)
        _multiplex(c,q,list(range(q+1,n)),pairs[:,1]-pairs[:,0],"Rz")
        phase=(pairs[:,1]+pairs[:,0])/2
    c.global_phase=float(phase[0])
    actual=StatevectorSimulator(max_qubits=max_qubits).statevector(c)
    err=float(np.max(np.abs(v-actual)));fidelity=float(abs(np.vdot(v,actual))**2)
    if err>1e-9:raise ValidationError("state preparation proof failed")
    return {"circuit":c,"fidelity":min(1.,fidelity),"max_amplitude_error":err,"depth":c.depth(),"gate_count":len(c),"entanglers":sum(i.name=="CNOT" for i in c),"ancillas":0,"scope":"exact floating native RY/RZ/CNOT preparation within declared width"}

def teleport_report(state,*,shots=4096,seed=0):
    """Verify all four exact classical branches plus seeded trajectory samples.
    Bob's output is independently checked after tracing out measured wires.
    """
    v=np.asarray(state,complex)
    if v.shape!=(2,) or not np.isfinite(v).all() or not np.isclose(np.vdot(v,v).real,1,atol=1e-12,rtol=0):raise ValidationError("normalized one-qubit state required")
    if type(shots)!=int or not 1<=shots<=100000:raise ValidationError("teleport shot bound")
    c=CircuitIR(3,2)
    prep=np.column_stack([v,[-v[1].conjugate(),v[0].conjugate()]])
    c.unitary(prep,[0]);c.h(1).cx(1,2).cx(0,1).h(0)
    c.measure(0,0).measure(1,1);c.x(2,condition=(1,1)).z(2,condition=(0,1))
    # Instrument Choi vectorization: first d entries correspond to input |0>.
    channels=instrument(c);target=np.outer(v,v.conj());branches=[]
    for b,J in sorted(channels.items()):
        rho=J[:8,:8];p=float(np.trace(rho).real)
        bob=np.trace(rho.reshape(2,4,2,4),axis1=1,axis2=3)/p
        err=float(np.max(np.abs(bob-target)))
        if err>1e-10 or abs(p-.25)>1e-10:raise ValidationError("teleport branch verification failed")
        branches.append({"bits":format(b,"02b"),"probability":p,"bob_density_error":err,"fidelity":float(np.vdot(v,bob@v).real)})
    sampled=teleport_state(v,shots=shots,seed=seed)
    counts=sampled.counts;freq={format(b,"02b"):sum(n for bits,n in counts.items() if bits[-2:]==format(b,"02b"))/shots for b in range(4)}
    return {"circuit":c,"branches":branches,"sampled_fidelity":sampled.answer,"sampled_branch_frequencies":freq,"shots":shots,"seed":seed}

def _controlled_x(c,controls,target,scratch):
    """Lower controlled X to X/CNOT/Toffoli with clean scratch."""
    controls=list(controls)
    if not controls:c.x(target);return
    if len(controls)==1:c.cx(controls[0],target);return
    if len(controls)==2:c.ccx(controls[0],controls[1],target);return
    if len(scratch)<len(controls)-2:raise ValidationError("insufficient clean ancillas")
    chain=[(controls[0],controls[1],scratch[0])]
    for j in range(2,len(controls)-1):chain.append((scratch[j-2],controls[j],scratch[j-1]))
    for a,b,t in chain:c.ccx(a,b,t)
    c.ccx(scratch[len(controls)-3],controls[-1],target)
    for a,b,t in reversed(chain):c.ccx(a,b,t)

def arithmetic(width,operation,*,max_gates=100000):
    """Reversible modular add/subtract/multiply-accumulate/less-than oracle.
    X/CNOT/Toffoli only, little-endian registers; scratch initialized to zero
    and uncomputed for every controlled operation.
    """
    if type(width)!=int or not 1<=width<=5 or operation not in ("add","subtract","multiply","less_than"):raise ValidationError("arithmetic width 1..5 and supported operation")
    if type(max_gates)!=int or not 1<=max_gates<=100000:raise ValidationError("gate cap")
    w=width
    data=3*w if operation=="multiply" else 2*w+1 if operation=="less_than" else 2*w
    anc=max(0,2*w-2) if operation=="less_than" else max(0,w-1) if operation=="multiply" else max(0,w-2)
    c=CircuitIR(data+anc);scratch=list(range(data,data+anc))
    def mc(cs,t):
        if len(c)+max(1,2*len(cs)-3)>max_gates:raise ResourceLimitExceeded("arithmetic gate budget")
        _controlled_x(c,cs,t,scratch)
    def add_bit(cs,target,start):
        for j in reversed(range(start+1,len(target))):mc(cs+target[start:j],target[j])
        mc(cs,target[start])
    A=list(range(w));B=list(range(w,2*w))
    if operation in ("add","subtract"):
        for i in range(w):add_bit([A[i]],B,i)
        if operation=="subtract":c=c.inverse()
    elif operation=="multiply":
        P=list(range(2*w,3*w))
        for i in range(w):
            for j in range(w-i):add_bit([A[i],B[j]],P,i+j)
    else:
        # For a<b there is exactly one largest differing bit, where a=0,b=1.
        # Enumerate higher equal prefixes, leave lower bits unconstrained.
        for i in range(w):
            for prefix in range(1<<(w-i-1)):
                ones=[B[i]];zeros=[A[i]]
                for j in range(i+1,w):
                    pair=[A[j],B[j]]
                    (ones if prefix>>(j-i-1)&1 else zeros).extend(pair)
                if len(c)+2*len(zeros)+max(1,2*(len(ones)+len(zeros))-3)>max_gates:raise ResourceLimitExceeded("arithmetic gate cap")
                for q in zeros:c.x(q)
                mc(ones+zeros,2*w)
                for q in reversed(zeros):c.x(q)
    return {"circuit":c,"operation":operation,"width":w,"data_wires":data,"clean_ancillas":anc,"native_gates":len(c)}

def verify_arithmetic(width,operation):
    """Exhaustive classical truth table on every data input; independently
    simulate all basis states at widths <=2, including ancilla cleanliness.
    """
    r=arithmetic(width,operation);c=r["circuit"];data=r["data_wires"];m=(1<<width)-1
    if data>15:raise ResourceLimitExceeded("arithmetic verification truth table")
    cases=1<<data
    for x in range(cases):
        a=x&m;b=x>>width&m
        if operation=="add":expected=a|(((a+b)&m)<<width)
        elif operation=="subtract":expected=a|(((b-a)&m)<<width)
        elif operation=="multiply":expected=(x&((1<<(2*width))-1))|((((x>>(2*width))+a*b)&m)<<(2*width))
        else:expected=x^((a<b)<<(2*width))
        z=x
        for i in c:
            if all(z>>q&1 for q in i.qubits[:-1]):z^=1<<i.qubits[-1]
        if z!=expected:raise ValidationError("arithmetic truth table or clean ancilla failed")
        if width<=2:
            initial=np.zeros(1<<c.n_qubits);initial[x]=1
            y=StatevectorSimulator(max_qubits=10).statevector(c,initial)
            if not np.isclose(y[expected],1,atol=1e-10):raise ValidationError("independent statevector arithmetic check failed")
    return {k:v for k,v in r.items() if k!="circuit"}|{"truth_table_cases":cases,"ancilla_cleanup_verified":True,"statevector_all_cases":width<=2}
