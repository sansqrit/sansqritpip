"""Bounded reversible modular arithmetic and educational QKD reference."""
from __future__ import annotations
import numpy as np
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import StatevectorSimulator
from .errors import ValidationError,ResourceLimitExceeded

def modular_add(width,*,inverse=False,max_operations=10000):
    """Ancilla-free |a>|b> -> |a>|(a+b) mod 2**width>.
    Registers little endian; a wires 0..width-1, b wires width..2*width-1.
    High-control gates are explicit; hardware decomposition costs are separate.
    """
    if type(width)!=int or not 1<=width<=32:raise ResourceLimitExceeded("adder width 1..32")
    if width*(width+1)//2>max_operations:raise ResourceLimitExceeded("adder gate budget")
    c=CircuitIR(2*width)
    for i in range(width):
        for j in range(width-1,i,-1):
            control=[i]+list(range(width+i,width+j));target=width+j
            if len(control)==2:c.ccx(*control,target)
            else:c.mcx(control,target)
        c.cx(i,width+i)
    return c.inverse() if inverse else c

def verify_adder(width,*,max_width=5):
    if not 1<=width<=min(max_width,5):raise ResourceLimitExceeded("exhaustive adder verification width")
    c=modular_add(width);rev=modular_add(width,inverse=True);mask=(1<<width)-1
    def klassical(c,k):
        for i in c:
            controls=i.qubits[:-1]
            if all(k>>q&1 for q in controls):k^=1<<i.qubits[-1]
        return k
    for a in range(1<<width):
        for b in range(1<<width):
            k=a|(b<<width);expected=a|(((a+b)&mask)<<width)
            if klassical(c,k)!=expected or klassical(rev,expected)!=k:raise ValidationError("adder truth table mismatch")
    # Independent numerical statevector reference for all <=3 bit pairs.
    if width<=3:
        sim=StatevectorSimulator(max_qubits=6)
        for k in range(1<<(2*width)):
            x=np.zeros(1<<(2*width));x[k]=1
            y=sim.statevector(c,x)
            if not np.isclose(y[klassical(c,k)],1):raise ValidationError("adder amplitude mismatch")
    return {"width":width,"truth_table_cases":1<<(2*width),"gates":len(c),"ancillas":0,"inverse_verified":True,"statevector_verified":width<=3}

def bb84(bits=10000,*,intercept_probability=0.,channel_bitflip=0.,seed=0):
    """Educational ideal BB84 with random basis intercept/resend and independent
    sifted bit errors. No encryption implementation, privacy amplification,
    authentication or claim of deployability.
    """
    if type(bits)!=int or not 100<=bits<=1_000_000 or not 0<=intercept_probability<=1 or not 0<=channel_bitflip<=1:raise ValidationError("invalid educational BB84 workload")
    rng=np.random.default_rng(seed)
    alice=rng.integers(2,size=bits);ab=rng.integers(2,size=bits);bb=rng.integers(2,size=bits);eb=rng.integers(2,size=bits)
    intercept=rng.random(bits)<intercept_probability
    eve=np.where(eb==ab,alice,rng.integers(2,size=bits));source=np.where(intercept,eve,alice);basis=np.where(intercept,eb,ab)
    bob=np.where(bb==basis,source,rng.integers(2,size=bits))^(rng.random(bits)<channel_bitflip)
    sift=ab==bb;n=int(sift.sum());errors=int(np.count_nonzero(alice[sift]!=bob[sift]))
    from .qec_a9 import wilson
    base=.25*intercept_probability;theory=base+channel_bitflip-2*base*channel_bitflip
    return {"sent":bits,"sifted":n,"errors":errors,"qber":errors/n,"qber_95_interval":wilson(errors,n),"expected_qber":theory,"seed":seed,"scope":"educational Born-probability BB84 Monte Carlo, no real key or security proof"}

def isometry_complete(columns,*,max_qubits=5):
    """Complete a finite orthonormal column isometry to a dense unitary.
    Columns map the first k computational basis states; no native synthesis claim.
    """
    from scipy.linalg import null_space
    a=np.asarray(columns,complex)
    if a.ndim!=2 or a.shape[0]<2 or a.shape[0]&(a.shape[0]-1) or not 1<=a.shape[1]<=a.shape[0] or not np.isfinite(a).all():raise ValidationError("invalid isometry")
    n=a.shape[0].bit_length()-1
    if n>min(max_qubits,5):raise ResourceLimitExceeded("dense isometry dimension")
    if not np.allclose(a.conj().T@a,np.eye(a.shape[1]),atol=1e-10):raise ValidationError("isometry columns not orthonormal")
    u=np.column_stack((a,null_space(a.conj().T)))
    if not np.allclose(u.conj().T@u,np.eye(len(u)),atol=1e-10):raise ValidationError("completion failed")
    c=CircuitIR(n);c.append("unitary",list(reversed(range(n))),matrix=u)
    return {"circuit":c,"columns":a.shape[1],"unitarity_error":float(np.linalg.norm(u.conj().T@u-np.eye(len(u)))),"scope":"bounded dense reference; native gate decomposition not provided"}

def e91(trials=10000,*,visibility=1.,seed=0):
    """Educational Bell-pair CHSH and shared-Z QBER on a Werner-type mixture.
    Visibility mixes |Phi+><Phi+| with I/4. No security proof or key generation.
    """
    if type(trials)!=int or not 100<=trials<=1_000_000 or not 0<=visibility<=1:raise ValidationError("invalid E91 teaching workload")
    rng=np.random.default_rng(seed);stats={};s=0.
    for i,a in enumerate((0.,np.pi/2)):
        for j,b in enumerate((np.pi/4,-np.pi/4)):
            expected=float(visibility*np.cos(a-b));same=int(rng.binomial(trials,(1+expected)/2));corr=2*same/trials-1
            s+=corr*(-1 if i==j==1 else 1);stats[f"{i}{j}"]={"correlation":corr,"expected":expected,"same":same}
    errors=int(rng.binomial(trials,(1-visibility)/2))
    from .qec_a9 import wilson
    return {"chsh":s,"expected_chsh":float(2*np.sqrt(2)*visibility),"correlations":stats,"qber":errors/trials,"expected_qber":(1-visibility)/2,"qber_95_interval":wilson(errors,trials),"shots":5*trials,"seed":seed,"scope":"educational ideal Werner-type Bell-pair Monte Carlo, not secure key distribution"}
