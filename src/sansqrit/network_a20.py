"""Explicit idealized quantum-link scheduling and protocol Monte Carlo.

Werner visibility describes depolarizing Bell pairs. Link attempts are independent
geometric waiting times; all successful links held until path is ready. Failed
swaps discard the entire path. Memory depolarizes exponentially. No device,
security, repeater-control or quantum advantage claim.
"""
from dataclasses import dataclass
from collections import defaultdict
from heapq import heappop,heappush
import math
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .qec_a9 import wilson
from .quantum.circuit_ir import CircuitIR
from .quantum.info_a7 import graph_state
from .quantum.simulator import StatevectorSimulator
from .compiler_a7 import instrument

@dataclass(frozen=True)
class Link:
    a:str
    b:str
    chance:float
    attempt_seconds:float
    visibility:float=1.
    memory_seconds:float=math.inf
    def __post_init__(self):
        if not isinstance(self.a,str) or not isinstance(self.b,str) or not self.a or not self.b or self.a==self.b or not 1e-8<=self.chance<=1 or not math.isfinite(self.attempt_seconds) or not 0<self.attempt_seconds<=1e9 or not 0<=self.visibility<=1 or not self.memory_seconds>0:raise ValidationError("invalid link parameters")

class QuantumNetwork:
    def __init__(self,links,*,swap_chance=1.,swap_seconds=0.,classical_seconds=0.):
        self.links=tuple(links)
        if not 1<=len(self.links)<=64 or any(not isinstance(l,Link) for l in self.links) or not 0<swap_chance<=1 or not math.isfinite(swap_seconds) or swap_seconds<0 or not math.isfinite(classical_seconds) or classical_seconds<0:raise ValidationError("network bounds")
        self.swap_chance=swap_chance;self.swap_seconds=swap_seconds;self.classical_seconds=classical_seconds
        self.adj=defaultdict(list);pairs=set()
        for l in self.links:
            key=frozenset((l.a,l.b))
            if key in pairs:raise ValidationError("duplicate link")
            pairs.add(key);self.adj[l.a].append((l.b,l));self.adj[l.b].append((l.a,l))
    def path(self,source,target):
        """Dijkstra using sum of expected link-generation latency; not optimal
        for parallel latency or fidelity, used as explicit routing heuristic."""
        if source==target or source not in self.adj or target not in self.adj:raise ValidationError("network endpoints")
        d={source:0.};previous={};heap=[(0.,source)]
        while heap:
            x,u=heappop(heap)
            if x!=d[u]:continue
            if u==target:break
            for v,l in self.adj[u]:
                z=x+l.attempt_seconds/l.chance
                if z<d.get(v,math.inf):d[v]=z;previous[v]=(u,l);heappush(heap,(z,v))
        if target not in previous:raise ValidationError("no route")
        nodes=[target];edges=[];u=target
        while u!=source:
            u,l=previous[u];nodes.append(u);edges.append(l)
        if len(edges)>16:raise ResourceLimitExceeded("path hop cap")
        return nodes[::-1],edges[::-1]
    def distribute(self,source,target,*,trials=4000,seed=0,max_attempts=10000,max_cycles=100):
        if type(trials)!=int or not 1<=trials<=100000 or type(seed)!=int or seed<0 or type(max_attempts)!=int or not 1<=max_attempts<=1000000 or type(max_cycles)!=int or not 1<=max_cycles<=1000 or trials*max_cycles>5_000_000:raise ValidationError("network simulation limits")
        nodes,edges=self.path(source,target);n=len(edges);rng=np.random.default_rng(seed)
        completed=0;attempts=0;swaps=0;success_vis=[];paulis=[];elapsed=[];censored=0
        for _ in range(trials):
            t=0.;ok=False
            for _ in range(max_cycles):
                a=rng.geometric([l.chance for l in edges]);limited=np.minimum(a,max_attempts)
                times=limited*np.array([l.attempt_seconds for l in edges]);attempts+=int(limited.sum());t+=float(times.max())
                if np.any(a>max_attempts):continue
                visibility=1.;error=0
                for j,l in enumerate(edges):
                    wait=float(times.max()-times[j])+(n-1)*self.swap_seconds+self.classical_seconds
                    v=l.visibility*math.exp(-wait/l.memory_seconds)
                    visibility*=v
                    error^=int(rng.choice(4,p=[(1+3*v)/4]+[(1-v)/4]*3))
                # All swaps attempted as a single cycle; resource count includes failures.
                t+=(n-1)*self.swap_seconds+self.classical_seconds;swaps+=n-1
                if rng.random()>self.swap_chance**(n-1):continue
                success_vis.append(visibility);paulis.append(error);completed+=1;ok=True;break
            elapsed.append(t);censored+=not ok
        fidelity=(1+3*np.mean(success_vis))/4 if completed else None
        good=sum(x==0 for x in paulis)
        return {"path":nodes,"hops":n,"trials":trials,"completed":completed,"censored":censored,"completion_rate":completed/trials,
                "completion_wilson95":wilson(completed,trials),"bell_fidelity_expected":None if fidelity is None else float(fidelity),
                "bell_fidelity_sampled":None if not completed else good/completed,"bell_fidelity_wilson95":None if not completed else wilson(good,completed),
                "successful_visibility":success_vis,"sampled_pauli_errors":paulis,"attempts":attempts,"swap_attempts":swaps,
                "mean_elapsed_seconds_including_censored":float(np.mean(elapsed)),"p95_elapsed_seconds_including_censored":float(np.quantile(elapsed,.95)),
                "seed":seed,"assumptions":"independent link generation, Werner link errors, synchronous path generation, exponential memory visibility, entire path discarded on swap failure; bounded censoring"}

def teleport_link(state,network,source,target,*,trials=4096,seed=0):
    """Simulate conditional output from ideal Bell measurement/correction with
    a noisy distributed Bell pair; expected Werner output vs sampled Pauli."""
    v=np.asarray(state,complex)
    if v.shape!=(2,) or not np.isfinite(v).all() or not np.isclose(np.vdot(v,v),1,atol=1e-10,rtol=0):raise ValidationError("normalized qubit")
    r=network.distribute(source,target,trials=trials,seed=seed)
    if not r["completed"]:return {**r,"teleport_expected_fidelity":None,"teleport_observed_fidelity":None}
    ps=[np.eye(2),np.array([[0,1],[1,0]]),np.diag([1,-1]),np.array([[0,-1j],[1j,0]])]
    f=np.array([abs(np.vdot(v,ps[e]@v))**2 for e in r["sampled_pauli_errors"]])
    vis=float(np.mean(r["successful_visibility"]))
    return {**r,"teleport_expected_fidelity":(1+vis)/2,"teleport_observed_fidelity":float(f.mean()),
            "observed_standard_error":float(f.std(ddof=1)/math.sqrt(len(f))) if len(f)>1 else None,
            "classical_bits_per_success":2,"input_qubits_per_success":1}

def bb84_link(*,sent=10000,transmission=.7,intercept_probability=.1,bit_error=.02,pulse_seconds=1e-6,classical_delay_seconds=.001,seed=0):
    """Educational independent loss, intercept/resend and classical bit errors.
    Compare detected/sifted/error counts with analytic probabilities. No keys."""
    if type(sent)!=int or not 100<=sent<=1000000 or any(not 0<=p<=1 for p in (transmission,intercept_probability,bit_error)) or not math.isfinite(pulse_seconds) or pulse_seconds<=0 or not math.isfinite(classical_delay_seconds) or classical_delay_seconds<0:raise ValidationError("BB84 settings")
    rng=np.random.default_rng(seed)
    detected=rng.random(sent)<transmission
    a=rng.integers(2,size=sent);ab=rng.integers(2,size=sent);bb=rng.integers(2,size=sent);eb=rng.integers(2,size=sent)
    intercept=rng.random(sent)<intercept_probability;eve=np.where(eb==ab,a,rng.integers(2,size=sent));s=np.where(intercept,eve,a);basis=np.where(intercept,eb,ab)
    bob=np.where(basis==bb,s,rng.integers(2,size=sent))^(rng.random(sent)<bit_error)
    sift=(ab==bb)&detected;n=int(sift.sum());e=int(np.count_nonzero(a[sift]!=bob[sift]));p=.25*intercept_probability
    return {"sent":sent,"detected":int(detected.sum()),"sifted":n,"errors":e,"expected_sifted":sent*transmission/2,"qber":e/n if n else None,
            "expected_qber":p+bit_error-2*p*bit_error,"qber_wilson95":wilson(e,n) if n else None,
            "elapsed_seconds":sent*pulse_seconds+classical_delay_seconds,"basis_announcement_bits":2*int(detected.sum()),"seed":seed,
            "scope":"educational link loss and QBER only; no secret-key rate, encryption or security proof"}

def graph_stabilizers(width,edges):
    """Verify independently computed signed graph-state stabilizers and
    computational amplitudes on <=8 wires."""
    from .quantum.matrices import pauli_string_matrix
    if type(width)!=int or not 1<=width<=8:raise ResourceLimitExceeded("dense graph validation <=8")
    edges=list(edges);c=graph_state(width,edges);v=StatevectorSimulator(max_qubits=8).statevector(c)
    ref=np.array([(-1)**sum(((i>>a)&1)*((i>>b)&1) for a,b in edges) for i in range(1<<width)])/np.sqrt(1<<width)
    values=[]
    for q in range(width):
        w=["I"]*width;w[width-1-q]="X"
        for a,b in edges:
            if a==q:w[width-1-b]="Z"
            elif b==q:w[width-1-a]="Z"
        values.append(float(np.vdot(v,pauli_string_matrix("".join(w))@v).real))
    return {"stabilizers":values,"amplitude_error":float(np.max(abs(v-ref))),"gates":len(c),"depth":c.depth(),"state_bytes":v.nbytes}

def cluster_teleport(state):
    """Two sequential one-bit cluster teleportations with X-basis measurements
    and feed-forward, net H²=I, exact instrument branch verification."""
    v=np.asarray(state,complex)
    if v.shape!=(2,) or not np.isfinite(v).all() or not np.isclose(np.vdot(v,v),1,atol=1e-12,rtol=0):raise ValidationError("normalized qubit")
    prep=np.column_stack([v,[-v[1].conjugate(),v[0].conjugate()]])
    c=CircuitIR(3,2);c.unitary(prep,[0]);c.h(1).h(2);c.cz(0,1)
    c.h(0).measure(0,0).x(1,condition=(0,1))
    c.cz(1,2);c.h(1).measure(1,1).x(2,condition=(1,1))
    channels=instrument(c);target=np.outer(v,v.conj());rows=[]
    for bits,J in sorted(channels.items()):
        rho=J[:8,:8];p=float(np.trace(rho).real);out=np.trace(rho.reshape(2,4,2,4),axis1=1,axis2=3)/p
        rows.append({"bits":format(bits,"02b"),"probability":p,"density_error":float(np.linalg.norm(out-target)),"fidelity":float(np.vdot(v,out@v).real)})
    return {"circuit":c,"branches":rows,"gates":len(c),"depth":c.depth(),"measurements":2,"data_qubits":3}
