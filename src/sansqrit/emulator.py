"""Resource-aware typed circuit execution using the Matrix Intelligence Core."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .errors import ResourceLimitExceeded, ValidationError, UnboundParameterError
from .matrix_engine import MatrixEngine, DEFAULT_MATRIX_ENGINE
from .quantum.simulator import StatevectorSimulator, instruction_matrix
from .quantum.circuit_ir import CircuitIR

@dataclass
class EmulationResult:
    counts: dict[str,int]
    backend: str
    exact: bool
    metadata: dict
    amplitudes: dict[int,complex] | None = None

class Emulator:
    """Sparse & dense local matrix execution; bounded explicit fallback for dynamics."""
    def __init__(self, *, engine=None, max_qubits=500, max_support=100000, max_dense_bytes=128*1024**2, max_shots=100000, max_operations=100000, max_bond_dim=32, mps_cutoff=1e-12):
        if min(max_qubits,max_support,max_dense_bytes,max_shots,max_operations)<1:
            raise ValidationError("resource bounds must be positive")
        self.engine=engine or DEFAULT_MATRIX_ENGINE;self.max_qubits=max_qubits
        self.max_support=max_support;self.max_dense_bytes=max_dense_bytes
        self.max_shots=max_shots;self.max_operations=max_operations
        if not isinstance(max_bond_dim,int) or not 1<=max_bond_dim<=256 or not 0<=mps_cutoff<1:raise ValidationError("invalid MPS options")
        self.max_bond_dim=max_bond_dim;self.mps_cutoff=mps_cutoff

    def _validate(self,c):
        if not isinstance(c,CircuitIR):raise ValidationError("expected CircuitIR")
        if not c.is_bound():raise UnboundParameterError("bind all circuit parameters")
        if c.n_qubits>self.max_qubits or len(c)>self.max_operations:raise ResourceLimitExceeded("circuit exceeds emulator limits")

    def _dense_limit(self):
        # budget includes a conservative four statevectors of scratch
        return max(0,(self.max_dense_bytes//64).bit_length()-1)

    def amplitude(self,c,basis=0,*,max_elements=None):
        """Exact selected output via edge-connected tensor contraction."""
        self._validate(c)
        from .tensor_a8 import selected_amplitude
        limit=min(self.max_dense_bytes//16,1<<20) if max_elements is None else min(max_elements,self.max_dense_bytes//16)
        return selected_amplitude(c,basis,max_elements=limit,engine=self.engine)

    def planned_amplitude(self,c,basis=0,**kwargs):
        """Run a reusable topology plan, optionally with SQLite persistence or GPU."""
        self._validate(c)
        from .tensor_a9 import execute
        cap=self.max_dense_bytes//16
        kwargs["max_live_elements"]=min(kwargs.get("max_live_elements",1<<24),cap)
        kwargs["max_elements"]=min(kwargs.get("max_elements",1<<20),cap)
        return execute(c,basis,**kwargs)

    def expectation(self,c,paulis):
        """Exact local Pauli expectation after backward causal-cone reduction."""
        self._validate(c)
        from .tensor_a8 import local_expectation
        return local_expectation(c,paulis,max_qubits=self._dense_limit())

    def _dynamic(self,c):
        return c.has_mid_circuit_measurement() or any(i.name=="reset" or i.condition is not None for i in c)

    def run_noisy(self,c,model,*,shots=1024,seed=0,**bounds):
        """Explicit calibrated small density-instrument path; never approximated as pure state."""
        self._validate(c)
        if shots>self.max_shots:raise ResourceLimitExceeded("shot budget")
        from .noise_a11 import sample_noisy
        bounds["max_qubits"]=min(bounds.get("max_qubits",6),self.max_qubits,self._dense_limit()//2)
        return sample_noisy(c,model,shots=shots,seed=seed,**bounds)

    def timed_density(self,c,durations,relaxation,**options):
        """Explicit scheduled static idle/gate-noise reference."""
        self._validate(c)
        if c.n_qubits>self._dense_limit()//2:raise ResourceLimitExceeded("density memory budget")
        from .noise_a15 import timed_density
        return timed_density(c,durations,relaxation,**options)

    def selected_state(self,c,bases=(),observables=(),**options):
        """Selected amplitudes and Pauli expectations with plan reuse."""
        self._validate(c)
        from .query_a15 import selected_state
        cap=self.max_dense_bytes//16
        options["max_elements"]=min(options.get("max_elements",1<<20),cap)
        options["max_live_elements"]=min(options.get("max_live_elements",1<<24),cap)
        return selected_state(c,bases,observables,**options)

    def tensor_session(self, circuit, **limits):
        """Exact compressed tensor marginals, expectations and conditional sampling."""
        from .tensor_a18 import TensorSession
        self._validate(circuit)
        cap=self.max_dense_bytes//16
        limits["max_elements"]=min(limits.get("max_elements",1<<18),cap)
        limits["max_live_elements"]=min(limits.get("max_live_elements",1<<21),cap)
        return TensorSession(circuit, **limits)

    def optimized_amplitude(self,c,basis=0,**options):
        """Multi-heuristic bounded contraction planning and selected execution."""
        self._validate(c)
        from .tensor_a15 import optimized_amplitude
        cap=self.max_dense_bytes//16
        options["max_elements"]=min(options.get("max_elements",1<<20),cap)
        options["max_live_elements"]=min(options.get("max_live_elements",1<<24),cap)
        return optimized_amplitude(c,basis,**options)

    def preflight(self,c,**kwargs):
        """Static capability check; execution still enforces dynamic resource limits."""
        from .backend_a12 import preflight
        return preflight(self,c,**kwargs)

    def state(self,c,*,backend="auto"):
        self._validate(c)
        if backend not in {"auto","sparse","dense"}:raise ValidationError("backend must be auto, sparse or dense")
        if self._dynamic(c):raise ValidationError("dynamic circuits require run()")
        chosen="sparse" if backend=="auto" else backend
        def execute(kind):
            n=c.n_qubits
            if kind=="dense":
                if n>self._dense_limit():raise ResourceLimitExceeded("dense memory preflight refused")
            from .planner_a31 import enter
            enter("dense" if kind=="dense" else "basis",n)
            if kind=="dense":state=np.zeros(1<<n,dtype=complex);state[0]=1
            else:state={0:1+0j}
            for ins in c:
                if not ins.is_gate:continue
                qs=ins.qubits
                if not qs:raise ValidationError("gate needs target wires")
                if ins.name in {"MCX","C3X","C4X","MCZ"} and kind=="sparse":
                    if ins.name=="MCZ":state=self.engine.apply_structured(n,state,kind="phase",wires=qs,phase=-1,max_support=self.max_support)
                    else:state=self.engine.apply_structured(n,state,kind="flip",wires=qs[-1:],controls=qs[:-1],max_support=self.max_support)
                    continue
                if (1 << (2*len(qs)))>self.engine.max_block_entries:
                    raise ResourceLimitExceeded("gate block exceeds local matrix budget; decompose gate")
                m=instruction_matrix(ins)
                if kind=="dense":state=self.engine.apply_dense(state,n,m,qs)
                else:state=self.engine.apply_sparse(state,m,qs,max_support=self.max_support)
            phase=np.exp(1j*c.global_phase)
            if kind=="dense":state*=phase
            else:state={i:v*phase for i,v in state.items()}
            return state,kind
        try:return execute(chosen)
        except ResourceLimitExceeded:
            if backend=="auto" and chosen=="sparse" and c.n_qubits<=self._dense_limit():return execute("dense")
            raise

    def parameter_sweep(self, circuit, rows, **options):
        """Ordered checked local sampler/estimator parameter sweep."""
        from .compiler_a18 import parameter_sweep
        return parameter_sweep(circuit, rows, emulator=self, **options)

    def run(self,c,*,shots=1024,seed=None,backend="auto",return_amplitudes=False):
        self._validate(c)
        if backend not in {"auto","sparse","dense","stabilizer","mps","product","factor","dd","gpu"}:raise ValidationError("unsupported backend")
        if not isinstance(shots,int) or not 0<shots<=self.max_shots:raise ValidationError("shots outside budget")
        product_compatible=not self._dynamic(c) and all(not i.is_gate or len(i.qubits)==1 or i.name=="SWAP" for i in c)
        if backend=="product" or (backend=="auto" and c.n_qubits>self._dense_limit() and product_compatible and not return_amplitudes):
            if return_amplitudes:raise ValidationError("product backend returns factors, not expanded amplitudes")
            if not product_compatible:raise ValidationError("product backend requires separable one-wire gates or SWAP")
            return self._product(c,shots,seed)
        if backend=="factor" or (backend=="auto" and c.n_qubits>self._dense_limit() and not return_amplitudes and not self._dynamic(c)):
            if return_amplitudes or self._dynamic(c):raise ValidationError("factor backend supports terminal sampling only")
            from .factor_backend import FactorState
            try:
                f=FactorState.from_circuit(c,engine=self.engine,max_bytes=self.max_dense_bytes)
                counts=f.sample(shots,seed,[i for i in c if i.name=="measure"],c.n_clbits)
                return EmulationResult(counts,"matrix-factor",True,{"shots":shots,"seed":seed,"blocks":len(f.blocks),"peak_block_qubits":f.peak,"stored_amplitudes":f.stored_amplitudes,"approximation":False})
            except ResourceLimitExceeded:
                if backend=="factor":raise
        if backend=="gpu":
            if return_amplitudes or self._dynamic(c):raise ValidationError("GPU adapter supports terminal sampling only")
            from .gpu_typed import sample
            r=sample(c,shots,seed=seed,max_bytes=self.max_dense_bytes,engine=self.engine)
            return EmulationResult(r["counts"],"matrix-gpu",True,{"shots":shots,"seed":seed,"norm":r["norm"],"approximation":False})
        if backend=="dd":
            if return_amplitudes or self._dynamic(c):raise ValidationError("DD backend supports static terminal sampling; use circuit_state for amplitude queries")
            from .weighted_dd import circuit_state
            state=circuit_state(c,engine=self.engine,max_nodes=min(250000,max(1,self.max_dense_bytes//512)))
            counts=state.manager.sample_column(state,shots,seed=seed)
            measures=[i for i in c if i.name=="measure"]
            if measures:
                projected={}
                for key,count in counts.items():
                    bits=[0]*c.n_clbits
                    for m in measures:
                        for q,b in zip(m.qubits,m.clbits):bits[b]=int(key[-1-q])
                    s="".join(map(str,reversed(bits)));projected[s]=projected.get(s,0)+count
                counts=projected
            return EmulationResult(counts,"matrix-dd",True,{"shots":shots,"seed":seed,"reachable_nodes":state.node_count,"resident_nodes":len(state.manager.nodes)-1,"approximation":False})
        if backend in {"mps","stabilizer"}:
            if return_amplitudes or self._dynamic(c):raise ValidationError("structured backends support terminal sampling only")
            return self._structured(c,backend,shots,seed)
        if self._dynamic(c):
            if backend=="sparse" or return_amplitudes:raise ValidationError("dynamic circuits use trajectory sampling only")
            if c.n_qubits>self._dense_limit():raise ResourceLimitExceeded("dynamic circuit exceeds dense memory budget")
            return EmulationResult(StatevectorSimulator(max_qubits=self._dense_limit(),seed=seed).run(c,shots),"dense-reference-trajectory",True,{"shots":shots,"seed":seed,"approximation":False})
        before=dict(self.engine.stats); state,chosen=self.state(c,backend=backend)
        if isinstance(state,dict):indices=list(state); vals=np.asarray(list(state.values()))
        else:indices=range(len(state));vals=state
        p=np.abs(vals)**2;norm=float(p.sum())
        if not math.isfinite(norm) or abs(norm-1)>1e-7:raise ValidationError("state normalization failed")
        rng=np.random.default_rng(seed); sampled=rng.choice(len(p),shots,p=p/norm)
        measures=[i for i in c if i.name=="measure"];counts={}
        for x in sampled:
            i=indices[int(x)]
            if measures:
                bits=[0]*c.n_clbits
                for m in measures:
                    for q,b in zip(m.qubits,m.clbits):bits[b]=(i>>q)&1
                key="".join(map(str,reversed(bits)))
            else:key=format(i,f"0{c.n_qubits}b")
            counts[key]=counts.get(key,0)+1
        amps=None
        if return_amplitudes:
            if len(indices)>self.max_support:raise ResourceLimitExceeded("amplitude result exceeds budget")
            amps=dict(zip(indices,map(complex,vals)))
        return EmulationResult(counts,"matrix-"+chosen,True,{"shots":shots,"seed":seed,"norm":norm,
          "support":len(indices) if chosen=="sparse" else int(np.count_nonzero(vals)),
          "cache_delta":{k:v-before[k] for k,v in self.engine.stats.items()},"approximation":False},amps)

    def _product(self,c,shots,seed):
        n=c.n_qubits
        if shots*n>10_000_000:raise ResourceLimitExceeded("product sampling budget exceeded")
        factors=np.zeros((n,2),complex);factors[:,0]=1
        for i in c:
            if not i.is_gate:continue
            if i.name=="SWAP":a,b=i.qubits;factors[[a,b]]=factors[[b,a]]
            else:
                q=i.qubits[0];factors[q]=self.engine.block(instruction_matrix(i))@factors[q]
        probs=np.abs(factors)**2
        if not np.allclose(probs.sum(1),1,atol=1e-8):raise ValidationError("product norm failed")
        rng=np.random.default_rng(seed);counts={};measures=[i for i in c if i.name=="measure"]
        for _ in range(shots):
            bits=(rng.random(n)<probs[:,1]).astype(int)
            if measures:
                out=[0]*c.n_clbits
                for m in measures:
                    for q,b in zip(m.qubits,m.clbits):out[b]=bits[q]
            else:out=bits
            key="".join(map(str,reversed(out)));counts[key]=counts.get(key,0)+1
        return EmulationResult(counts,"matrix-product",True,{"shots":shots,"seed":seed,"factor_count":n,"representation":"separable state; no full vector","approximation":False})

    def _structured(self,c,backend,shots,seed):
        from .errors import FeatureNotAvailableError
        if backend=="stabilizer":
            from .stabilizer import StabilizerEngine
            allowed={"I","X","Y","Z","H","S","Sdg","CNOT","CZ","SWAP"}
            if any(i.is_gate and i.name not in allowed for i in c):raise FeatureNotAvailableError("stabilizer requires supported Clifford gates")
            if shots*c.n_qubits*c.n_qubits>50_000_000:raise ResourceLimitExceeded("stabilizer sampling work budget exceeded")
            eng=StabilizerEngine(c.n_qubits,seed=seed)
            for i in c:
                if i.is_gate:eng.apply(i.name,*i.qubits)
            exact=True; metadata={}
        else:
            from .mps import MPSEngine
            n=c.n_qubits; b=self.max_bond_dim
            if 32*n*b*b>self.max_dense_bytes or shots*n*n*b*b>100_000_000:raise ResourceLimitExceeded("MPS memory/work preflight refused")
            eng=MPSEngine(n,max_bond_dim=b,cutoff=self.mps_cutoff,seed=seed)
            for i in c:
                if not i.is_gate:continue
                if len(i.qubits) not in {1,2}:raise FeatureNotAvailableError("MPS adapter accepts one/two-wire blocks")
                m=self.engine.block(instruction_matrix(i))
                if len(i.qubits)==1:eng._apply_single_matrix(i.qubits[0],tuple(m.reshape(-1)))
                else:eng._apply_two_matrix(*i.qubits,m.tolist())
            norm=eng._norm_with_projection()
            if not math.isfinite(norm) or norm<=0:raise ValidationError("MPS state has invalid norm")
            exact=False;metadata={"norm_before_sampling":norm,"max_bond":eng.max_current_bond,"cutoff":self.mps_cutoff,"warning":"MPS truncation has no certified error bound"}
        counts=eng.measure_all(shots)
        measures=[i for i in c if i.name=="measure"]
        if measures:
            projected={}
            for key,cnt in counts.items():
                bits=[0]*c.n_clbits
                for m in measures:
                    for q,b in zip(m.qubits,m.clbits):bits[b]=int(key[-1-q])
                s="".join(map(str,reversed(bits)));projected[s]=projected.get(s,0)+cnt
            counts=projected
        return EmulationResult(counts,"matrix-"+backend,exact,{"shots":shots,"seed":seed,"approximation":not exact,**metadata})
