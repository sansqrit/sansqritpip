"""Strict portable export profiles and optional external conformance; no remote login."""
import importlib.util,importlib.metadata
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.simulator import StatevectorSimulator

def sdk_inventory():
    names={'qiskit':'qiskit','cirq':'cirq-core','braket':'amazon-braket-sdk','pytket':'pytket','cupy':'cupy','torch':'torch','jax':'jax','pennylane':'pennylane','cudaq':'cuda-quantum'}
    out={}
    for module,dist in names.items():
        try:version=importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:version=None
        out[module]={'importable':importlib.util.find_spec(module) is not None,'version':version}
    return out

def quil_source(c):
    if not c.is_bound() or c.global_phase!=0:raise ValidationError("Quil subset requires bound zero-global-phase IR")
    if any(i.condition or i.name in {'reset','barrier','unitary'} for i in c):raise ValidationError("unsupported Quil directive")
    names={'I':'I','H':'H','X':'X','Y':'Y','Z':'Z','S':'S','T':'T','Rx':'RX','Ry':'RY','Rz':'RZ','Phase':'PHASE','CNOT':'CNOT','CZ':'CZ','SWAP':'SWAP','Toffoli':'CCNOT','Fredkin':'CSWAP'}
    lines=[f'DECLARE ro BIT[{c.n_clbits}]'] if c.n_clbits else []
    for i in c:
        if i.name=='measure':
            for q,b in zip(i.qubits,i.clbits):lines.append(f'MEASURE {q} ro[{b}]')
            continue
        if i.name not in names:raise ValidationError("gate not in Quil subset")
        name=names[i.name];p='('+','.join(format(float(x),'.17g') for x in i.params)+')' if i.params else ''
        lines.append(name+p+' '+' '.join(str(q) for q in i.qubits))
    return '\n'.join(lines)+'\n'

def qsharp_source(c):
    if not c.is_bound() or c.global_phase!=0:raise ValidationError("Q# subset requires bound zero-global-phase IR")
    names={'H':'H','X':'X','Y':'Y','Z':'Z','S':'S','T':'T','Rx':'Rx','Ry':'Ry','Rz':'Rz','CNOT':'CNOT','CZ':'CZ','SWAP':'SWAP'}
    lines=['namespace SansqritGenerated {','    open Microsoft.Quantum.Intrinsic;','    operation Run() : Result[] {',f'        use qs = Qubit[{c.n_qubits}];']
    for i in c:
        if i.condition or i.name not in names:raise ValidationError("unsupported Q# gate-only profile")
        args=[repr(float(x)) for x in i.params]+[f'qs[{q}]' for q in i.qubits]
        lines.append('        '+names[i.name]+'('+', '.join(args)+');')
    lines.extend(['        mutable results = [];','        for q in qs {','            set results += [M(q)];','            Reset(q);','        }','        return results;','    }','}'])
    return '\n'.join(lines)+'\n'

def external_conformance(c,provider):
    """Evaluate full statevector in the external SDK when installed; absent SDK is skipped."""
    if c.n_qubits>12:raise ResourceLimitExceeded("external conformance width limit")
    if any(i.name in {'measure','reset'} or i.condition for i in c):raise ValidationError("statevector conformance requires static circuit")
    if provider not in {'qiskit','cirq'}:raise ValidationError("unsupported conformance provider")
    if not sdk_inventory()[provider]['importable']:return {'provider':provider,'status':'skipped','reason':'optional SDK not installed'}
    ref=StatevectorSimulator(max_qubits=12).statevector(c)
    from .interop import to_cirq,to_qiskit
    if provider=='qiskit':
        from qiskit.quantum_info import Statevector
        actual=np.asarray(Statevector.from_instruction(to_qiskit(c)).data)
    else:
        import cirq
        # Cirq puts the first qubit in the most significant position.
        actual=np.asarray(cirq.Simulator(dtype=np.complex128).simulate(to_cirq(c),qubit_order=cirq.LineQubit.range(c.n_qubits)[::-1]).final_state_vector)
    error=float(np.linalg.norm(actual-ref))
    return {'provider':provider,'status':'passed' if error<1e-8 else 'failed','state_error':error}

def qiskit_sampler_executor(sampler,capability):
    """Adapter for caller-provided SamplerV2-style object, explicitly submits when called."""
    from .qml_a9 import ShotExecutor
    def submit(c,shots,seed):
        from .interop import to_qiskit
        qc=to_qiskit(c);qc.measure_all()
        job=sampler.run([qc],shots=shots);return dict(job.result()[0].data.meas.get_counts())
    return ShotExecutor(capability,submit)
