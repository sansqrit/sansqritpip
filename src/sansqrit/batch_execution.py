"""Bounded local process execution for independent circuit experiments."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from .errors import ValidationError,ResourceLimitExceeded

def _task(item):
    text,shots,seed,backend,opts=item
    from .quantum import CircuitIR
    from .emulator import Emulator
    r=Emulator(**opts).run(CircuitIR.from_json(text),shots=shots,seed=seed,backend=backend)
    return {"counts":r.counts,"backend":r.backend,"metadata":r.metadata}

def run_batch(circuits,*,shots=128,seed=0,backend="auto",workers=2,max_jobs=100,emulator_options=None):
    """Ordered independent jobs, deterministic per-job SeedSequence. No cloud calls."""
    import numpy as np
    from .quantum import CircuitIR
    if type(workers)!=int or not 1<=workers<=8 or type(max_jobs)!=int or not 1<=max_jobs<=1000:raise ValidationError("invalid local batch limits")
    jobs=[]
    for c in circuits:
        if len(jobs)>=max_jobs:raise ResourceLimitExceeded("batch job limit")
        if not isinstance(c,CircuitIR):raise ValidationError("expected CircuitIR")
        text=c.to_json()
        if len(text.encode())>4<<20:raise ResourceLimitExceeded("circuit serialization limit")
        jobs.append(text)
    seq=np.random.SeedSequence(seed).spawn(len(jobs));opts=dict(emulator_options or {})
    if "engine" in opts:raise ValidationError("custom MatrixEngine is not portable to worker")
    items=[(s,shots,int(r.generate_state(1)[0]),backend,opts) for s,r in zip(jobs,seq)]
    if workers==1:return [_task(x) for x in items]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:return list(pool.map(_task,items,chunksize=1))
