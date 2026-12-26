"""Comparable performance regression samples. Explicit comparability, reference
verification and repeated observations are required, never a universal speed claim."""
from __future__ import annotations
import math,statistics
from .errors import ValidationError

def performance_gate(baseline,current,*,relative_limit=.20,min_repeats=5):
    """Compare only identical workload, input, backend, timing boundary, reference
    and environment. Flag regression only when medians exceed the threshold and
    all cross-sample pair ratios show the threshold exceeded. This intentionally
    conservative rule is not a statistical hypothesis test."""
    if not 0<relative_limit<=2 or type(min_repeats)!=int or not 3<=min_repeats<=100:raise ValidationError("gate policy")
    fields=("workload_digest","backend","timing_boundary","environment","reference_digest")
    for r in (baseline,current):
        if not isinstance(r,dict) or any(k not in r for k in fields) or r.get("reference_verified") is not True:raise ValidationError("unverified/incomplete benchmark")
        v=r.get("seconds")
        if not isinstance(v,list) or not min_repeats<=len(v)<=100 or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in v):raise ValidationError("invalid timing samples")
    unequal=[k for k in fields if baseline[k]!=current[k]]
    if unequal:return {"status":"incomparable","mismatches":unequal}
    b=baseline["seconds"];c=current["seconds"];ratio=statistics.median(c)/statistics.median(b)
    lower=min(c)/max(b);upper=max(c)/min(b);threshold=1+relative_limit
    return {"status":"regression" if lower>threshold else "uncertain" if ratio>threshold else "pass","median_ratio":ratio,"sample_ratio_range":[lower,upper],"threshold":threshold,"scope":"matched environment/workload; no inference beyond observed timing samples"}
