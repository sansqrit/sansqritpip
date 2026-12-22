"""Check semantic and workload-specific structural regression thresholds."""
import json,sys
r=json.load(open(sys.argv[1]))
assert r["identity_500"]["nodes"]<=500
assert r["cluster_500"]["reachable_nodes"]<=1000
assert r["cluster_500"]["relative_amplitude_error_selected"]<1e-10
assert r["random_matrix"]["max_error"]<1e-10
assert r["formula_binding"]["numpy_max_error"]<1e-10
if r["formula_binding"]["cpp_bind"] is not None:assert r["formula_binding"]["cpp_numpy_max_error"]<1e-10
if len(sys.argv)>2:
    # Explicit user-selected baseline and ratio; never compare across environments/workload counts.
    b=json.load(open(sys.argv[2]))
    if any(r[k]!=b[k] for k in ("platform","python","numpy")) or r["formula_binding"]["terms"]!=b["formula_binding"]["terms"]:raise SystemExit("incompatible benchmark baseline")
    if r["formula_binding"]["numpy_bind"]["median_ms"]>2*b["formula_binding"]["numpy_bind"]["median_ms"]:raise SystemExit("numpy binding regression >2x")
print("A6 benchmark gates passed")
