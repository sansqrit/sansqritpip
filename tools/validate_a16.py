"""A16 reproducible scoped reference comparisons and observed timings."""
import csv,json,pathlib,sys,tempfile,time,tracemalloc,platform
import numpy as np
from sansqrit.matrix_engine import MatrixEngine,SparseMatrix
from sansqrit.matrix_a16 import BlockStore,LocalFormula
from sansqrit.matrix_codec import encode_matrix,decode_matrix
from sansqrit.industry_a16 import benchmark_variants
from sansqrit.industry_a10 import fixture_catalog
from sansqrit.science_a16 import plateau_experiment
from sansqrit.release_a15 import dependency_inventory

def timed(f,repeats=5):
    durations=[];peaks=[];v=None
    for _ in range(repeats):
        tracemalloc.start();t=time.perf_counter()
        try:v=f()
        finally:durations.append(time.perf_counter()-t);peaks.append(tracemalloc.get_traced_memory()[1]);tracemalloc.stop()
    return v,{"seconds":durations,"median_seconds":float(np.median(durations)),"min_seconds":min(durations),"max_seconds":max(durations),"python_peak_traced_bytes":max(peaks)}

def matrix_report():
    rng=np.random.default_rng(42);a=rng.normal(size=(32,32))+1j*rng.normal(size=(32,32));a[rng.random(a.shape)<.85]=0
    b=rng.normal(size=(32,32))+1j*rng.normal(size=(32,32));b[rng.random(b.shape)<.85]=0
    aa,bb=SparseMatrix.from_dense(a),SparseMatrix.from_dense(b);eng=MatrixEngine()
    expected=a@b
    c,cold=timed(lambda:MatrixEngine().multiply(aa,bb))
    w,warm=timed(lambda:eng.multiply(aa,bb));s,scipy=timed(lambda:aa.to_scipy("csr")@bb.to_scipy("csr"))
    ma,mb=aa.to_scipy("csr"),bb.to_scipy("csr");reuse,csr=timed(lambda:ma@mb)
    dense,dense_time=timed(lambda:a@b)
    for x in (c.to_dense(),w.to_dense(),s.toarray(),reuse.toarray(),dense):np.testing.assert_allclose(x,expected,atol=1e-10)
    rows={}
    for mode in ("auto","dense","csr","formula"):
        try:
            r,t=timed(lambda:eng.multiply_adaptive(aa,bb,method=mode))
            np.testing.assert_allclose(r[0].to_dense(),expected,atol=1e-10);rows[mode]={"chosen":r[1],**t}
        except Exception as ex:rows[mode]={"unsupported":str(ex)}
    with tempfile.TemporaryDirectory() as path:
        p=pathlib.Path(path)/"blocks.db";store=BlockStore(p);block=np.ascontiguousarray(a)
        key,coldstore=timed(lambda:store.intern(block),repeats=1)
        new=BlockStore(p);v,warmstore=timed(lambda:new.get(key[0]))
        assert v.tobytes()==block.astype("<c16").tobytes()
        blocks={"first_insert":coldstore,"reopen_get":warmstore,"store":new.stats(),"reference_bitwise":True}
    codec=[]
    for name,m in [("random_sparse",aa),("repeated",SparseMatrix.from_entries((1<<500,1<<500),{(i<<400,i):complex(2,-0.) for i in range(32)}))]:
        enc,enc_time=timed(lambda:encode_matrix(m));dec,dec_time=timed(lambda:decode_matrix(enc))
        assert dec.shape==m.shape and [(i,j,np.asarray(v,dtype="<c16").tobytes()) for i,j,v in dec.entries]==[(i,j,np.asarray(v,dtype="<c16").tobytes()) for i,j,v in m.entries]
        codec.append({"name":name,"complete_encoded_bytes":len(enc),"coordinates_and_coefficients_bytes":m.nnz*(sum(max(1,((v-1).bit_length()+7)//8) for v in m.shape)+16),"encoding":enc_time,"decoding":dec_time,"bitwise":True})
    l=np.array([[1,1],[1,-1]])/np.sqrt(2);f=LocalFormula.prepare(500,[499],l)
    o,t=timed(lambda:f.evaluate({0:1},l));assert len(o)==2
    return {"shape":[32,32],"nnz":[aa.nnz,bb.nnz],"cold_formula":cold,"warm_formula":warm,"scipy_csr_including_conversion":scipy,"scipy_csr_prepared_inputs":csr,"dense_prepared":dense_time,"adaptive":rows,"engine":eng.stats,"durable_blocks":blocks,"codec":codec,"500_wire_local_formula":t,"scope":"synthetic CPU measurements, Python tracemalloc excludes untracked allocations; prepared CSR input is not persistent symbolic SpGEMM plan; no general speedup claim"}

def main(prev,out):
    prev=pathlib.Path(prev);out=pathlib.Path(out)
    target={r["id"] for r in csv.DictReader(open(prev/"a15_300_feature_register.csv")) if r["id"].startswith("IND-") and r["disposition"]=="retained_unimplemented_acceptance"}
    fixtures={v["id"]:k for k,v in fixture_catalog().items()};rows=[]
    for id in sorted(target):
        if id not in fixtures:r={"id":id,"status":"no_scoped_fixture"}
        else:
            try:r=benchmark_variants(fixtures[id])
            except Exception as ex:r={"id":id,"status":"failed_or_unsupported","reason":str(ex)}
        rows.append(r);print(id,r.get("verified_cases",r.get("status")),r.get("exact_qubo_cases"),flush=True)
    (out/"a16_industry_evidence.json").write_text(json.dumps(rows,indent=2,default=str))
    report={"matrix":matrix_report(),"plateau":plateau_experiment((2,4,6),samples=24,depth=2,seed=55),"scope":"local CPU validation; no external hardware, commercial pricing or quantum advantage claim"}
    (out/"a16_benchmarks.json").write_text(json.dumps(report,indent=2,default=str))
if __name__=="__main__":main(*sys.argv[1:])
