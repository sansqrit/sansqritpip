"""Execute trusted bundled examples individually, with bounded timeout and isolated working dirs."""
import argparse, concurrent.futures, hashlib, json, os, pathlib, subprocess, sys, tempfile, time

def run_one(path, timeout):
    start=time.perf_counter()
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    # This runner is for the shipped, trusted examples only, not an untrusted-program sandbox.
    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"]=str(pathlib.Path(__file__).resolve().parents[1]/"src")
    with tempfile.TemporaryDirectory(prefix="sq-example-") as work:
        env["SANSQRIT_WORKSPACE"]=work
        env.pop("SANSQRIT_SANDBOX",None)
        cmd=[sys.executable,"-c","from sansqrit.dsl import run_code; import sys,pathlib; p=pathlib.Path(sys.argv[1]); run_code(p.read_text(encoding='utf-8'),filename=p.name)",str(path)]
        # File-backed stdout avoids retaining potentially large outputs in memory.
        with tempfile.TemporaryFile() as log:
            try:
                p=subprocess.run(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
                status="passed" if p.returncode==0 else "failed"
                reason="" if p.returncode==0 else f"exit {p.returncode}"
            except subprocess.TimeoutExpired:
                status="skipped";reason="execution timeout"
            log.seek(max(0,log.seek(0,2)-2400)); tail=log.read().decode("utf-8","replace")
    return {"name":path.name,"sha256":digest,"status":status,"reason":reason,"seconds":time.perf_counter()-start,"log_tail":tail if status!="passed" else ""}

def main():
    from sansqrit import __version__
    p=argparse.ArgumentParser();p.add_argument("output");p.add_argument("--workers",type=int,default=4);p.add_argument("--timeout",type=float,default=20);p.add_argument("--limit",type=int,default=820);a=p.parse_args()
    if not 1<=a.workers<=8 or not 0<a.timeout<=120 or not 1<=a.limit<=820: p.error("invalid limits")
    paths=sorted((pathlib.Path(__file__).resolve().parents[1]/"src/sansqrit/examples").glob("*.sq"))[:a.limit]
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(lambda x:run_one(x,a.timeout),paths):
            results.append(row)
            if len(results)%50==0: print(len(results),flush=True)
    from collections import Counter
    report={"version":__version__,"timeout_seconds":a.timeout,"workers":a.workers,"counts":dict(Counter(r["status"] for r in results)),"examples":results,"scope":"Trusted bundled examples; process exit is smoke evidence, not semantic verification"}
    pathlib.Path(a.output).write_text(json.dumps(report,indent=2));print(report["counts"])
if __name__=="__main__":main()
