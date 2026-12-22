"""Completed-only release register plus full remaining work queue."""
import csv,json,sys,pathlib,collections
from sansqrit import catalog
from sansqrit.catalog.status_a20 import CHANGES
def main(prev,out):
    prev=pathlib.Path(prev);out=pathlib.Path(out)
    old={r["id"]:r for r in csv.DictReader(open(prev/"a19_remaining_features.csv"))}
    rows=[]
    for r in catalog.rows():
        rows.append({"id":r["id"],"feature":r["feature"],"priority":r.get("priority",""),"layer":r.get("layer",""),"previous_status":old.get(r["id"],{}).get("status",r["status"]),"status":r["status"],"apis":"; ".join(r["apis"]),"note":r["note"],"acceptance":r.get("acceptance","")})
    by_id={r["id"]:r for r in rows};available={"available","available_0_3"}
    assert set(CHANGES)<=set(old),set(CHANGES)-set(old)
    assert all(by_id[i]["status"] in available and old[i]["status"].startswith("partial") for i in CHANGES)
    done=[{"disposition":"completed",**by_id[i]} for i in CHANGES]
    remaining=[r for r in rows if r["status"] not in available]
    queue=[r for r in remaining if r["status"]!="out_of_package"]
    rank={"P0":0,"P1":1,"P2":2,"P3":3,"":4};queue.sort(key=lambda r:(rank.get(r["priority"],5),0 if r["status"].startswith("partial") else 1,r["id"]))
    def write(name,records):
        with open(out/name,"w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    write("a20_completed_feature_register.csv",done);write("a20_remaining_features.csv",remaining);write("a20_remaining_workqueue.csv",[{"rank":i+1,**r} for i,r in enumerate(queue)])
    summary={"completed":len(done),"completed_prior_partial":len(done),"new_partial_only":0,"unchanged_remaining":len(remaining),"all_rows":dict(collections.Counter(r["status"] for r in rows)),"catalog_summary":catalog.summary()}
    (out/"a20_catalog_status.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=="__main__":main(*sys.argv[1:])
