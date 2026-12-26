"""Build next queue and exact 300-row continuation report, preserving roadmap fields."""
import json,csv,sys,pathlib,collections
from sansqrit import catalog
from sansqrit.catalog.status_a15 import CHANGES
def main(prev_dir,out):
    prev_dir=pathlib.Path(prev_dir);out=pathlib.Path(out)
    queue=list(csv.DictReader(open(prev_dir/"a14_remaining_workqueue.csv")))
    old={x["id"]:x for x in csv.DictReader(open(prev_dir/"a14_remaining_features.csv"))}
    previous_selection={x["id"] for x in csv.DictReader(open(prev_dir/"a14_300_feature_register.csv"))}
    selected=[x for x in queue if x["id"] not in previous_selection][:300]
    assert set(CHANGES)<=set(x["id"] for x in selected), set(CHANGES)-set(x["id"] for x in selected)
    def status(r):
        return dict(id=r["id"],feature=r["feature"],priority=r.get("priority",""),layer=r.get("layer",""),previous_status=old.get(r["id"],{}).get("status",r["status"]),status=r["status"],apis="; ".join(r["apis"]),note=r["note"],acceptance=r.get("acceptance",""))
    def write(name,rows):
        if not rows:return
        with open(out/name,"w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    all_rows=[status(r) for r in catalog.rows()]
    by_id={r["id"]:r for r in all_rows};available={"available","available_0_3"}
    report=[]
    for x in selected:
        r=by_id[x["id"]];changed=r["id"] in CHANGES
        disposition="promoted" if changed and r["status"] in available else "advanced_partial" if changed else "retained_unimplemented_acceptance"
        report.append({"handoff_rank":x["handoff_rank"],"disposition":disposition,**r,"next_action":"" if disposition=="promoted" else (r["acceptance"]+" | "+r["note"]).strip(" |")})
    write("a15_300_feature_register.csv",report)
    remaining=[r for r in all_rows if r["status"] not in available];write("a15_remaining_features.csv",remaining)
    queue_next=[r for r in remaining if r["status"]!="out_of_package"]
    rank={"P0":0,"P1":1,"P2":2,"P3":3,"":4}
    queue_next.sort(key=lambda r:(rank.get(r["priority"],5),0 if r["status"].startswith("partial") else 1,r["id"]))
    write("a15_remaining_workqueue.csv",[{"handoff_rank":i+1,"next_action":"Implement or validate remaining acceptance; record actual evidence",**r} for i,r in enumerate(queue_next)])
    report_json={"selected":len(report),"dispositions":dict(collections.Counter(r["disposition"] for r in report)),"all_rows":dict(collections.Counter(r["status"] for r in all_rows)),"catalog_summary":catalog.summary()}
    (out/"a15_catalog_status.json").write_text(json.dumps(report_json,indent=2))
    print(json.dumps(report_json,indent=2))
if __name__=="__main__":main(*sys.argv[1:])
