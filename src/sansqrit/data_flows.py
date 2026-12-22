"""Replayable safe local data transformations, read-only SQLite, event-time windows."""
from __future__ import annotations
from dataclasses import dataclass
import json, math, sqlite3
from contextlib import closing
from pathlib import Path
from .errors import ValidationError,ResourceLimitExceeded

@dataclass(frozen=True)
class TransformPlan:
    steps:tuple[dict,...]
    def to_json(self):return json.dumps({"version":1,"steps":self.steps},sort_keys=True,allow_nan=False)
    @classmethod
    def from_json(cls,text):
        p=json.loads(text)
        if p.get("version")!=1 or not isinstance(p.get("steps"),list):raise ValidationError("invalid transformation plan")
        return cls(tuple(p["steps"]))
    def apply(self,rows,*,max_rows=100000):
        output=[]
        for ix,row in enumerate(rows):
            if ix>=max_rows:raise ResourceLimitExceeded("transform row budget")
            r=dict(row);keep=True
            for s in self.steps:
                op=s.get("op")
                if op=="select":r={k:r[k] for k in s["fields"]}
                elif op=="rename":
                    m=s["mapping"];keys=[m.get(k,k) for k in r]
                    if len(set(keys))!=len(keys):raise ValidationError("rename collision")
                    r=dict(zip(keys,r.values()))
                elif op=="fill":
                    if r.get(s["field"]) is None:r[s["field"]]=s["value"]
                elif op=="scale":
                    x=float(r[s["field"]])*float(s["factor"])
                    if not math.isfinite(x):raise ValidationError("nonfinite transformed value")
                    r[s["field"]]=x
                elif op=="filter_equal":
                    if r.get(s["field"])!=s["value"]:keep=False;break
                else:raise ValidationError(f"unknown transform {op!r}")
            if keep:output.append(r)
        return output

def sqlite_batches(path,query,params=(),*,batch_size=1000,max_rows=100000,max_vm_steps=5_000_000,allowed_columns=None):
    """Read-only consistent transaction, bounded batches; SQLite query is caller-supplied SQL."""
    if type(batch_size)!=int or not 1<=batch_size<=10000 or type(max_rows)!=int or max_rows<1 or type(max_vm_steps)!=int or max_vm_steps<1000:raise ValidationError("invalid SQL limits")
    if allowed_columns is not None:
        if not isinstance(allowed_columns,dict) or any(not isinstance(k,str) or not isinstance(v,(set,list,tuple,frozenset)) or any(not isinstance(c,str) for c in v) for k,v in allowed_columns.items()):raise ValidationError("invalid SQL column allowlist")
        allowed_columns={k:frozenset(v) for k,v in allowed_columns.items()}
    p=Path(path).resolve(strict=True)
    with closing(sqlite3.connect(p.as_uri()+"?mode=ro",uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON");conn.execute("BEGIN")
        # Prevent attachment, PRAGMA mutations and writes; SQLite query-only remains active.
        allowed={sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION}
        def auth(action,a,b,db,source):
            if action==sqlite3.SQLITE_READ and allowed_columns is not None:
                if db!="main" or a not in allowed_columns or b not in allowed_columns[a]:return sqlite3.SQLITE_DENY
            if action==sqlite3.SQLITE_FUNCTION and str(b).lower() in {"load_extension","writefile","readfile"}:return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY
        remaining=max_vm_steps
        def progress():
            nonlocal remaining
            remaining-=1000
            return int(remaining<=0)
        conn.set_progress_handler(progress,1000)
        conn.set_authorizer(auth)
        try:cur=conn.execute(query,params)
        except sqlite3.OperationalError as exc:
            if remaining<=0:raise ResourceLimitExceeded("SQL virtual machine step budget") from exc
            raise
        if cur.description is None:raise ValidationError("read query required")
        fields=[c[0] for c in cur.description]
        if len(set(fields))!=len(fields):raise ValidationError("duplicate SQL column aliases")
        count=0
        while True:
            try:batch=cur.fetchmany(batch_size)
            except sqlite3.OperationalError as exc:
                if remaining<=0:raise ResourceLimitExceeded("SQL virtual machine step budget") from exc
                raise
            if not batch:break
            count+=len(batch)
            if count>max_rows:raise ResourceLimitExceeded("SQL row budget")
            yield [dict(zip(fields,r)) for r in batch]
        conn.set_authorizer(None)

class EventWindows:
    """In-memory deduplicated tumbling event-time windows; explicit watermarks.

    Late events are rejected, not silently dropped; bounded ID history remains
    until the object is discarded. This is not a durable exactly-once broker.
    """
    def __init__(self,seconds,*,max_events=100000,max_windows=10000):
        if not math.isfinite(seconds) or seconds<=0 or min(max_events,max_windows)<1:raise ValidationError("invalid window options")
        self.seconds=seconds;self.max_events=max_events;self.max_windows=max_windows;self.ids={};self.windows={};self.watermark=-math.inf
    def add(self,event_id,timestamp,value,group=""):
        if not isinstance(event_id,str) or not event_id or not isinstance(group,str) or not math.isfinite(timestamp) or not math.isfinite(value):raise ValidationError("invalid event")
        payload=(timestamp,value,group)
        if event_id in self.ids:
            if self.ids[event_id]!=payload:raise ValidationError("event ID collision")
            return False
        start=math.floor(timestamp/self.seconds)*self.seconds
        if timestamp<self.watermark:raise ValidationError("late event")
        key=(start,group)
        if len(self.ids)>=self.max_events or (key not in self.windows and len(self.windows)>=self.max_windows):raise ResourceLimitExceeded("event backpressure")
        n,total=self.windows.get(key,(0,0.));total+=value
        if not math.isfinite(total):raise ValidationError("nonfinite aggregate")
        self.ids[event_id]=payload;self.windows[key]=(n+1,total);return True
    def advance(self,watermark):
        if not math.isfinite(watermark) or watermark<self.watermark:raise ValidationError("watermark must increase")
        self.watermark=watermark;ready=[]
        for (start,group),(n,total) in sorted(self.windows.items()):
            if start+self.seconds<=watermark:ready.append({"start":start,"end":start+self.seconds,"group":group,"count":n,"sum":total,"mean":total/n})
        for r in ready:del self.windows[(r["start"],r["group"])]
        return ready
