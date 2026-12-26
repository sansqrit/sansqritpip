"""Local transactional event log and replay checkpoints.

Exactly-once applies to state committed in this SQLite database, not arbitrary
network side effects; callbacks must be deterministic and side-effect-free.
"""
import hashlib,json,sqlite3
from contextlib import closing
from pathlib import Path
from .errors import ValidationError,ResourceLimitExceeded

def _json(value,max_bytes):
    try:s=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)
    except (TypeError,ValueError) as e:raise ValidationError("event/state must be JSON serializable") from e
    if len(s.encode())>max_bytes:raise ResourceLimitExceeded("event/state payload limit")
    return s

class EventLog:
    def __init__(self,path,*,max_events=100000,max_event_bytes=65536,max_state_bytes=1<<20):
        if any(type(x)!=int or x<1 for x in (max_events,max_event_bytes,max_state_bytes)):raise ValidationError("positive event budgets required")
        self.path=str(Path(path));self.max_events=max_events;self.max_event_bytes=max_event_bytes;self.max_state_bytes=max_state_bytes
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT UNIQUE NOT NULL,digest TEXT NOT NULL,payload TEXT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS consumers(name TEXT PRIMARY KEY,seq INTEGER NOT NULL,state TEXT NOT NULL)")
    def append(self,events):
        """Append (ID, JSON payload) pairs atomically; retries with same content are safe."""
        inserted=0
        with closing(sqlite3.connect(self.path)) as c,c:
            c.execute("BEGIN IMMEDIATE");count=c.execute("SELECT count(*) FROM events").fetchone()[0]
            for j,(event_id,payload) in enumerate(events):
                if j>=10000:raise ResourceLimitExceeded("append batch limit")
                if not isinstance(event_id,str) or not 1<=len(event_id)<=256:raise ValidationError("invalid event ID")
                p=_json(payload,self.max_event_bytes);digest=hashlib.sha256(p.encode()).hexdigest()
                prev=c.execute("SELECT digest,payload FROM events WHERE id=?",(event_id,)).fetchone()
                if prev:
                    if prev!=(digest,p):raise ValidationError("event ID collision")
                    continue
                if count+inserted>=self.max_events:raise ResourceLimitExceeded("event log capacity")
                c.execute("INSERT INTO events(id,digest,payload) VALUES (?,?,?)",(event_id,digest,p));inserted+=1
        return inserted
    def checkpoint(self,name):
        with closing(sqlite3.connect(self.path)) as c:
            row=c.execute("SELECT seq,state FROM consumers WHERE name=?",(name,)).fetchone()
        return None if row is None else {"sequence":row[0],"state":json.loads(row[1])}
    def consume(self,name,reducer,*,initial=None,batch_size=1000):
        """Atomically reduce and checkpoint a bounded sequence; rollback on errors."""
        if not isinstance(name,str) or not 1<=len(name)<=256 or not callable(reducer) or type(batch_size)!=int or not 1<=batch_size<=10000:raise ValidationError("invalid consumer")
        with closing(sqlite3.connect(self.path)) as c,c:
            c.execute("BEGIN IMMEDIATE")
            checkpoint=c.execute("SELECT seq,state FROM consumers WHERE name=?",(name,)).fetchone()
            seq,state=(0,json.loads(_json(initial,self.max_state_bytes))) if checkpoint is None else (checkpoint[0],json.loads(checkpoint[1]))
            rows=c.execute("SELECT seq,id,digest,payload FROM events WHERE seq>? ORDER BY seq LIMIT ?",(seq,batch_size)).fetchall()
            for seq,event_id,digest,payload in rows:
                if hashlib.sha256(payload.encode()).hexdigest()!=digest:raise ValidationError("event payload integrity mismatch")
                state=reducer(state,{"sequence":seq,"id":event_id,"payload":json.loads(payload)})
                # enforce bound after each state transition
                _json(state,self.max_state_bytes)
            c.execute("INSERT INTO consumers(name,seq,state) VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET seq=excluded.seq,state=excluded.state",(name,seq,_json(state,self.max_state_bytes)))
        return {"sequence":seq,"state":state,"processed":len(rows)}

def apply_cdc(state,event,*,key="id"):
    """Pure ordered CDC reducer for complete row upserts/tombstones."""
    if state is None:state={}
    if not isinstance(state,dict) or not isinstance(event,dict):raise ValidationError("invalid CDC state/event")
    p=event["payload"]
    if not isinstance(p,dict) or p.get("op") not in {"upsert","delete"} or not isinstance(p.get(key),(str,int)) or isinstance(p[key],bool):raise ValidationError("invalid CDC record")
    identity=("s:" if isinstance(p[key],str) else "i:")+str(p[key]);out=dict(state)
    if p["op"]=="delete":out.pop(identity,None)
    else:
        if not isinstance(p.get("row"),dict):raise ValidationError("complete row required")
        out[identity]=dict(p["row"])
    return out
