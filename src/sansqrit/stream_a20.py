"""Durable local SQLite change data capture and atomic replay/outbox.

Untrusted inputs are JSON-compatible values; no arbitrary SQL or callbacks.
SQLite triggers capture changes in the SAME transaction as the source row.
Exactly-once refers only to committed local sink/outbox, not external delivery.
"""
import hashlib,json,sqlite3,time
from contextlib import closing
from pathlib import Path
from itertools import islice
from .errors import ValidationError,ResourceLimitExceeded

def _json(value,cap):
    try:raw=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)
    except (ValueError,TypeError,RecursionError) as exc:raise ValidationError("invalid JSON data") from exc
    if len(raw.encode())>cap:raise ResourceLimitExceeded("JSON payload quota")
    return raw

class SQLiteCDC:
    """Local source, transactional trigger log, replay checkpoint and mirror.
    Public writes occur through bounded methods. The DB file is trusted local
    storage. Separate workers serialize through BEGIN IMMEDIATE."""
    def __init__(self,path,*,max_event_bytes=65536,max_pending_bytes=4<<20,max_pending_events=10000,max_request_ids=100000):
        if any(type(x)!=int or x<1 for x in (max_event_bytes,max_pending_bytes,max_pending_events)) or max_event_bytes>max_pending_bytes or max_pending_bytes>64<<20 or max_pending_events>100000:raise ValidationError("CDC budgets")
        if type(max_request_ids)!=int or not 1<=max_request_ids<=1000000:raise ValidationError("request ledger capacity")
        self.request_cap=max_request_ids;self.path=str(path);self.event_cap=max_event_bytes;self.byte_cap=max_pending_bytes;self.count_cap=max_pending_events
        with self._connection() as c,c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS sq20_requests(event_id TEXT PRIMARY KEY,digest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sq20_source(id TEXT PRIMARY KEY,payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sq20_events(seq INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT NOT NULL,op TEXT NOT NULL,payload TEXT);
            CREATE TABLE IF NOT EXISTS sq20_state(id TEXT PRIMARY KEY,payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sq20_progress(singleton INTEGER PRIMARY KEY CHECK(singleton=1),seq INTEGER NOT NULL);
            INSERT OR IGNORE INTO sq20_progress VALUES(1,0);
            CREATE TABLE IF NOT EXISTS sq20_outbox(seq INTEGER PRIMARY KEY,id TEXT NOT NULL,op TEXT NOT NULL,payload TEXT,acked INTEGER NOT NULL DEFAULT 0);
            CREATE TRIGGER IF NOT EXISTS sq20_insert AFTER INSERT ON sq20_source BEGIN INSERT INTO sq20_events(id,op,payload) VALUES(new.id,'upsert',new.payload); END;
            CREATE TRIGGER IF NOT EXISTS sq20_update AFTER UPDATE OF payload ON sq20_source WHEN old.payload!=new.payload BEGIN INSERT INTO sq20_events(id,op,payload) VALUES(new.id,'upsert',new.payload); END;
            CREATE TRIGGER IF NOT EXISTS sq20_delete AFTER DELETE ON sq20_source BEGIN INSERT INTO sq20_events(id,op,payload) VALUES(old.id,'delete',NULL); END;
            """)
    def _connection(self):
        c=sqlite3.connect(self.path,timeout=5);c.execute("PRAGMA synchronous=FULL");return closing(c)
    def _pending(self,c):
        seq=c.execute("SELECT seq FROM sq20_progress WHERE singleton=1").fetchone()[0]
        # Include undelivered outbox; consumption cannot make storage pressure disappear.
        n,b=c.execute("SELECT count(*),coalesce(sum(length(CAST(id AS BLOB))+coalesce(length(CAST(payload AS BLOB)),0)+64),0) FROM sq20_events WHERE seq>?",(seq,)).fetchone()
        n2,b2=c.execute("SELECT count(*),coalesce(sum(length(CAST(id AS BLOB))+coalesce(length(CAST(payload AS BLOB)),0)+64),0) FROM sq20_outbox WHERE acked=0").fetchone()
        return seq,n+n2,b+b2
    def write(self,changes):
        """Atomic upserts/deletes; immutable event IDs deduplicate even after later updates."""
        with self._connection() as c,c:
            c.execute("BEGIN IMMEDIATE")
            for i,change in enumerate(changes):
                if i>=10000:raise ResourceLimitExceeded("source transaction operation cap")
                if not isinstance(change,dict) or change.get("op") not in ("upsert","delete") or not isinstance(change.get("id"),str) or not 1<=len(change["id"].encode())<=256:raise ValidationError("invalid CDC change")
                event_id=change.get("event_id")
                if not isinstance(event_id,str) or not 1<=len(event_id.encode())<=256:raise ValidationError("immutable event_id required")
                digest=hashlib.sha256(_json(change,self.event_cap+2048).encode()).hexdigest()
                prior=c.execute("SELECT digest FROM sq20_requests WHERE event_id=?",(event_id,)).fetchone()
                if prior:
                    if prior[0]!=digest:raise ValidationError("event ID content conflict")
                    continue
                if c.execute("SELECT count(*) FROM sq20_requests").fetchone()[0]>=self.request_cap:raise ResourceLimitExceeded("request deduplication ledger full; no unsafe eviction")
                c.execute("INSERT INTO sq20_requests VALUES (?,?)",(event_id,digest))
                k=change["id"]
                if change["op"]=="upsert":
                    if not isinstance(change.get("row"),dict):raise ValidationError("upsert requires complete row")
                    raw=_json(change["row"],self.event_cap)
                    c.execute("INSERT INTO sq20_source VALUES (?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",(k,raw))
                else:c.execute("DELETE FROM sq20_source WHERE id=?",(k,))
                _,n,b=self._pending(c)
                if n>self.count_cap or b>self.byte_cap:raise ResourceLimitExceeded("CDC backpressure: source transaction rolled back")
            return self._pending(c)
    def consume(self,*,batch_size=128,_after_apply=None):
        """Commit sink rows, one outbox item per sequence and watermark together.
        _after_apply is private testing instrumentation; never execute untrusted hooks."""
        if type(batch_size)!=int or not 1<=batch_size<=1000:raise ValidationError("consumer batch bound")
        with self._connection() as c,c:
            c.execute("BEGIN IMMEDIATE");seq=c.execute("SELECT seq FROM sq20_progress WHERE singleton=1").fetchone()[0]
            # Read one event at a time; validate size before materializing payload.
            cur=c.execute("SELECT seq,id,op,CASE WHEN coalesce(length(CAST(payload AS BLOB)),0)<=? THEN payload END,coalesce(length(CAST(payload AS BLOB)),0) FROM sq20_events WHERE seq>? ORDER BY seq LIMIT ?",(self.event_cap,seq,batch_size))
            count=0
            for s,k,op,raw,size in cur:
                if size>self.event_cap or op not in ("upsert","delete") or (op=="upsert" and raw is None):raise ValidationError("invalid CDC stored event")
                if op=="upsert":
                    if not isinstance(json.loads(raw),dict):raise ValidationError("invalid CDC row")
                    c.execute("INSERT INTO sq20_state VALUES (?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",(k,raw))
                else:c.execute("DELETE FROM sq20_state WHERE id=?",(k,))
                c.execute("INSERT INTO sq20_outbox(seq,id,op,payload) VALUES (?,?,?,?)",(s,k,op,raw));seq=s;count+=1
                if _after_apply:_after_apply(s)
            c.execute("UPDATE sq20_progress SET seq=? WHERE singleton=1",(seq,))
            # Processed log rows removed transactionally; outbox retains unacknowledged action.
            c.execute("DELETE FROM sq20_events WHERE seq<=?",(seq,))
        return {"sequence":seq,"processed":count}
    def snapshot(self,*,max_rows=10000,max_bytes=8<<20):
        if type(max_rows)!=int or not 1<=max_rows<=100000 or type(max_bytes)!=int or not 1<=max_bytes<=64<<20:raise ValidationError("snapshot budget")
        result={};total=0
        with self._connection() as c:
            for k,size,raw in c.execute("SELECT id,length(CAST(payload AS BLOB)),CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END FROM sq20_state ORDER BY id",(max_bytes,)):
                total+=size+len(k.encode())+64
                if total>max_bytes or len(result)>=max_rows or raw is None:raise ResourceLimitExceeded("snapshot bound")
                result[k]=json.loads(raw)
        return result
    def read_outbox(self,*,limit=128):
        if type(limit)!=int or not 1<=limit<=1000:raise ValidationError("outbox batch limit")
        with self._connection() as c:
            return [{"sequence":s,"id":k,"op":op,"row":None if p is None else json.loads(p)} for s,k,op,p in c.execute("SELECT seq,id,op,payload FROM sq20_outbox WHERE acked=0 ORDER BY seq LIMIT ?",(limit,))]
    def acknowledge(self,sequence):
        """Acknowledge exact local outbox ID; no external action is performed."""
        if type(sequence)!=int or sequence<1:raise ValidationError("outbox sequence")
        with self._connection() as c,c:
            c.execute("DELETE FROM sq20_outbox WHERE seq=?",(sequence,))
    def stats(self):
        with self._connection() as c:
            s,n,b=self._pending(c)
        return {"sequence":s,"pending_events_including_outbox":n,"pending_logical_bytes":b,"byte_cap":self.byte_cap}

def read_atomic_inbox(directory,*,max_bytes=1<<20,max_files=100):
    """Poll a trusted drop directory using explicit writer protocol: producer
    writes *.partial, flushes/fsyncs, then atomically publishes to *.ready.
    Only ready files are considered; stat/hash recheck detects mutation.
    No automatic deletion/acknowledgement and no external cloud notification."""
    root=Path(directory)
    if type(max_bytes)!=int or not 1<=max_bytes<=64<<20 or type(max_files)!=int or not 1<=max_files<=1000 or not root.is_dir():raise ValidationError("inbox limits")
    ready=sorted(islice((p for p in root.iterdir() if p.suffix==".ready"),max_files+1))
    if len(ready)>max_files:raise ResourceLimitExceeded("inbox file limit")
    for p in ready:
        if p.is_symlink() or not p.is_file():raise ValidationError("nonregular ready file")
        a=p.stat()
        if a.st_size>max_bytes:raise ResourceLimitExceeded("ready file byte limit")
        with p.open("rb") as f:raw=f.read(max_bytes+1)
        b=p.stat()
        if len(raw)>max_bytes or len(raw)!=a.st_size or (a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns)!=(b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns):raise ValidationError("file changed during read")
        yield {"name":p.name,"digest":hashlib.sha256(raw).hexdigest(),"bytes":raw}

def write_ready(directory,name,data,*,max_bytes=1<<20):
    """Reference writer protocol; never overwrite a ready file."""
    import os,uuid
    if type(max_bytes)!=int or not 1<=max_bytes<=64<<20 or not isinstance(name,str) or not name or name in (".","..") or Path(name).name!=name or "/" in name or "\\" in name or not isinstance(data,bytes) or len(data)>max_bytes:raise ValidationError("ready writer parameters")
    p=Path(directory);target=p/(name+".ready");temp=p/(name+"."+uuid.uuid4().hex+".partial")
    try:
        with temp.open("xb") as f:f.write(data);f.flush();os.fsync(f.fileno())
        # Hard-link creation is exclusive and atomically publishes complete bytes.
        os.link(temp,target)
    finally:
        if temp.exists():temp.unlink()
    return target
