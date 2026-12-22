"""Local transactional approval/outbox with tenant-scoped idempotency."""
from contextlib import closing
import hashlib,json,sqlite3,time
from .errors import ValidationError,ResourceLimitExceeded

class LocalApprovalOutbox:
    """Caller must authenticate tenant and actor externally. No remote delivery or secure erase."""
    def __init__(self,path):
        self.path=str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""CREATE TABLE IF NOT EXISTS requests(tenant TEXT,key TEXT,actor TEXT,digest TEXT,payload TEXT,expiry REAL,status TEXT,PRIMARY KEY(tenant,key));
            CREATE TABLE IF NOT EXISTS outputs(tenant TEXT,key TEXT,payload TEXT,PRIMARY KEY(tenant,key));
            CREATE TABLE IF NOT EXISTS audit(tenant TEXT,key TEXT,actor TEXT,event TEXT,at REAL);""")
    @staticmethod
    def _validate(*ids):
        if any(not isinstance(x,str) or not x.strip() or len(x)>128 for x in ids):raise ValidationError("invalid identity")
    def _audit(self,db,t,k,a,event):
        db.execute("INSERT INTO audit VALUES(?,?,?,?,?)",(t,k,a,event,time.time()))
    def submit(self,tenant,key,actor,payload,*,expires_at):
        self._validate(tenant,key,actor)
        raw=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)
        if len(raw.encode())>1<<20:raise ResourceLimitExceeded("payload budget")
        if not isinstance(expires_at,(int,float)) or not time.time()<expires_at<time.time()+366*86400:raise ValidationError("invalid expiry")
        digest=hashlib.sha256(raw.encode()).hexdigest()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT actor,digest,expiry,status FROM requests WHERE tenant=? AND key=?",(tenant,key)).fetchone()
            if row:
                if row[:3]!=(actor,digest,expires_at):raise ValidationError("idempotency conflict")
                return row[3]
            db.execute("INSERT INTO requests VALUES(?,?,?,?,?,?,?)",(tenant,key,actor,digest,raw,expires_at,"pending"))
            self._audit(db,tenant,key,actor,"submitted");return "pending"
    def _transition(self,tenant,key,actor,expected,new):
        self._validate(tenant,key,actor)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT actor,payload,expiry,status FROM requests WHERE tenant=? AND key=?",(tenant,key)).fetchone()
            if not row or row[2]<=time.time():raise ValidationError("unknown or expired request")
            if new=="approved" and row[0]==actor:raise ValidationError("reviewer must differ from requester")
            if row[3]==new:return new
            if row[3]!=expected:raise ValidationError("invalid transition")
            if new=="committed":db.execute("INSERT INTO outputs VALUES(?,?,?)",(tenant,key,row[1]))
            db.execute("UPDATE requests SET status=? WHERE tenant=? AND key=?",(new,tenant,key))
            self._audit(db,tenant,key,actor,new);return new
    def approve(self,tenant,key,actor):return self._transition(tenant,key,actor,"pending","approved")
    def commit(self,tenant,key,actor):return self._transition(tenant,key,actor,"approved","committed")
    def output(self,tenant,key):
        self._validate(tenant,key)
        with closing(sqlite3.connect(self.path)) as db, db:
            row=db.execute("SELECT o.payload FROM outputs o JOIN requests r USING(tenant,key) WHERE tenant=? AND key=? AND r.expiry>?",(tenant,key,time.time())).fetchone()
        if row is None:raise KeyError(key)
        return json.loads(row[0])
    def audit(self,tenant):
        self._validate(tenant)
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("SELECT key,actor,event,at FROM audit WHERE tenant=? ORDER BY rowid",(tenant,)).fetchall()
    def purge_expired(self,tenant):
        self._validate(tenant)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            args=(tenant,time.time())
            for table in ("outputs","audit"):
                db.execute(f"DELETE FROM {table} WHERE tenant=? AND key IN (SELECT key FROM requests WHERE tenant=? AND expiry<=?)",(tenant,*args))
            return db.execute("DELETE FROM requests WHERE tenant=? AND expiry<=?",args).rowcount
