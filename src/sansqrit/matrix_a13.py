"""Bounded persistent selected formula reuse and support-aware chain planning."""
from __future__ import annotations
from contextlib import closing
from collections import defaultdict
from hashlib import sha256
import json,sqlite3,time
from .errors import ValidationError,ResourceLimitExceeded
from .matrix_engine import SparseMatrix,DEFAULT_MATRIX_ENGINE
from .matrix_a12 import selected_plan,SelectedPlan

def _raw(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def _key(a,b,positions):
    return sha256(_raw(["sqselected/1","complex128",a.shape,b.shape,a.pattern,b.pattern,positions])).hexdigest()

class SelectedFormulaStore:
    """Disk-backed LRU for selected coordinate expressions (never numeric results).
    Validates stored slot coverage against actual support, including zero queries.
    Store limits cover logical payload bytes, not SQLite file/page overhead.
    """
    def __init__(self,path,*,max_bytes=64<<20,max_payload=4<<20,max_terms=250000,max_positions=10000):
        if any(type(x)!=int or x<1 for x in (max_bytes,max_payload,max_terms,max_positions)):raise ValidationError("positive store budgets required")
        self.path=str(path);self.max_bytes=max_bytes;self.max_payload=min(max_payload,max_bytes);self.max_terms=max_terms;self.max_positions=max_positions
        self.stats={"hits":0,"misses":0,"evictions":0,"rejected":0}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS selected_formula (key TEXT PRIMARY KEY,payload BLOB NOT NULL,checksum TEXT NOT NULL,touched INTEGER NOT NULL)")
    def plan(self,a,b,positions):
        from itertools import islice
        pos=tuple(tuple(p) for p in islice(iter(positions),self.max_positions+1))
        if len(pos)>self.max_positions or a.nnz+b.nnz>self.max_terms:raise ResourceLimitExceeded("selected plan input budget")
        if a.shape[1]!=b.shape[0] or any(len(p)!=2 or any(type(v)!=int for v in p) or not 0<=p[0]<a.shape[0] or not 0<=p[1]<b.shape[1] for p in pos) or len(set(pos))!=len(pos):raise ValidationError("invalid coordinates or dimensions")
        key=_key(a,b,pos)
        with closing(sqlite3.connect(self.path)) as db, db:
            row=db.execute("SELECT length(payload), CASE WHEN length(payload)<=? THEN payload END,checksum FROM selected_formula WHERE key=?",(self.max_payload,key)).fetchone()
            if row:
                if row[0]>self.max_payload or not isinstance(row[1],bytes) or sha256(row[1]).hexdigest()!=row[2]:raise ValidationError("selected formula integrity failure")
                try:
                    terms=tuple((tuple(p),x,y) for p,x,y in json.loads(row[1]))
                    if len(terms)>self.max_terms:raise ValueError("term budget")
                    left=defaultdict(set);right=defaultdict(set)
                    for i,k in a.pattern:left[i].add(k)
                    for k,j in b.pattern:right[j].add(k)
                    expected=0;work=0
                    for i,j in pos:
                        work+=min(len(left[i]),len(right[j]))
                        if work>self.max_terms:raise ValueError("work budget")
                        expected+=len(left[i]&right[j])
                    if len(terms)!=expected:raise ValueError("incomplete terms")
                    seen=set();requested=set(pos)
                    for p,x,y in terms:
                        if p not in requested or type(x)!=int or type(y)!=int or not 0<=x<a.nnz or not 0<=y<b.nnz or (x,y) in seen or a.pattern[x]!=(p[0],b.pattern[y][0]) or b.pattern[y][1]!=p[1]:raise ValueError("incorrect slot")
                        seen.add((x,y))
                except (TypeError,ValueError,KeyError,IndexError) as e:raise ValidationError("invalid selected formula") from e
                db.execute("UPDATE selected_formula SET touched=? WHERE key=?",(time.time_ns(),key))
                self.stats["hits"]+=1
                return SelectedPlan(a.shape,b.shape,a.pattern,b.pattern,pos,terms)
        self.stats["misses"]+=1
        plan=selected_plan(a,b,pos,max_terms=self.max_terms,max_positions=self.max_positions)
        payload=_raw(plan.terms)
        if len(payload)>self.max_payload:
            self.stats["rejected"]+=1
            return plan
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM selected_formula WHERE key=?",(key,)).fetchone():
                size=db.execute("SELECT COALESCE(SUM(length(payload)),0) FROM selected_formula").fetchone()[0]
                while size+len(payload)>self.max_bytes:
                    old,n=db.execute("SELECT key,length(payload) FROM selected_formula ORDER BY touched,key LIMIT 1").fetchone()
                    db.execute("DELETE FROM selected_formula WHERE key=?",(old,));size-=n;self.stats["evictions"]+=1
                db.execute("INSERT INTO selected_formula VALUES (?,?,?,?)",(key,payload,sha256(payload).hexdigest(),time.time_ns()))
        return plan

def sparse_chain_plan(matrices,*,max_matrices=24,max_work=1000000,max_support=250000):
    """DP over Boolean support products; cost = candidate scalar products.
    Structural support is an upper bound (numeric cancellations not predicted).
    """
    from itertools import islice
    seq=tuple(islice(iter(matrices),max_matrices+1))
    n=len(seq)
    if not 1<=n<=max_matrices<=64 or any(not isinstance(x,SparseMatrix) for x in seq):raise ValidationError("bounded sparse matrix chain required")
    if any(a.shape[1]!=b.shape[0] for a,b in zip(seq,seq[1:])):raise ValidationError("incompatible chain")
    if sum(x.nnz for x in seq)>max_support:raise ResourceLimitExceeded("support budget")
    pat={(i,i):set(x.pattern) for i,x in enumerate(seq)};cost={(i,i):0 for i in range(n)};splits={};work=0;resident=sum(x.nnz for x in seq)
    for size in range(2,n+1):
        for i in range(n-size+1):
            j=i+size-1;best=None
            for k in range(i,j):
                right=defaultdict(list)
                for r,c in pat[k+1,j]:right[r].append(c)
                operations=sum(len(right[t]) for _,t in pat[i,k])
                work+=operations+len(pat[i,k])+len(pat[k+1,j])
                if work>max_work:raise ResourceLimitExceeded("chain planning work budget")
                proposal=(cost[i,k]+cost[k+1,j]+operations,k)
                if best is None or proposal<best:best=proposal
            cost[i,j],k=best;splits[i,j]=k
            right=defaultdict(list)
            for r,c in pat[k+1,j]:right[r].append(c)
            support=set()
            work+=sum(len(right[t]) for _,t in pat[i,k])
            if work>max_work:raise ResourceLimitExceeded("chain planning work budget")
            for r,t in pat[i,k]:
                for c in right[t]:
                    support.add((r,c))
                    if resident+len(support)>max_support:raise ResourceLimitExceeded("chain resident support budget")
            resident+=len(support);pat[i,j]=support
    def tree(i,j):
        if i==j:return i
        k=splits[i,j];return tree(i,k),tree(k+1,j)
    return {"tree":tree(0,n-1),"candidate_products":cost[0,n-1],"output_support_bound":len(pat[0,n-1]),"planner_work":work,"resident_support":resident,"scope":"Boolean structural cost; cancellations and actual kernel time not predicted"}

def multiply_sparse_chain(matrices,*,engine=None,**limits):
    from itertools import islice
    seq=tuple(islice(iter(matrices),limits.get("max_matrices",24)+1))
    report=sparse_chain_plan(seq,**limits);engine=engine or DEFAULT_MATRIX_ENGINE
    def run(t):
        if isinstance(t,int):return seq[t]
        return engine.multiply(run(t[0]),run(t[1]))
    return run(report["tree"]),report
