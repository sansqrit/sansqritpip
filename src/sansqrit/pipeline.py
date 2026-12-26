"""Bounded event ingestion and one-line decision execution over validated snapshots."""
from __future__ import annotations
from contextlib import closing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable
from .errors import ValidationError, ResourceLimitExceeded
from .data_io import load_table, apply_schema, snapshot_id, Schema
from .registry import run


@dataclass(frozen=True)
class DataBatch:
    sequence: int
    snapshot: str
    received_at: str
    rows: tuple[dict,...]

def iter_batches(events: Iterable[Mapping], *, batch_size=128, max_batches=None):
    """Pull bounded batches from any caller-owned event source, without opening network connections.

    Delivery is at-most-once from the supplied iterator; durable offsets and exactly-once
    semantics belong to the caller's connector. Backpressure arises from pull iteration.
    """
    if not isinstance(batch_size,int) or batch_size<1 or batch_size>100000:
        raise ValidationError("batch_size must be 1..100000")
    if max_batches is not None and (not isinstance(max_batches,int) or max_batches<1):
        raise ValidationError("max_batches must be positive")
    it=iter(events);seq=0
    while max_batches is None or seq<max_batches:
        rows=[]
        for _ in range(batch_size):
            try: item=next(it)
            except StopIteration:break
            if not isinstance(item,Mapping):raise ValidationError("event must be a mapping")
            rows.append(dict(item))
        if not rows:return
        seq+=1
        yield DataBatch(seq,snapshot_id(rows),datetime.now(timezone.utc).isoformat(),tuple(rows))


@dataclass
class PipelineResult:
    snapshot: str
    rows: int
    result: Any
    quality: dict | None


def run_pipeline(name: str, source: Any, *, mapper: Callable, schema: Schema|None=None, sheet=None, max_rows=100000, **options):
    """Load a bounded table/batch, validate, map to registered function inputs, execute.
 
    The mapper is trusted application Python; no evaluation of strings or generated code.
    File loads use existing data_io connectors (not a streaming file reader).
    """
    if max_rows<1:raise ValidationError("max_rows must be positive")
    rows=[dict(r) for r in source.rows] if isinstance(source,DataBatch) else load_table(source,sheet=sheet)
    if len(rows)>max_rows:raise ResourceLimitExceeded("table row budget exceeded")
    quality=None
    if schema is not None:
        rows, report=apply_schema(rows,schema)
        quality=report.to_dict()
        if not report.ok:raise ValidationError("data quality validation failed",details=quality)
    inputs=mapper(rows)
    if not isinstance(inputs,Mapping):raise ValidationError("mapper must return registered input mapping")
    return PipelineResult(snapshot_id(rows),len(rows),run(name,dict(inputs),**options),quality)

class CheckpointStore:
    """SQLite offset checkpoints for caller-controlled replayable sources.
    Atomic monotonic compare-and-set per stream; not exactly-once external side effects.
    """
    def __init__(self,path):
        import sqlite3
        self.path=str(path)
        with closing(sqlite3.connect(self.path)) as c, c:c.execute("CREATE TABLE IF NOT EXISTS checkpoints (stream TEXT PRIMARY KEY, offset INTEGER NOT NULL, snapshot TEXT NOT NULL)")
    def read(self,stream):
        import sqlite3
        with closing(sqlite3.connect(self.path)) as c, c:
            row=c.execute("SELECT offset,snapshot FROM checkpoints WHERE stream=?",(stream,)).fetchone()
        return tuple(row) if row else None
    def commit(self,stream,offset,snapshot,*,expected=None):
        import sqlite3
        if not isinstance(stream,str) or not stream or not isinstance(offset,int) or not 0<=offset<2**63 or not isinstance(snapshot,str) or not snapshot:raise ValidationError("invalid checkpoint")
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute("BEGIN IMMEDIATE")
            row=c.execute("SELECT offset,snapshot FROM checkpoints WHERE stream=?",(stream,)).fetchone()
            old=row[0] if row else None
            if row and tuple(row)==(offset,snapshot):return False
            if old!=expected or (old is not None and offset<=old):raise ValidationError("stale or nonmonotonic checkpoint")
            c.execute("INSERT INTO checkpoints VALUES (?,?,?) ON CONFLICT(stream) DO UPDATE SET offset=excluded.offset,snapshot=excluded.snapshot",(stream,offset,snapshot))
        return True
