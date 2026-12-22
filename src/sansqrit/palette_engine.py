"""Exact-byte scalar palette and pair-expression lookup, with reusable value slots.

Prepared palette rules are identities of scalar slots, not hashes of approximate values.
A different coefficient vector is accepted only if every slot respects its declared palette.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import struct
import numpy as np
from .errors import ResourceLimitExceeded,ValidationError

def _intern(values):
    a=np.asarray(values,dtype="<c16")
    if a.ndim!=1 or not np.isfinite(a).all():raise ValidationError("finite one-dimensional coefficients required")
    raw=np.ascontiguousarray(a).view("V16")
    unique,inv=np.unique(raw,return_inverse=True)
    return unique.view("<c16").copy(),inv.astype(np.intp)

def _freeze(a):
    a=np.ascontiguousarray(a);return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

@dataclass(frozen=True)
class PaletteFormula:
    """One product per distinct (left scalar ID,right scalar ID), not one per term."""
    outputs:tuple
    left_ids:np.ndarray
    right_ids:np.ndarray
    left_palette:np.ndarray
    right_palette:np.ndarray
    pairs:np.ndarray
    term_pair:np.ndarray
    groups:np.ndarray
    pattern_fingerprint:str
    def bind(self,left_palette=None,right_palette=None):
        a=self.left_palette if left_palette is None else np.asarray(left_palette,dtype=np.complex128)
        b=self.right_palette if right_palette is None else np.asarray(right_palette,dtype=np.complex128)
        if a.shape!=self.left_palette.shape or b.shape!=self.right_palette.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValidationError("palette shape/values invalid")
        vals=a[self.pairs[:,0]]*b[self.pairs[:,1]]
        out=np.zeros(len(self.outputs),complex)
        np.add.at(out,self.groups,vals[self.term_pair])
        if not np.isfinite(out).all():raise ValidationError("palette output overflow")
        return self.outputs,out
    def bind_slots(self,left,right):
        """Verify slot identities against the prepared equivalence classes."""
        def values(x,ids,p):
            a=np.asarray(x,dtype="<c16")
            if a.shape!=ids.shape or not np.isfinite(a).all():raise ValidationError("coefficient slot vector invalid")
            palette=np.empty(len(p),dtype="<c16");palette[ids]=a
            if not np.array_equal(np.ascontiguousarray(a).view("V16"),np.ascontiguousarray(palette[ids]).view("V16")):raise ValidationError("slot identities changed; rebuild palette")
            return palette
        return self.bind(values(left,self.left_ids,self.left_palette),values(right,self.right_ids,self.right_palette))
    def stats(self):
        return {"terms":int(len(self.term_pair)),"unique_products":int(len(self.pairs)),"left_values":int(len(self.left_palette)),"right_values":int(len(self.right_palette)),"output_slots":len(self.outputs),"numeric_plan_bytes":sum(x.nbytes for x in (self.left_ids,self.right_ids,self.left_palette,self.right_palette,self.pairs,self.term_pair,self.groups))}
    def digest(self):
        h=sha256(self.pattern_fingerprint.encode())
        for x in (self.left_ids,self.right_ids,self.pairs,self.term_pair,self.groups):
            raw=x.astype("<i8").tobytes();h.update(struct.pack("<Q",len(raw)));h.update(raw)
        return h.hexdigest()

def prepare_palette(plan,left,right,*,max_terms=250000,max_bytes=64<<20):
    if len(plan.terms)>max_terms or (len(plan.terms)*96+(len(plan.left_pattern)+len(plan.right_pattern))*64)>max_bytes:raise ResourceLimitExceeded("palette preparation budget")
    a=np.asarray(left,dtype="<c16");b=np.asarray(right,dtype="<c16")
    if a.shape!=(len(plan.left_pattern),) or b.shape!=(len(plan.right_pattern),):raise ValidationError("coefficient slot count")
    av,ai=_intern(a);bv,bi=_intern(b);outputs,slots=plan._slots
    terms=np.column_stack([ai[slots[:,0]],bi[slots[:,1]]])
    pairs,ids=np.unique(terms,axis=0,return_inverse=True)
    return PaletteFormula(outputs,*map(_freeze,(ai,bi,av,bv,pairs,ids,slots[:,2])),plan.fingerprint())
