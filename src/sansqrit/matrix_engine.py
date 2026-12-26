"""Bounded matrix intelligence: symbolic sparse joins, block recipes and exact-byte storage.

Matrix dimensions and coordinate indices are Python integers (including 2**500).
Only active coordinates are stored. Numeric arithmetic is complex128, not symbolic
exact arithmetic; structural cache hits never substitute unknown numeric values.
"""
from __future__ import annotations
from contextlib import closing
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
import json
import math
import sqlite3
import struct
import threading
import zlib
from pathlib import Path
from typing import Mapping
import numpy as np
from .errors import ResourceLimitExceeded, ValidationError

Coord = tuple[int, int]


def _integer(v):
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class SparseMatrix:
    """Canonical coordinate representation; explicit zero entries are omitted."""
    shape: tuple[int, int]
    entries: tuple[tuple[int, int, complex], ...]

    def __post_init__(self):
        if len(self.shape) != 2 or any(not _integer(n) or n <= 0 for n in self.shape):
            raise ValidationError("matrix dimensions must be positive integers")
        seen = set()
        for i, j, v in self.entries:
            if not _integer(i) or not _integer(j) or not (0 <= i < self.shape[0] and 0 <= j < self.shape[1]):
                raise ValidationError("coordinate out of range")
            if (i, j) in seen or not v or not math.isfinite(v.real) or not math.isfinite(v.imag):
                raise ValidationError("duplicate, zero or nonfinite sparse entry")
            seen.add((i,j))
        if tuple(sorted(self.entries, key=lambda x:x[:2])) != self.entries:
            raise ValidationError("entries must be sorted")

    @classmethod
    def from_entries(cls, shape, entries: Mapping[Coord, complex]):
        return cls(tuple(shape), tuple((i,j,complex(v)) for (i,j),v in sorted(entries.items()) if v != 0))

    @classmethod
    def from_dense(cls, a):
        a = np.asarray(a, dtype=np.complex128)
        if a.ndim != 2:
            raise ValidationError("matrix must have two dimensions")
        return cls.from_entries(a.shape, {(int(i),int(j)): a[i,j] for i,j in zip(*np.nonzero(a))})

    @classmethod
    def from_scipy(cls, matrix):
        c=matrix.tocoo(copy=True);c.sum_duplicates()
        return cls.from_entries(c.shape,{(int(i),int(j)):v for i,j,v in zip(c.row,c.col,c.data)})

    def to_scipy(self, format="coo", *, max_index_bytes=64*1024**2):
        from scipy.sparse import coo_matrix
        if format not in {"coo","csr","csc"}:raise ValidationError("unsupported sparse format")
        if max(self.shape)>2**63-1 or (format=="csr" and (self.shape[0]+1)*8>max_index_bytes) or (format=="csc" and (self.shape[1]+1)*8>max_index_bytes) or self.nnz*32>max_index_bytes:
            raise ResourceLimitExceeded("SciPy index allocation exceeds budget; use native coordinates")
        i=[r for r,c,v in self.entries];j=[c for r,c,v in self.entries];v=[v for r,c,v in self.entries]
        return coo_matrix((np.asarray(v,dtype=complex),(i,j)),shape=self.shape).asformat(format)

    def to_dense(self, *, max_bytes=64*1024**2):
        if self.shape[0]*self.shape[1]*16 > max_bytes:
            raise ResourceLimitExceeded("dense matrix materialization exceeds budget")
        a = np.zeros(self.shape, dtype=complex)
        for i,j,v in self.entries: a[i,j] = v
        return a

    @cached_property
    def pattern(self):
        return tuple((i,j) for i,j,_ in self.entries)

    @property
    def nnz(self):
        return len(self.entries)


@dataclass(frozen=True)
class FormulaPlan:
    """Coordinates and references to numeric slots, not precomputed answers."""
    left_shape: tuple[int,int]
    right_shape: tuple[int,int]
    left_pattern: tuple[Coord,...]
    right_pattern: tuple[Coord,...]
    terms: tuple[tuple[int,int,int,int], ...]  # output i,j and A/B slot indices

    def evaluate(self, a: SparseMatrix, b: SparseMatrix) -> SparseMatrix:
        if (a.shape,b.shape,a.pattern,b.pattern) != (self.left_shape,self.right_shape,self.left_pattern,self.right_pattern):
            raise ValidationError("formula plan structure differs from input")
        av = [v for _,_,v in a.entries]; bv = [v for _,_,v in b.entries]
        result = defaultdict(complex)
        for i,j,x,y in self.terms:
            result[i,j] += av[x]*bv[y]
        return SparseMatrix.from_entries((a.shape[0],b.shape[1]),result)

    @cached_property
    def _slots(self):
        # Indices of values and output groups, not physical matrix coordinates.
        # Thus the same vectorized path supports 500-bit coordinates.
        outputs = sorted({(i,j) for i,j,_,_ in self.terms})
        groups = {q:k for k,q in enumerate(outputs)}
        slots = np.array([(x,y,groups[i,j]) for i,j,x,y in self.terms],dtype=np.intp).reshape(-1,3)
        slots.flags.writeable=False
        return tuple(outputs),slots

    def bind_values(self, left, right, *, method="auto"):
        """Return all structural output coordinates and native numeric values.
        Explicit zero values are valid here. Values may change without rebuilding the plan.
        """
        if method not in {"auto","numpy","cpp"}:raise ValidationError("unknown formula binding method")
        a=np.asarray(left,dtype=np.complex128);b=np.asarray(right,dtype=np.complex128)
        if a.shape!=(len(self.left_pattern),) or b.shape!=(len(self.right_pattern),):
            raise ValidationError("coefficient slot count mismatch")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValidationError("nonfinite coefficient")
        outputs,slots=self._slots
        if not slots.size:return outputs,np.empty(0,dtype=complex)
        native=None
        if method!="numpy":
            try:from . import _formula_native as native
            except ImportError:
                if method=="cpp":
                    from .errors import FeatureNotAvailableError
                    raise FeatureNotAvailableError("C++ extension unavailable; install native wheel or build with SANSQRIT_BUILD_NATIVE=1")
        if native is not None:
            vals=np.zeros(len(outputs),dtype=np.complex128)
            native.bind(np.ascontiguousarray(a),np.ascontiguousarray(b),np.ascontiguousarray(slots,dtype=np.int64),vals)
        else:
            products=a[slots[:,0]]*b[slots[:,1]]
            g=slots[:,2]
            vals=np.bincount(g,weights=products.real,minlength=len(outputs))+1j*np.bincount(g,weights=products.imag,minlength=len(outputs))
        if not np.isfinite(vals).all():raise ValidationError("nonfinite product")
        return outputs,vals

    def evaluate_native(self,a,b):
        if (a.shape,b.shape,a.pattern,b.pattern)!=(self.left_shape,self.right_shape,self.left_pattern,self.right_pattern):
            raise ValidationError("formula plan structure differs from input")
        coords,values=self.bind_values([v for _,_,v in a.entries],[v for _,_,v in b.entries])
        return SparseMatrix.from_entries((a.shape[0],b.shape[1]),dict(zip(coords,values)))

    def prepare_palette(self,left,right,**limits):
        """Prepare reusable exact-byte scalar-pair lookup from this expression plan."""
        from .palette_engine import prepare_palette
        return prepare_palette(self,left,right,**limits)

    def selected(self,a,b,positions):
        """Compute only requested outputs from the retained plan, including explicit zeros."""
        if (a.shape,b.shape,a.pattern,b.pattern)!=(self.left_shape,self.right_shape,self.left_pattern,self.right_pattern):
            raise ValidationError("formula plan structure differs from input")
        wanted=set(positions)
        if any(not (0<=i<a.shape[0] and 0<=j<b.shape[1]) for i,j in wanted):
            raise ValidationError("selected coordinate out of range")
        result=dict.fromkeys(wanted,0j)
        for i,j,x,y in self.terms:
            if (i,j) in wanted:result[i,j]+=a.entries[x][2]*b.entries[y][2]
        return result

    def fingerprint(self):
        payload=(self.left_shape,self.right_shape,self.left_pattern,self.right_pattern)
        return sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest()

    def formulas(self, *, max_terms=10000):
        """Inspect readable slot expressions for bounded plans."""
        if len(self.terms)>max_terms:
            raise ResourceLimitExceeded("formula display exceeds budget")
        out = defaultdict(list)
        for i,j,x,y in self.terms:
            a,k=self.left_pattern[x]; b,c=self.right_pattern[y]
            out[i,j].append(f"A[{a},{k}]*B[{b},{c}]")
        return {key:" + ".join(v) for key,v in out.items()}


class MatrixEngine:
    """Reusable bounded LRU plans and local blocks, with explicit hit counters."""
    def __init__(self, *, max_plans=64, max_terms=250000, max_block_entries=1024, max_blocks=128, max_cached_terms=500000, plan_store=None, block_store=None, max_fold_nodes=250000, max_fold_work=2000000):
        if min(max_plans,max_terms,max_block_entries,max_blocks,max_cached_terms)<1:
            raise ValidationError("cache budgets must be positive")
        self.max_plans=max_plans; self.max_terms=max_terms
        self.max_block_entries=max_block_entries; self.max_blocks=max_blocks; self.max_cached_terms=max_cached_terms
        self._plans=OrderedDict(); self._blocks=OrderedDict(); self._recipes=OrderedDict()
        if plan_store is not None and not isinstance(plan_store,FormulaStore):raise ValidationError("expected FormulaStore")
        self.plan_store=plan_store
        from .matrix_a16 import BlockStore
        if block_store is not None and not isinstance(block_store,BlockStore):raise ValidationError("expected BlockStore")
        self.block_store=block_store
        self._lock=threading.RLock()
        self.max_fold_nodes=max_fold_nodes; self.max_fold_work=max_fold_work; self._folds={}
        self.stats={"plan_hits":0,"plan_misses":0,"block_hits":0,"block_misses":0,"recipe_hits":0,"recipe_misses":0}

    def plan(self,a,b):
        if a.shape[1]!=b.shape[0]:
            raise ValidationError("matrix inner dimensions differ")
        if a.nnz+b.nnz>self.max_terms:
            raise ResourceLimitExceeded("input support exceeds matrix plan budget")
        key=(a.shape,b.shape,a.pattern,b.pattern)
        with self._lock:
            if key in self._plans:
                self.stats["plan_hits"]+=1; self._plans.move_to_end(key); return self._plans[key]
            self.stats["plan_misses"]+=1
            fingerprint=sha256(json.dumps(key,separators=(",",":")).encode()).hexdigest()
            if self.plan_store is not None:
                try:p=self.plan_store.get(fingerprint)
                except KeyError:p=None
                if p is not None:
                    if (p.left_shape,p.right_shape,p.left_pattern,p.right_pattern)!=key:raise ValidationError("persistent plan mismatch")
                    if len(p.terms)>self.max_terms:raise ResourceLimitExceeded("persistent plan exceeds engine term limit")
                    self.stats["persistent_hits"]=self.stats.get("persistent_hits",0)+1
                    self._remember(key,p)
                    return p
                self.stats["persistent_misses"]=self.stats.get("persistent_misses",0)+1
            right=defaultdict(list)
            for y,(k,j) in enumerate(b.pattern): right[k].append((j,y))
            terms=[]
            for x,(i,k) in enumerate(a.pattern):
                for j,y in right[k]:
                    if len(terms)>=self.max_terms:
                        raise ResourceLimitExceeded("symbolic multiplication exceeds term budget")
                    terms.append((i,j,x,y))
            p=FormulaPlan(a.shape,b.shape,a.pattern,b.pattern,tuple(terms))
            if self.plan_store is not None:self.plan_store.put(p)
            self._remember(key,p)
            return p

    def _remember(self,key,p):
        self._plans[key]=p
        while len(self._plans)>self.max_plans or sum(len(x.terms)+len(x.left_pattern)+len(x.right_pattern) for x in self._plans.values())>self.max_cached_terms:self._plans.popitem(last=False)

    # ---- folded matrices (weighted_dd): owned by the engine, products remembered between calls
    def folds(self, *, exact=False):
        """The engine's own store of folded matrices: ``exact`` for whole numbers and Clifford+T, else complex128."""
        from .weighted_dd import DDManager, ExactDDManager
        name = "exact" if exact else "rounded"
        with self._lock:
            if name not in self._folds:
                self._folds[name] = (ExactDDManager if exact else DDManager)(max_nodes=self.max_fold_nodes, max_work=self.max_fold_work)
            return self._folds[name]

    def clear_folds(self):
        """Start with empty stores. Matrices made before stay usable and are copied in when they are used again."""
        with self._lock:
            self._folds = {}

    def fold_stats(self):
        with self._lock:
            return {name: {**m.stats, "nodes": len(m.nodes) - 1, "cached": len(m._mul) + len(m._sum)} for name, m in self._folds.items()}

    def fold(self, matrix, *, exact=None):
        """A folded matrix of any shape. ``exact=None`` is exact for whole numbers, fractions and Cyclo values, else rounded."""
        if exact is None:
            exact = self._is_exact(matrix)
        return self.folds(exact=exact).fold(matrix)

    @staticmethod
    def _is_exact(matrix):
        from .weighted_dd import DDMatrix
        if isinstance(matrix, DDMatrix):
            return matrix.manager.exact
        if isinstance(matrix, SparseMatrix):
            return False
        from .exactforms_a35 import Cyclo
        a = np.asarray(matrix)
        return bool(a.dtype.kind in "iub" or a.dtype == object and all(isinstance(x, (int, Fraction, Cyclo)) for x in a.reshape(-1)))

    def fold_circuit(self, circuit, *, exact=False):
        """The matrix of a circuit of gates, folded."""
        return self.folds(exact=exact).circuit(circuit)

    def deferred(self, *factors):
        """A product of folded matrices kept as a formula; ask it for entries, or ``evaluate()`` it."""
        manager, operands = self._fold_operands(factors)
        return manager.deferred(*operands)

    def _fold_operands(self, operands):
        from .weighted_dd import DDMatrix
        folded = [x for x in operands if isinstance(x, DDMatrix)]
        # with no folded operand, the same rule as fold(): exact when every operand is whole numbers or fractions
        exact = folded[0].manager.exact if folded else all(self._is_exact(x) for x in operands)
        if any(x.manager.exact != exact for x in folded):
            raise ValidationError("exact and rounded folded matrices cannot be combined; make both the same way")
        if folded and all(isinstance(x, DDMatrix) and x.manager is folded[0].manager for x in operands):
            return folded[0].manager, list(operands)
        manager = self.folds(exact=exact)
        return manager, [manager.fold(x) for x in operands]

    def _fold_product(self, a, b):
        manager, (x, y) = self._fold_operands((a, b))
        return manager.multiply(x, y)

    def multiply(self,a,b):
        """SparseMatrix operands give a SparseMatrix, as before. With a folded operand the product is folded."""
        from .weighted_dd import DDMatrix
        if isinstance(a, DDMatrix) or isinstance(b, DDMatrix):
            return self._fold_product(a, b)
        p=self.plan(a,b)
        return p.evaluate_native(a,b) if len(p.terms)>=64 else p.evaluate(a,b)

    def selected_plan(self,a,b,positions,**kwargs):
        from .matrix_a12 import selected_plan
        kwargs["max_terms"]=min(kwargs.get("max_terms",self.max_terms),self.max_terms)
        return selected_plan(a,b,positions,**kwargs)

    def selected_cached(self,a,b,positions,store):
        """Use the bounded persistent selected-coordinate store."""
        from .matrix_a13 import SelectedFormulaStore
        if not isinstance(store,SelectedFormulaStore):raise ValidationError("expected SelectedFormulaStore")
        return store.plan(a,b,positions)

    def apply_expression(self, expression, vector, **limits):
        """Matrix-free structured application; no composite matrix materialization."""
        from .matrix_a14 import apply_structured
        return apply_structured(expression, vector, **limits)

    def coordinate_query(self, *, policy="lru", **limits):
        """Reusable selected-coordinate evaluator; explicit work-priority policy.
        LRU remains default for backward compatibility pending broader baselines.
        """
        from .matrix_a15 import CoordinateQuery
        if policy=="lru":return CoordinateQuery(**limits)
        if policy in ("work_priority","disabled"):
            from .matrix_a17 import WorkPriorityQuery
            return WorkPriorityQuery(enabled=policy=="work_priority",**limits)
        raise ValidationError("unknown coordinate cache policy")

    def simplify_expression(self, expression, **limits):
        """Conservative exact symbolic identities over matrix expression DAGs."""
        from .matrix_a17 import simplify
        return simplify(expression,**limits)

    def sparse_chunk_store(self,path,**limits):
        from .matrix_a20 import SparseChunkStore
        return SparseChunkStore(path,**limits)

    def chunk_formula_plan(self,store,left_root,right_root,positions,**limits):
        from .matrix_a20 import chunk_formula_plan
        limits.setdefault("max_terms",self.max_terms)
        return chunk_formula_plan(store,left_root,right_root,positions,**limits)

    def implicit_gate(self,width,wires,matrix):
        from .matrix_a20 import ImplicitGate
        return ImplicitGate(width,wires,matrix)

    def formula_source(self,plan,position):
        from .matrix_a20 import formula_source
        return formula_source(plan,position)

    def numeric_session(self, **limits):
        """Isolated bounded numeric expression result interning and JVP session."""
        from .matrix_a18 import NumericSession
        return NumericSession(**limits)

    def tenant_cache(self, **limits):
        """Provision isolated local tenant result caches with bearer tokens."""
        from .matrix_a18 import TenantMatrixCache
        return TenantMatrixCache(**limits)

    def circuit_expression(self, circuit, **limits):
        """Reusable parametric circuit matrix DAG with analytic derivatives."""
        from .matrix_a18 import CircuitExpressionPlan
        return CircuitExpressionPlan(circuit, **limits)

    def expression_store(self, path, **limits):
        """Open a persistent shared expression-node store, separate from numeric results."""
        from .matrix_a14 import MerkleExpressionStore
        return MerkleExpressionStore(path, **limits)

    def fft_operator(self, column, row=None, **limits):
        """Prepare an explicitly reusable structured FFT numeric operator."""
        from .matrix_a14 import FFTMatvec
        return FFTMatvec(column, row, **limits)

    def multiply_sparse_chain(self,matrices,**limits):
        from .matrix_a13 import multiply_sparse_chain
        return multiply_sparse_chain(matrices,engine=self,**limits)

    def execution_plan(self,a,b,**limits):
        from .matrix_a16 import execution_plan
        return execution_plan(self,a,b,**limits)

    def multiply_adaptive(self,a,b,*,method="auto",max_bytes=64*1024**2):
        """Native CSR/BLAS, structural engine or folding. Returns (product, chosen_method).
        Conservative upper bounds limit worst-case sparse output and workspace.
        "folded" returns a folded matrix. "auto" folds when an operand is folded, or when every other method would refuse
        and both operands fold to far fewer blocks than they have entries.
        """
        if method not in {"auto","formula","csr","dense","folded"} or max_bytes<1:
            raise ValidationError("invalid multiplication method/budget")
        from .weighted_dd import DDMatrix
        if isinstance(a, DDMatrix) or isinstance(b, DDMatrix):
            if method not in {"auto", "folded"}:
                raise ValidationError("a folded operand can only be multiplied by folding")
            return self._fold_product(a, b), "folded"
        if method == "folded":
            return self._fold_product(a, b), "folded"
        auto = method == "auto"
        if a.shape[1]!=b.shape[0]:raise ValidationError("matrix inner dimensions differ")
        m,k=a.shape;_,n=b.shape
        dense_bytes=16*(m*k+k*n+m*n)
        ca=defaultdict(int);cb=defaultdict(int)
        for _,j in a.pattern:ca[j]+=1
        for i,_ in b.pattern:cb[i]+=1
        products=sum(count*cb[j] for j,count in ca.items())
        output=min(m*n,products)
        csr_bytes=32*(a.nnz+b.nnz+output)+16*(m+k+n+3)
        # Bounds cover only modeled numerical allocations, not total Python RSS.
        dense_ok=dense_bytes<=max_bytes and 128*output<=max_bytes
        csr_ok=max(m,k,n)<2**63 and csr_bytes<=max_bytes and 128*output<=max_bytes
        if method=="auto":
            method="dense" if dense_ok and a.nnz*b.nnz*4>=m*k*k*n else ("csr" if csr_ok else "formula")
        if method=="dense":
            if not dense_ok:raise ResourceLimitExceeded("dense multiplication exceeds budget")
            return SparseMatrix.from_dense(a.to_dense(max_bytes=max_bytes)@b.to_dense(max_bytes=max_bytes)),method
        if method=="csr":
            if not csr_ok:raise ResourceLimitExceeded("CSR multiplication exceeds budget")
            return SparseMatrix.from_scipy(a.to_scipy("csr",max_index_bytes=max_bytes)@b.to_scipy("csr",max_index_bytes=max_bytes)),method
        try:
            if 128*products>max_bytes:raise ResourceLimitExceeded("formula multiplication exceeds modeled term budget")
            return self.multiply(a,b),method
        except ResourceLimitExceeded as refused:
            if not auto:raise
            try:
                manager, (x, y) = self._fold_operands((a, b))
                if 4 * (x.node_count + y.node_count) > a.nnz + b.nnz:  # no repeating structure: folding would not help
                    raise refused
                return manager.multiply(x, y), "folded"
            except ResourceLimitExceeded:
                raise refused from None

    def multiply_compressed(self,a,b):
        """Multiply compatible weighted DD matrices without materializing coordinates."""
        from .weighted_dd import DDMatrix
        if not isinstance(a,DDMatrix) or not isinstance(b,DDMatrix):raise ValidationError("expected weighted DD matrices")
        return a.manager.multiply(a,b)

    def tensor_product(self,a,b,*,max_entries=250000):
        """Of two SparseMatrix operands within max_entries; with a folded operand, factor by factor without expanding."""
        from .weighted_dd import DDMatrix
        if isinstance(a, DDMatrix) or isinstance(b, DDMatrix):
            manager, (x, y) = self._fold_operands((a, b))
            return manager.kron(x, y)
        if a.nnz*b.nnz>max_entries:raise ResourceLimitExceeded("tensor product support exceeds budget")
        return SparseMatrix.from_entries((a.shape[0]*b.shape[0],a.shape[1]*b.shape[1]),
            {(i*b.shape[0]+r,j*b.shape[1]+c):v*w for i,j,v in a.entries for r,c,w in b.entries})


    def multiply_chain(self, matrices, *, max_bytes=64*1024**2):
        """Dense-dimension matrix-chain DP, executing chosen parenthesization via adaptive kernels.
        Cost model counts scalar multiplies, not actual sparse fill-in; no global optimum claim.
        """
        seq=tuple(matrices);n=len(seq)
        if not 1<=n<=64 or any(not isinstance(x,SparseMatrix) for x in seq):raise ValidationError("expected 1–64 sparse factors")
        if any(a.shape[1]!=b.shape[0] for a,b in zip(seq,seq[1:])):raise ValidationError("chain dimensions differ")
        d=[seq[0].shape[0]]+[x.shape[1] for x in seq]
        costs={};splits={}
        for i in range(n):costs[i,i]=0
        for span in range(2,n+1):
            for i in range(n-span+1):
                j=i+span-1
                costs[i,j],splits[i,j]=min((costs[i,k]+costs[k+1,j]+d[i]*d[k+1]*d[j+1],k) for k in range(i,j))
        trace=[]
        def run(i,j):
            if i==j:return seq[i]
            k=splits[i,j];a=run(i,k);b=run(k+1,j)
            result,method=self.multiply_adaptive(a,b,max_bytes=max_bytes)
            trace.append({"range":[i,j],"split":k,"method":method,"output_nnz":result.nnz})
            return result
        result=run(0,n-1)
        return result,{"estimated_dense_scalar_products":costs[0,n-1],"steps":trace}
    def multiply_batch(self,pairs):
        """Lazily bind successive numeric matrices to their structural plans."""
        for a,b in pairs:yield self.multiply(a,b)

    def block(self, matrix):
        """Intern bounded immutable complex128 blocks using full canonical bytes."""
        m=np.asarray(matrix,dtype="<c16",order="C")
        if m.ndim!=2 or m.size>self.max_block_entries:
            raise ResourceLimitExceeded("local block exceeds cache budget")
        if not np.isfinite(m).all(): raise ValidationError("nonfinite matrix")
        raw=m.tobytes()
        key=(m.shape,raw)
        with self._lock:
            if key in self._blocks:
                self.stats["block_hits"]+=1; self._blocks.move_to_end(key); return self._blocks[key]
            self.stats["block_misses"]+=1
            frozen=self.block_store.intern(m)[1] if self.block_store is not None else np.frombuffer(raw,dtype="<c16").reshape(m.shape)
            self._blocks[key]=frozen
            while len(self._blocks)>self.max_blocks: self._blocks.popitem(last=False)
            return frozen

    def transitions(self, matrix):
        """Expression-level structural recipe: for each column, nonzero row slots."""
        m=self.block(matrix)
        if m.shape[0]!=m.shape[1]: raise ValidationError("gate block must be square")
        key=(m.shape,np.packbits(m!=0).tobytes())
        with self._lock:
            if key in self._recipes:
                self.stats["recipe_hits"]+=1; self._recipes.move_to_end(key); recipe=self._recipes[key]
            else:
                self.stats["recipe_misses"]+=1
                recipe=tuple(tuple(int(r) for r in np.flatnonzero(m[:,c])) for c in range(m.shape[1]))
                self._recipes[key]=recipe
                while len(self._recipes)>self.max_blocks: self._recipes.popitem(last=False)
        return tuple(tuple((r,complex(m[r,c])) for r in rows) for c,rows in enumerate(recipe))

    def apply_sparse(self, state, matrix, qubits, *, max_support=100000):
        """Apply a local operator without expanding the register-sized matrix."""
        qs=tuple(qubits)
        if not qs or len(set(qs))!=len(qs) or min(qs)<0: raise ValidationError("invalid target wires")
        m=np.asarray(matrix)
        if m.shape!=(1<<len(qs),)*2: raise ValidationError("gate shape mismatch")
        transitions=self.transitions(m)
        mask=sum(1<<q for q in qs)
        offsets=tuple(sum(((r>>(len(qs)-1-k))&1)<<q for k,q in enumerate(qs)) for r in range(len(transitions)))
        out=defaultdict(complex)
        for basis,v in state.items():
            col=0
            for q in qs: col=(col<<1)|((basis>>q)&1)
            for row,c in transitions[col]:
                dest=(basis&~mask)|offsets[row]
                out[dest]+=v*c
                if len(out)>max_support: raise ResourceLimitExceeded("sparse intermediate support exceeds budget")
        return {i:v for i,v in out.items() if v!=0}

    def local_formula(self,width,wires,matrix):
        from .matrix_a16 import LocalFormula
        return LocalFormula.prepare(width,wires,matrix)

    def apply_structured(self,width,state,**operation):
        from .matrix_a16 import structured_apply
        return structured_apply(width,state,**operation)

    def apply_dense(self, state, n, matrix, qubits):
        """Local block multiplication, using BLAS without a full-register matrix."""
        m=self.block(matrix); axes=[n-1-q for q in qubits]; k=len(axes)
        moved=np.moveaxis(np.asarray(state).reshape((2,)*n),axes,range(k))
        result=(m @ moved.reshape(1<<k,-1)).reshape(moved.shape)
        return np.moveaxis(result,range(k),axes).reshape(-1)


def encode_matrix(matrix: SparseMatrix) -> bytes:
    """Versioned canonical dictionary encoding. Values interned by full 16-byte identity."""
    values=[]; ids={}; entries=[]
    for i,j,v in matrix.entries:
        raw=struct.pack("<dd",v.real,v.imag)
        if raw not in ids: ids[raw]=len(values); values.append(raw.hex())
        entries.append([i,j,ids[raw]])
    return json.dumps({"format":"sqmx-1","shape":matrix.shape,"values":values,"entries":entries},separators=(",",":"),sort_keys=True).encode()


def decode_matrix(raw: bytes) -> SparseMatrix:
    try:
        d=json.loads(raw)
        if d["format"]!="sqmx-1": raise ValueError("unknown format")
        values=[complex(*struct.unpack("<dd",bytes.fromhex(v))) for v in d["values"]]
        entries=[]
        for i,j,k in d["entries"]:
            if not _integer(k) or not 0<=k<len(values): raise ValueError("invalid dictionary index")
            entries.append((i,j,values[k]))
        return SparseMatrix(tuple(d["shape"]),tuple(entries))
    except (TypeError,ValueError,KeyError,IndexError,AttributeError,OverflowError,RecursionError,struct.error) as e:
        raise ValidationError("invalid matrix encoding") from e


class MatrixStore:
    """Local SQLite CAS for whole matrices. SHA-256 IDs; full bytes checked on hits."""
    def __init__(self,path: str|Path,*,max_payload=16*1024**2,max_store_bytes=256*1024**2):
        self.path=str(path); self.max_payload=max_payload; self.max_store_bytes=max_store_bytes
        if min(max_payload,max_store_bytes)<1: raise ValidationError("invalid storage budget")
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute("CREATE TABLE IF NOT EXISTS matrices (id TEXT PRIMARY KEY, payload BLOB NOT NULL)")

    def _unpack(self,blob):
        dec=zlib.decompressobj()
        try: raw=dec.decompress(blob,self.max_payload+1)
        except zlib.error as e: raise ValidationError("corrupt matrix payload") from e
        if len(raw)>self.max_payload or not dec.eof or dec.unused_data:
            raise ValidationError("invalid or oversized compressed matrix")
        return raw

    def put(self,matrix):
        raw=encode_matrix(matrix)
        if len(raw)>self.max_payload: raise ResourceLimitExceeded("matrix payload exceeds budget")
        key=sha256(raw).hexdigest(); compressed=zlib.compress(raw)
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute("BEGIN IMMEDIATE")
            old=con.execute("SELECT payload FROM matrices WHERE id=?",(key,)).fetchone()
            if old:
                if self._unpack(old[0])!=raw: raise ValidationError("matrix content collision or corruption")
            else:
                size=con.execute("SELECT COALESCE(SUM(length(payload)),0) FROM matrices").fetchone()[0]
                if size+len(compressed)>self.max_store_bytes: raise ResourceLimitExceeded("matrix store budget exceeded")
                con.execute("INSERT INTO matrices VALUES (?,?)",(key,compressed))
        return key

    def get(self,key):
        with closing(sqlite3.connect(self.path)) as con, con:
            row=con.execute("SELECT payload FROM matrices WHERE id=?",(key,)).fetchone()
        if row is None: raise KeyError(key)
        raw=self._unpack(row[0])
        if sha256(raw).hexdigest()!=key: raise ValidationError("matrix digest mismatch")
        return decode_matrix(raw)

    def stats(self):
        with closing(sqlite3.connect(self.path)) as con, con:
            n,size=con.execute("SELECT COUNT(*),COALESCE(SUM(length(payload)),0) FROM matrices").fetchone()
        return {"objects":n,"compressed_payload_bytes":size}

DEFAULT_MATRIX_ENGINE=MatrixEngine()

class FormulaStore:
    """Persistent content-checked formula plans. Stores symbolic terms, never coefficients."""
    def __init__(self,path,*,max_payload=16*1024**2,max_terms=250000,max_store_bytes=256*1024**2):
        if min(max_payload,max_terms,max_store_bytes)<1:raise ValidationError("invalid plan store budget")
        self.path=str(path);self.max_payload=max_payload;self.max_terms=max_terms;self.max_store_bytes=max_store_bytes
        with closing(sqlite3.connect(self.path)) as c, c:c.execute("CREATE TABLE IF NOT EXISTS formula_plans (id TEXT PRIMARY KEY, payload BLOB NOT NULL, checksum TEXT NOT NULL)")
    def _raw(self,p):
        if len(p.terms)>self.max_terms or len(p.left_pattern)+len(p.right_pattern)>self.max_terms:raise ResourceLimitExceeded("plan exceeds storage term budget")
        return json.dumps({"format":"sqformula-1","precision":"complex128","left_shape":p.left_shape,"right_shape":p.right_shape,"left_pattern":p.left_pattern,"right_pattern":p.right_pattern,"terms":p.terms},separators=(",",":"),sort_keys=True).encode()
    def _unpack(self,blob,checksum):
        dec=zlib.decompressobj()
        try:raw=dec.decompress(blob,self.max_payload+1)
        except zlib.error as e:raise ValidationError("corrupt formula plan") from e
        if len(raw)>self.max_payload or not dec.eof or dec.unused_data or sha256(raw).hexdigest()!=checksum:
            raise ValidationError("invalid formula payload or checksum")
        return raw
    def put(self,p):
        raw=self._raw(p)
        if len(raw)>self.max_payload:raise ResourceLimitExceeded("formula payload exceeds budget")
        key=p.fingerprint();checksum=sha256(raw).hexdigest();blob=zlib.compress(raw)
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute("BEGIN IMMEDIATE")
            old=c.execute("SELECT payload,checksum FROM formula_plans WHERE id=?",(key,)).fetchone()
            if old:
                if self._unpack(*old)!=raw:raise ValidationError("formula identity collision or incompatible plan version")
            else:
                n=c.execute("SELECT COALESCE(SUM(length(payload)),0) FROM formula_plans").fetchone()[0]
                if n+len(blob)>self.max_store_bytes:raise ResourceLimitExceeded("formula store capacity exceeded")
                c.execute("INSERT INTO formula_plans VALUES (?,?,?)",(key,blob,checksum))
        return key
    def get(self,key):
        with closing(sqlite3.connect(self.path)) as c, c:
            row=c.execute("SELECT payload,checksum FROM formula_plans WHERE id=?",(key,)).fetchone()
        if not row:raise KeyError(key)
        try:
            d=json.loads(self._unpack(*row))
            if d["format"]!="sqformula-1" or d["precision"]!="complex128":raise ValueError("version")
            aa=tuple(d["left_shape"]);bb=tuple(d["right_shape"]);a=tuple(map(tuple,d["left_pattern"]));b=tuple(map(tuple,d["right_pattern"]));terms=tuple(map(tuple,d["terms"]))
            if len(terms)>self.max_terms or len(a)+len(b)>self.max_terms:raise ValueError("budget")
            A=SparseMatrix(aa,tuple((i,j,1+0j) for i,j in a));B=SparseMatrix(bb,tuple((i,j,1+0j) for i,j in b))
            if aa[1]!=bb[0]:raise ValueError("dimensions")
            # Check unique slot pairs, shared index and expected cardinality. No numeric multiplication.
            left=defaultdict(int);right=defaultdict(int)
            for _,k in a:left[k]+=1
            for k,_ in b:right[k]+=1
            if len(terms)!=sum(v*right[k] for k,v in left.items()):raise ValueError("missing terms")
            seen=set()
            for i,j,x,y in terms:
                if not all(_integer(v) for v in (i,j,x,y)) or not (0<=x<len(a) and 0<=y<len(b)) or (x,y) in seen or a[x]!=(i,b[y][0]) or b[y][1]!=j:raise ValueError("bad slots")
                seen.add((x,y))
            p=FormulaPlan(aa,bb,a,b,terms)
            if p.fingerprint()!=key:raise ValueError("fingerprint")
            return p
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError,RecursionError) as e:raise ValidationError("invalid formula plan") from e
