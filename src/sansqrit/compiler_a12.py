"""Bounded non-executing legacy circuit lowering and exact linear rewrites."""
from __future__ import annotations
import ast, math, operator, re
from .errors import ValidationError, ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR, INSTRUCTION_SET, canonical_name
from .compiler_a11 import parse_sq, _fail
from .quantum.parameters import Parameter, parse_expression

def parse_legacy_sq(source, *, max_qubits=500, max_operations=10000, max_steps=100000, lines=None):
    """Compile a static simulate block; deliberately reject host/runtime side effects.
    Legacy gates take wires first. Static integer loops and if/else are unrolled.
    A measured classical register may condition gates using c[i] == 0/1.
    ``lines`` receives the source line of every instruction.
    """
    if not isinstance(source,str) or len(source.encode())>2<<20: raise ResourceLimitExceeded("source byte budget")
    from .dsl import translate, source_lines
    import io,tokenize
    try:
        depth=0
        for t in tokenize.generate_tokens(io.StringIO(source).readline):
            if t.type==tokenize.OP and t.string=="{":depth+=1
            elif t.type==tokenize.OP and t.string=="}":
                depth-=1
                if depth<0:raise ValidationError("unmatched closing brace")
        if depth:raise ValidationError("unclosed native block")
    except (tokenize.TokenError,IndentationError) as e:raise ValidationError("invalid native token sequence") from e
    line_map=[]
    try: tree=source_lines(ast.parse(translate(source,line_map=line_map)),line_map)
    except (SyntaxError,ValueError,RecursionError) as e:
        at=getattr(e,"lineno",None)
        raise ValidationError("invalid legacy circuit syntax",details={"line":line_map[min(at,len(line_map))-1]} if at and line_map else {}) from e
    if sum(1 for _ in ast.walk(tree))>max_steps: raise ResourceLimitExceeded("AST budget")
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.With):_fail(tree,"expected one simulate block")
    block=tree.body[0]
    if len(block.items)!=1:_fail(block,"expected one simulate context")
    call=block.items[0].context_expr
    if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.func.id!="simulate" or len(call.args)!=1:_fail(block,"simulate requires one width")
    def lit(n):
        try:return ast.literal_eval(n)
        except (ValueError,TypeError,SyntaxError,RecursionError):_fail(n,"expected literal")
    n=lit(call.args[0])
    if type(n)!=int or not 1<=n<=max_qubits:raise ResourceLimitExceeded("invalid native width")
    # Only execution hint is accepted, and explicitly recorded rather than used.
    hints={}
    for kw in call.keywords:
        if kw.arg!="engine" or "engine" in hints or not isinstance(lit(kw.value),str):_fail(kw,"unsupported runtime option")
        hints["engine"]=lit(kw.value)
    c=CircuitIR(n,0,metadata={"native_execution_hints":hints})
    env={}; symbols={}; regs={}; steps=0; where=[]
    arithmetic={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}
    comparisons={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge}
    def integer(x):
        if isinstance(x,ast.Constant) and type(x.value)==int:v=x.value
        elif isinstance(x,ast.Name) and x.id in env:v=env[x.id]
        elif isinstance(x,ast.UnaryOp) and isinstance(x.op,(ast.USub,ast.UAdd)):v=integer(x.operand)*(-1 if isinstance(x.op,ast.USub) else 1)
        elif isinstance(x,ast.BinOp) and type(x.op) in arithmetic:
            try:v=arithmetic[type(x.op)](integer(x.left),integer(x.right))
            except ArithmeticError:_fail(x,"invalid integer arithmetic")
        else:_fail(x,"expected static integer")
        if abs(v)>10**9:raise ResourceLimitExceeded("static integer budget")
        return v
    def wire(x,kind):
        if isinstance(x,ast.Subscript) and isinstance(x.value,ast.Name) and regs.get(x.value.id)==kind:return integer(x.slice)
        if kind=="q" and isinstance(x,ast.Constant):return integer(x)
        _fail(x,"expected declared register index")
    def angle(x):
        # Substitute only known loop constants and PI; no host references.
        class Replace(ast.NodeTransformer):
            def visit_Name(self,node):
                if node.id in env:return ast.copy_location(ast.Constant(env[node.id]),node)
                if node.id in ("PI","pi"):return ast.copy_location(ast.Constant(math.pi),node)
                return node
        import copy
        try:return parse_expression(ast.unparse(Replace().visit(copy.deepcopy(x))),symbols,allow_new_symbols=False)
        except (ArithmeticError,ValueError,RecursionError,OverflowError) as e:_fail(x,"invalid parameter expression")
    def walk(body,condition=None,depth=0):
        nonlocal steps
        if depth>32:raise ResourceLimitExceeded("control nesting budget")
        for s in body:
            steps+=1
            if steps>max_steps:raise ResourceLimitExceeded("static lowering step budget")
            if isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name) and condition is None:
                name=s.targets[0].id
                if name.startswith("_") or name in regs or name in symbols:_fail(s,"duplicate or reserved declaration")
                v=s.value
                if isinstance(v,ast.Call) and isinstance(v.func,ast.Name) and len(v.args)==1 and not v.keywords:
                    if depth:_fail(s,"registers and parameters must be top-level")
                    if v.func.id=="quantum_register" and integer(v.args[0])==n and "q" not in regs.values():regs[name]="q";continue
                    if v.func.id=="classical_register" and "c" not in regs.values() and 0<integer(v.args[0])<=max_qubits:
                        c.n_clbits=integer(v.args[0]);regs[name]="c";continue
                    if v.func.id=="Parameter" and isinstance(lit(v.args[0]),str):symbols[name]=Parameter(lit(v.args[0]));continue
                    _fail(s,"unsupported declaration")
                env[name]=integer(v);continue
            if isinstance(s,ast.For) and isinstance(s.target,ast.Name) and not s.orelse and isinstance(s.iter,ast.Call) and isinstance(s.iter.func,ast.Name) and s.iter.func.id=="range" and 1<=len(s.iter.args)<=3 and not s.iter.keywords:
                name=s.target.id
                if name in regs or name in symbols or name.startswith("_"):_fail(s,"invalid loop variable")
                try:r=range(*(integer(x) for x in s.iter.args))
                except ValueError:_fail(s,"invalid range")
                if len(r)>max_steps-steps:raise ResourceLimitExceeded("loop budget")
                old=env.get(name);known=name in env
                for j in r:
                    env[name]=j;walk(s.body,condition,depth+1)
                if known:env[name]=old
                else:env.pop(name,None)
                continue
            if isinstance(s,ast.If) and isinstance(s.test,ast.Compare) and len(s.test.ops)==len(s.test.comparators)==1:
                a,b=s.test.left,s.test.comparators[0];op=type(s.test.ops[0])
                if isinstance(a,ast.Subscript):
                    if condition is not None or op not in (ast.Eq,ast.NotEq):_fail(s,"nested or complex dynamic predicate unsupported")
                    bit=wire(a,"c");value=integer(b)
                    if not 0<=bit<c.n_clbits or value not in (0,1):_fail(s,"invalid classical predicate")
                    if op==ast.NotEq:value=1-value
                    walk(s.body,(bit,value),depth+1);walk(s.orelse,(bit,1-value),depth+1)
                elif op in comparisons:walk(s.body if comparisons[op](integer(a),integer(b)) else s.orelse,condition,depth+1)
                else:_fail(s,"unsupported predicate")
                continue
            if not isinstance(s,ast.Expr) or not isinstance(s.value,ast.Call) or not isinstance(s.value.func,ast.Name) or s.value.keywords:_fail(s,"only bounded static control and gate statements are supported")
            v=s.value
            try:g=canonical_name(v.func.id)
            except ValidationError as e:e.details.setdefault("line",s.lineno);raise
            if len(c)>=max_operations:raise ResourceLimitExceeded("operation budget")
            if g in ("measure","reset","barrier"):
                if condition is not None:_fail(s,"dynamic branches may contain gates only")
                if g=="measure" and len(v.args)==2:c.measure(wire(v.args[0],"q"),wire(v.args[1],"c"))
                elif g=="reset" and len(v.args)==1:c.reset(wire(v.args[0],"q"))
                elif g=="barrier":c.barrier(*(wire(x,"q") for x in v.args))
                else:_fail(s,"directive arity")
                where.append(s.lineno)
                continue
            if g not in INSTRUCTION_SET:_fail(s,"unsupported gate")
            nq,np=INSTRUCTION_SET[g];nq=len(v.args)-np if nq is None else nq
            if len(v.args)!=nq+np:_fail(s,"gate arity")
            try:c.append(g,[wire(x,"q") for x in v.args[:nq]],[angle(x) for x in v.args[nq:]],condition=condition)
            except ValidationError as e:e.details.setdefault("line",s.lineno);raise
            where.append(s.lineno)
    walk(block.body)
    if lines is not None:lines[:]=where
    return c

def parse_native(source,**kwargs):
    if re.search(r"(?m)^\s*simulate\s*\(",source):return parse_legacy_sq(source,**kwargs)
    return parse_sq(source,**kwargs)

def linear_map(n, instructions):
    """GF(2) row masks representing output bits as XORs of input bits."""
    rows=[1<<i for i in range(n)]
    for ins in instructions:
        a,b=ins.qubits
        if ins.name=="CNOT":rows[b]^=rows[a]
        elif ins.name=="SWAP":rows[a],rows[b]=rows[b],rows[a]
        else:raise ValidationError("not a linear reversible gate")
    return tuple(rows)

def optimize_linear(c):
    """Replace contiguous CNOT/SWAP blocks by verified Gaussian synthesis, only if cheaper."""
    out=CircuitIR(c.n_qubits,c.n_clbits,name=c.name,metadata=dict(c.metadata),global_phase=c.global_phase)
    block=[]
    def append(i):out.append(i.name,i.qubits,i.params,clbits=i.clbits,condition=i.condition,matrix=i.matrix,label=i.label)
    def flush():
        if not block:return
        active=sorted({q for i in block for q in i.qubits});local={q:i for i,q in enumerate(active)};m=len(active)
        rows=list(linear_map(c.n_qubits,block));rows=[sum(((rows[q]>>a)&1)<<local[a] for a in active) for q in active];original=tuple(rows);ops=[]
        for j in range(m):
            k=next(k for k in range(j,m) if rows[k]&(1<<j))
            if k!=j:rows[j],rows[k]=rows[k],rows[j];ops.append(("SWAP",active[j],active[k]))
            for k in range(m):
                if k!=j and rows[k]&(1<<j):rows[k]^=rows[j];ops.append(("CNOT",active[j],active[k]))
        if rows!=[1<<i for i in range(m)]:raise ValidationError("linear synthesis failed")
        cand=CircuitIR(c.n_qubits)
        for g,a,b in reversed(ops):cand.append(g,[a,b])
        if linear_map(c.n_qubits,cand)!=linear_map(c.n_qubits,block):raise ValidationError("linear verification failed")
        cost=lambda xs:sum(3 if i.name=="SWAP" else 1 for i in xs)
        for i in cand if cost(cand)<cost(block) else block:append(i)
        block.clear()
    for i in c:
        if i.name in ("CNOT","SWAP") and i.condition is None and not i.label: block.append(i)
        else:flush();append(i)
    flush();return out

def lower_definitions(definitions, entry, *, max_operations=10000,max_definitions=128):
    """Compile data-only, numeric, named gate definitions with explicit wire mapping.
    Schema: {name:{"wires":n,"steps":[{"gate":name,"wires":[...],"params":[...]}]}}.
    Cycles/unknown gates/conditionals/host fields rejected. Numeric definitions only.
    """
    if not isinstance(definitions,dict) or not 1<=len(definitions)<=max_definitions or entry not in definitions:raise ValidationError("invalid definition table")
    for k,v in definitions.items():
        if not isinstance(k,str) or not k.isidentifier() or k.startswith("_") or not isinstance(v,dict) or set(v)!={"wires","steps"} or type(v["wires"])!=int or not 1<=v["wires"]<=500 or not isinstance(v["steps"],list):raise ValidationError("invalid definition")
        try:canonical_name(k)
        except ValidationError:pass
        else:raise ValidationError("definition shadows built-in")
    out=CircuitIR(definitions[entry]["wires"]);visits=0
    def expand(name,wires,stack):
        nonlocal visits
        if name in stack:raise ValidationError("recursive gate definition: "+" -> ".join((*stack,name)))
        d=definitions[name]
        if len(wires)!=d["wires"]:raise ValidationError("composite arity mismatch")
        for s in d["steps"]:
            visits+=1
            if visits>max_operations*4 or len(out)>=max_operations:raise ResourceLimitExceeded("unrolling budget")
            if not isinstance(s,dict) or set(s)-{"gate","wires","params"} or not {"gate","wires"}<=set(s) or not isinstance(s["gate"],str) or not isinstance(s["wires"],list) or any(type(q)!=int or not 0<=q<len(wires) for q in s["wires"]) or len(set(s["wires"]))!=len(s["wires"]):raise ValidationError("invalid definition step")
            mapped=[wires[q] for q in s["wires"]];params=s.get("params",[])
            if not isinstance(params,list) or any(type(p) not in (int,float) or not math.isfinite(p) for p in params):raise ValidationError("numeric parameter list required")
            if s["gate"] in definitions:
                if params:raise ValidationError("nested definition parameter forwarding unsupported")
                expand(s["gate"],mapped,(*stack,name))
            else:
                g=canonical_name(s["gate"])
                if g not in INSTRUCTION_SET:raise ValidationError("non-gate definition step")
                out.append(g,mapped,params)
    expand(entry,list(range(out.n_qubits)),())
    return out
