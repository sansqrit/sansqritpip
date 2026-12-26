"""Deterministic mapping preview: no silent ambiguous alias selection."""
from itertools import islice
from .data_io import Schema,apply_schema,snapshot_id
from .errors import ValidationError,ResourceLimitExceeded

def mapping_preview(columns,schema,*,overrides=None):
    if not isinstance(schema,Schema):raise ValidationError("typed schema required")
    columns=list(columns);overrides=dict(overrides or {})
    if len(columns)>1000 or len(schema.fields)>1000:raise ResourceLimitExceeded("mapping width")
    if any(not isinstance(c,str) or not c.strip() for c in columns) or len(set(columns))!=len(columns):raise ValidationError("invalid source columns")
    if len(set(schema.field_names()))!=len(schema.fields) or set(overrides)-set(schema.field_names()) or set(overrides.values())-set(columns):raise ValidationError("invalid explicit mapping")
    result={};issues=[];used={}
    for f in schema.fields:
        aliases={x.strip().casefold() for x in (f.name,*f.aliases)}
        choices=[k for k in columns if k.strip().casefold() in aliases]
        if f.name in overrides:choices=[overrides[f.name]]
        if len(choices)==1:
            k=choices[0]
            if k in used:issues.append({"field":f.name,"reason":"source_reused","source":k,"other":used[k]})
            else:used[k]=f.name;result[f.name]=k
        elif len(choices)>1:issues.append({"field":f.name,"reason":"ambiguous","choices":choices})
        elif f.required and f.default is None:issues.append({"field":f.name,"reason":"missing"})
    return {"ready":not issues,"mapping":result,"issues":issues,"ignored_columns":[x for x in columns if x not in used]}

def validated_mapping(rows,schema,*,overrides=None,max_rows=10000):
    rows=list(islice(iter(rows),max_rows+1))
    if len(rows)>max_rows:raise ResourceLimitExceeded("mapping row budget")
    if not rows:raise ValidationError("empty input")
    cols=list(dict.fromkeys(k for r in rows for k in r));preview=mapping_preview(cols,schema,overrides=overrides)
    if not preview["ready"]:return {**preview,"rows":None}
    mapped,quality=apply_schema(rows,schema,mapping=preview["mapping"],strict=True)
    return {**preview,"rows":mapped,"quality":quality.to_dict(),"source_snapshot":snapshot_id(rows),"mapped_snapshot":snapshot_id(mapped)}
