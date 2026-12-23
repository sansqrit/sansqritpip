"""Local no-Python-authoring workbook bridge for registered functions (Python runtime required).
Strict JSON value cells; never execute formulas, macros, external references or cells as code.
"""
import json,zipfile
from pathlib import Path
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from .registry import describe,run,plan

def _openpyxl():
    try:import openpyxl
    except ImportError as e:raise FeatureNotAvailableError("install sansqrit[data] for XLSX wizard") from e
    return openpyxl

def create_template(name,path,*,example=None):
    op=_openpyxl();m=describe(name)
    if not m.get("available"):raise FeatureNotAvailableError("function not runnable")
    inputs=m["inputs"];example=example or {}
    if set(example)-{x["name"] for x in inputs}:raise ValidationError("unknown example field")
    p=Path(path)
    if p.suffix.lower()!=".xlsx" or p.exists():raise ValidationError("new .xlsx path required; no overwrite")
    wb=op.Workbook();ws=wb.active;ws.title="Request";ws.append(["function",name]);ws.append(["input","JSON value","required","description"])
    for item in inputs:
        k=item["name"];value=json.dumps(example[k],allow_nan=False) if k in example else None
        ws.append([k,value,"yes" if item["required"] else "no",item.get("description","")])
        if value is not None:ws.cell(ws.max_row,2).data_type="s"
    ws.freeze_panes="B3";ws.column_dimensions["A"].width=30;ws.column_dimensions["B"].width=72;ws.column_dimensions["C"].width=14;ws.column_dimensions["D"].width=60
    wb.save(p);wb.close();return str(p)

def read_template(path,*,max_bytes=8<<20):
    op=_openpyxl();p=Path(path)
    if p.suffix.lower()!=".xlsx" or p.stat().st_size>max_bytes:raise ResourceLimitExceeded("workbook size/format limit")
    with zipfile.ZipFile(p) as z:
        ns=z.infolist()
        if len(ns)>256 or sum(x.file_size for x in ns)>max_bytes*4 or any("vbaProject" in x.filename or "externalLinks/" in x.filename for x in ns):raise ValidationError("unsupported workbook content or expansion")
    wb=op.load_workbook(p,read_only=True,data_only=False,keep_links=False)
    try:
        if "Request" not in wb:raise ValidationError("Request sheet missing")
        ws=wb["Request"]
        if ws.max_row>512 or ws.max_column>16:raise ResourceLimitExceeded("request sheet budget")
        rows=list(ws.iter_rows(max_col=4))
        if len(rows)<2 or rows[0][0].value!="function" or rows[0][1].data_type=="f":raise ValidationError("invalid request sheet")
        name=rows[0][1].value;m=describe(name);allowed={x["name"]:x for x in m["inputs"]};inputs={}
        seen=set()
        for row in rows[2:]:
            k=row[0].value;cell=row[1]
            if k not in allowed or k in seen or row[0].data_type=="f" or cell.data_type=="f":raise ValidationError("unknown/duplicate field or formula cell")
            seen.add(k)
            if cell.value is not None:
                data=cell.value
                if isinstance(data,(bool,int,float)):inputs[k]=data;continue  # a number or TRUE/FALSE typed in Excel
                if not isinstance(data,str):raise ValidationError("JSON cells must contain literal text")
                try:inputs[k]=json.loads(data,parse_constant=lambda x:(_ for _ in ()).throw(ValueError("nonfinite JSON")))
                except (ValueError,RecursionError) as e:raise ValidationError("invalid JSON input cell") from e
        if any(x["required"] and k not in inputs for k,x in allowed.items()):raise ValidationError("required workbook inputs missing")
        return name,inputs
    finally:wb.close()

def run_workbook(path,*,dry_run=True,**options):
    name,inputs=read_template(path)
    return plan(name,inputs,**options) if dry_run else run(name,inputs,**options)
