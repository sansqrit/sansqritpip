// Optional CPython C++ kernel for structural formula slot binding.
// Native-endian contiguous complex128 coefficient buffers, int64 triples.
// No external NumPy C API dependency. All index arithmetic checked.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>
#include <limits>
struct Buffer {
    Py_buffer v{};
    bool acquired=false;
    bool get(PyObject* obj,int flags) { acquired=PyObject_GetBuffer(obj,&v,flags)==0;return acquired; }
    ~Buffer(){if(acquired)PyBuffer_Release(&v);}
};
static PyObject* bind(PyObject*,PyObject* args){
    PyObject *a,*b,*slots,*out;
    if(!PyArg_ParseTuple(args,"OOOO",&a,&b,&slots,&out))return nullptr;
    Buffer av,bv,sv,ov;
    if(!av.get(a,PyBUF_SIMPLE)||!bv.get(b,PyBUF_SIMPLE)||!sv.get(slots,PyBUF_SIMPLE)||!ov.get(out,PyBUF_WRITABLE|PyBUF_C_CONTIGUOUS))return nullptr;
    if(av.v.len%16||bv.v.len%16||sv.v.len%24||ov.v.len%16){
        PyErr_SetString(PyExc_ValueError,"invalid native kernel buffer sizes");return nullptr;
    }
    auto na=av.v.len/16,nb=bv.v.len/16,no=ov.v.len/16,nt=sv.v.len/24;
    auto* ap=static_cast<const char*>(av.v.buf);auto* bp=static_cast<const char*>(bv.v.buf);
    auto* sp=static_cast<const char*>(sv.v.buf);auto* op=static_cast<char*>(ov.v.buf);
    // Reject overlapping mutable output and inputs (public private-extension misuse).
    auto overlap=[](const Py_buffer& x,const Py_buffer& y){
        auto p=reinterpret_cast<std::uintptr_t>(x.buf),q=reinterpret_cast<std::uintptr_t>(y.buf);
        return x.len>0&&y.len>0&&(p<=q?q-p<static_cast<std::uintptr_t>(x.len):p-q<static_cast<std::uintptr_t>(y.len));
    };
    if(overlap(av.v,ov.v)||overlap(bv.v,ov.v)||overlap(sv.v,ov.v)){PyErr_SetString(PyExc_ValueError,"native output aliases input");return nullptr;}
    std::memset(op,0,static_cast<std::size_t>(ov.v.len));
    for(Py_ssize_t k=0;k<nt;++k){
        std::int64_t idx[3];std::memcpy(idx,sp+24*k,24);
        if(idx[0]<0||idx[0]>=na||idx[1]<0||idx[1]>=nb||idx[2]<0||idx[2]>=no){
            PyErr_SetString(PyExc_ValueError,"native kernel slot out of range");return nullptr;
        }
        double x[2],y[2],r[2];
        std::memcpy(x,ap+16*idx[0],16);std::memcpy(y,bp+16*idx[1],16);std::memcpy(r,op+16*idx[2],16);
        r[0]+=x[0]*y[0]-x[1]*y[1];r[1]+=x[0]*y[1]+x[1]*y[0];
        std::memcpy(op+16*idx[2],r,16);
    }
    Py_RETURN_NONE;
}
static PyMethodDef methods[]={{"bind",bind,METH_VARARGS,"Accumulate complex products into output slots."},{nullptr,nullptr,0,nullptr}};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_formula_native",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__formula_native(){return PyModule_Create(&module);}
