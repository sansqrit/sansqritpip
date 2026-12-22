"""Portable pure-Python build by default; opt-in C++ extension."""
import os
from setuptools import setup,Extension
ext=[]
if os.getenv("SANSQRIT_BUILD_NATIVE")=="1":
    ext=[Extension("sansqrit._formula_native",["native/formula_kernel.cpp"],language="c++")]
setup(ext_modules=ext)
