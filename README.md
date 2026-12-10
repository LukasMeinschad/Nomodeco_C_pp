# Nomodeco meets C++

Goal of this repo is to speedup different subroutines of the Decomposing Vibrations package:

https://github.com/KemalOenen/decomposing-vibrations

using C++, multiprocessing, threading and different optimization techniques.

This project is coded in cooperation with:

+ Christian Hörtnagel
+ Jakub Fleischer
+ Lukas Meinschad

## Repository layout

```
include/nomodeco/bmatrix.hpp   C++ API (B-matrix)
include/nomodeco/geometry.hpp  small geometry helpers (inline)
src/bmatrix.cpp                C++ implementation (Eigen, OpenMP)
python/bindings.cpp            pybind11 module `nomodeco_cpp`
python/ic_convert.py           atom names -> index arrays for C++
tests/test_bmatrix.py          C++ vs. bmatrix.py + finite-difference checks
tests/cpp/test_geometry.cpp    C++ unit tests (GoogleTest)
benchmarks/bench_bmatrix.py    Python vs. C++ vs. C++/OpenMP
bmatrix.py, icset_opt.py, topology.py   Python reference (from Nomodeco)
```

## Build & test

Requirements: C++17 compiler, CMake >= 3.18, Eigen 3, OpenMP, Python with numpy, scipy, pybind11, pytest.

```bash
# Ubuntu: sudo apt install cmake libeigen3-dev    |  conda: conda install -c conda-forge eigen cmake
pip install numpy scipy pybind11 pytest
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure   # C++ unit tests
python -m pytest tests -v                      # C++ vs. Python
python benchmarks/bench_bmatrix.py
```

## Usage from Python

```python
import nomodeco_cpp
from ic_convert import ic_to_indices

idx = ic_to_indices(atom_symbols, bonds, angles, linear_angles, out_of_plane, dihedrals)
B = nomodeco_cpp.b_matrix(coords, **idx)   # same formulas as bmatrix.py
```
