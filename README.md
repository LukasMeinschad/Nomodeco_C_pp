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
include/nomodeco/bmatrix.hpp   C++ API (Wilson B-matrix)
src/bmatrix.cpp                C++ implementation (Eigen, OpenMP)
python/bindings.cpp            pybind11 module `nomodeco_cpp`
python/ic_convert.py           atom names -> index arrays for C++
tests/test_bmatrix.py          C++ vs. bmatrix.py + finite-difference checks
benchmarks/bench_bmatrix.py    Python vs. C++ vs. C++/OpenMP
bmatrix.py, icset_opt.py, topology.py   Python reference (from Nomodeco)
```

## Build & test

Requirements: C++17 compiler, CMake >= 3.18, Eigen 3, OpenMP, Python with numpy, scipy, pybind11, pytest.

```bash
# Ubuntu: sudo apt install cmake libeigen3-dev    |  conda: conda install -c conda-forge eigen cmake
pip install numpy scipy pybind11 pytest
cmake -S . -B build && cmake --build build -j
python -m pytest tests -v
python benchmarks/bench_bmatrix.py
```

## Usage from Python

```python
import nomodeco_cpp
from ic_convert import ic_to_indices

idx = ic_to_indices(atom_symbols, bonds, angles, linear_angles, out_of_plane, dihedrals)
B = nomodeco_cpp.b_matrix(coords, **idx)                       # identical to bmatrix.py
B = nomodeco_cpp.b_matrix(coords, **idx, convention=nomodeco_cpp.Convention.wilson)  # corrected
```

## Known issues in the Python reference (`bmatrix.py`)

Found while porting; the C++ code offers both behaviours (`Convention.python` / `Convention.wilson`):

1. **Torsions:** the cross terms for the two central atoms have the wrong sign compared to
   Wilson, Decius & Cross. The rows of B do not sum to zero (B is not translationally invariant).
2. **Out-of-plane:** Nomodeco generates tuples as `(central, wag, c, d)`, but `b_matrix()` evaluates
   the geometry with the *wagging* atom as center. In addition, negative out-of-plane angles are
   clipped to 0.

The `wilson` convention is verified against finite differences of the signed dihedral and
the out-of-plane angle (`tests/test_bmatrix.py`).
