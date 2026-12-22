""" 
Tests for bmatrix_numpy.b_matrix

Types of checks:

    + interface - like shape, inputs
    + Derivatives --> Analytic B-row equals the finite-difference gradient
    + Invariance --> rows do not change under translation / rotation
"""
import itertools

import numpy as np
import pytest

import bmatrix_numpy as bm
from conftest import MOLECULES

EMPTY2 = np.empty((0, 2), dtype=np.int64)
EMPTY3 = np.empty((0, 3), dtype=np.int64)
EMPTY4 = np.empty((0, 4), dtype=np.int64)

# covalent radii in Angstrom (Cordero et al. 2008)
COVALENT_RADIUS = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66}

# ---------- Build the internal coords ------