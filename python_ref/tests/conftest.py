""" 
Shared molecules for the different python tests and setup
"""
import sys
from pathlib import Path
import numpy as np
import pytest

# example "import bmatrix_numpy" works inside the tests/ directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

@pytest.fixture
def water():
    return np.array([[0.0, 0.0, 0.0],
                     [0.7493682, 0.0, 0.4424329],
                     [-0.7493682, 0.0, 0.4424329]])


@pytest.fixture
def h2o2():
    # skewed H-O-O-H so the dihedral is well defined
    return np.array([[ 0.0,  0.70, 0.0],
                     [ 0.0, -0.70, 0.0],
                     [ 0.9,  0.90, 0.3],
                     [-0.9, -0.90, 0.4]])

^