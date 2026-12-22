"""
Tests for bmatrix_numba.b_matrix.

The physics of the B-matrix (finite differences, invariances, linear bends) is
tested in test_bmatrix_numpy.py. Here the Numba version is compared with the
NumPy version: same formulas, so the matrices must agree to rounding error.

Run with:
python3 -m pytest tests/test_bmatrix_numba.py -v 
"""

import numpy as np
import pytest 

numba = pytest.importorskip("numba")  # skip the whole file if numba is not installed
from numba.core.errors import TypingError

import bmatrix_numba as bm
import bmatrix_numpy as bm_ref
from conftest import IC_WIDTHS, MOLECULES, ic_set

EMPTY2 = np.empty((0, 2), dtype=np.int64)
EMPTY3 = np.empty((0, 3), dtype=np.int64)
EMPTY4 = np.empty((0, 4), dtype=np.int64)

ATOL = 1e-12  # numpy and numba sum the same terms, only rounding may differ

def B_of(module, X, bonds=EMPTY2, angles=EMPTY3, linear_angles=EMPTY3,
         out_of_plane=EMPTY4, dihedrals=EMPTY4):
    """b_matrix of `module` with every coordinate type optional (missing = empty).
    """
    idx = [np.array(a, dtype=np.int64) for a in (bonds, angles, linear_angles, out_of_plane, dihedrals)]
    return module.b_matrix(np.array(X, dtype=float), *idx)


# every (molecule, coordinate type) that exists, e.g. ("h2o2", "dihedrals")
CASES = [(name, kind) for name in MOLECULES for kind in IC_WIDTHS if len(ic_set(name)[kind])]



def test_matches_numpy(molecule):
    """Full B-matrix with all coordinate types of the molecule."""
    B = B_of(bm, molecule.coords, **molecule.ics)
    B_ref = B_of(bm_ref, molecule.coords, **molecule.ics)
    assert B.shape == B_ref.shape
    np.testing.assert_allclose(B, B_ref, rtol=0, atol=ATOL)


@pytest.mark.parametrize("name, kind", CASES, ids=[f"{n}-{k}" for n, k in CASES])
def test_matches_numpy_per_coordinate_type(name, kind):
    """One coordinate type at a time: a failure names the type directly."""
    mol = MOLECULES[name]
    idx = mol.ics[kind]
    B = B_of(bm, mol.coords, **{kind: idx})
    B_ref = B_of(bm_ref, mol.coords, **{kind: idx})
    np.testing.assert_allclose(B, B_ref, rtol=0, atol=ATOL)


def test_matches_numpy_on_distorted_geometry(molecule):
    """Away from the (symmetric) equilibrium geometry, where many terms cancel."""
    rng = np.random.default_rng(seed=42)  # fixed seed: the same geometry every run
    X = molecule.coords + rng.normal(scale=0.05, size=molecule.coords.shape)
    B = B_of(bm, X, **molecule.ics)
    B_ref = B_of(bm_ref, X, **molecule.ics)
    np.testing.assert_allclose(B, B_ref, rtol=0, atol=ATOL)


def test_shape_and_dtype(molecule):
    B = B_of(bm, molecule.coords, **molecule.ics)
    n_ic = sum(len(idx) for idx in molecule.ics.values())
    assert B.shape == (n_ic, 3 * molecule.n_atoms)
    assert B.dtype == np.float64


def test_no_coordinates_gives_empty_matrix(water):
    assert B_of(bm, water.coords).shape == (0, 3 * water.n_atoms)


def test_read_only_arrays_are_accepted(water):
    """conftest gives read-only coords and index arrays."""
    assert not water.coords.flags.writeable
    assert not water.ics["bonds"].flags.writeable
    args = (water.coords, water.ics["bonds"], EMPTY3, EMPTY3, EMPTY4, EMPTY4)
    B = bm.b_matrix(*args)
    np.testing.assert_array_equal(B, B_of(bm, water.coords, bonds=water.ics["bonds"]))


def test_int32_indices_give_same_result(water):
    X = water.coords.copy()
    ics32 = [idx.astype(np.int32) for idx in water.ics.values()]
    np.testing.assert_array_equal(bm.b_matrix(X, *ics32), B_of(bm, X, **water.ics))


def test_python_lists_are_rejected(water):
    """Numba cannot type lists of lists: index arrays must be NumPy arrays."""
    with pytest.raises(TypingError):
        bm.b_matrix(water.coords.copy(), water.ics["bonds"].tolist(), EMPTY3, EMPTY3, EMPTY4, EMPTY4)


def test_wrong_index_dimension_is_rejected(water):
    with pytest.raises(TypingError):
        bm.b_matrix(water.coords.copy(), np.array([1, 0], dtype=np.int64), EMPTY3, EMPTY3, EMPTY4, EMPTY4)