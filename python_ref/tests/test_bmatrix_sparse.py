"""
Tests for bmatrix_sparse.b_matrix_sparse and bmatrix_sparse.sparsity.

The physics of the B-matrix (finite differences, invariances, linear bends) is
tested in test_bmatrix_numpy.py. Here the sparse version is compared with the
dense NumPy version: the per-coordinate formulas are the same functions, so the
matrices must agree to rounding error. On top of that: the CSR structure
(which entries are stored) and the numbers of sparsity().
"""
import numpy as np
import pytest
import scipy.sparse as sp

import bmatrix_numpy as bm_dense
from bmatrix_sparse import b_matrix_sparse, sparsity
from conftest import IC_WIDTHS, MOLECULES, ic_set

EMPTY2 = np.empty((0, 2), dtype=np.int64)
EMPTY3 = np.empty((0, 3), dtype=np.int64)
EMPTY4 = np.empty((0, 4), dtype=np.int64)

ATOL = 1e-14  # same formulas as the dense version, only rounding may differ


def B_sparse(X, bonds=EMPTY2, angles=EMPTY3, linear_angles=EMPTY3,
             out_of_plane=EMPTY4, dihedrals=EMPTY4):
    """b_matrix_sparse with every coordinate type optional (missing = empty)."""
    return b_matrix_sparse(X, bonds, angles, linear_angles, out_of_plane, dihedrals)


def B_dense(X, bonds=EMPTY2, angles=EMPTY3, linear_angles=EMPTY3,
            out_of_plane=EMPTY4, dihedrals=EMPTY4):
    """Dense reference bmatrix_numpy.b_matrix, same arguments."""
    return bm_dense.b_matrix(X, bonds, angles, linear_angles, out_of_plane, dihedrals)


def stored_per_row(ics):
    """Expected stored entries of every row: 3 per atom (x, y, z) -> 6, 9 or 12."""
    return np.concatenate([np.full(len(idx), 3 * IC_WIDTHS[kind]) for kind, idx in ics.items()])


# every (molecule, coordinate type) that exists, e.g. ("h2o2", "dihedrals")
CASES = [(name, kind) for name in MOLECULES for kind in IC_WIDTHS if len(ic_set(name)[kind])]


# --------------------- 1. Same values as the dense version --------------------- #

def test_matches_dense(molecule):
    """Full B-matrix with all coordinate types of the molecule."""
    S = B_sparse(molecule.coords, **molecule.ics)
    D = B_dense(molecule.coords, **molecule.ics)
    assert S.shape == D.shape
    np.testing.assert_allclose(S.toarray(), D, rtol=0, atol=ATOL)


@pytest.mark.parametrize("name, kind", CASES, ids=[f"{n}-{k}" for n, k in CASES])
def test_matches_dense_per_coordinate_type(name, kind):
    """One coordinate type at a time: a failure names the type directly."""
    mol = MOLECULES[name]
    idx = mol.ics[kind]
    S = B_sparse(mol.coords, **{kind: idx})
    D = B_dense(mol.coords, **{kind: idx})
    np.testing.assert_allclose(S.toarray(), D, rtol=0, atol=ATOL)


def test_matches_dense_on_distorted_geometry(molecule):
    """Away from the (symmetric) equilibrium geometry, where many terms cancel."""
    rng = np.random.default_rng(seed=42)  # fixed seed: the same geometry every run
    X = molecule.coords + rng.normal(scale=0.05, size=molecule.coords.shape)
    np.testing.assert_allclose(B_sparse(X, **molecule.ics).toarray(),
                               B_dense(X, **molecule.ics), rtol=0, atol=ATOL)


# --------------------- 2. CSR structure --------------------- #

def test_is_csr_float64(molecule):
    S = B_sparse(molecule.coords, **molecule.ics)
    assert sp.issparse(S) and S.format == "csr"
    assert S.dtype == np.float64
    n_ic = sum(len(idx) for idx in molecule.ics.values())
    assert S.shape == (n_ic, 3 * molecule.n_atoms)


def test_canonical_format(molecule):
    """Columns sorted within every row and no duplicate entries (like Eigen)."""
    S = B_sparse(molecule.coords, **molecule.ics)
    assert S.has_sorted_indices
    assert S.has_canonical_format


def test_stored_entries_per_row(molecule):
    """bond 6, angle / linear angle 9, out-of-plane / dihedral 12 stored entries."""
    S = B_sparse(molecule.coords, **molecule.ics)
    np.testing.assert_array_equal(np.diff(S.indptr), stored_per_row(molecule.ics))
    assert S.nnz == stored_per_row(molecule.ics).sum()


def test_stored_columns_are_the_atoms_of_the_row(molecule):
    """Row of a coordinate (a, b, ...) stores exactly the x, y, z columns of a, b, ..."""
    S = B_sparse(molecule.coords, **molecule.ics)
    atoms_per_row = [row for idx in molecule.ics.values() for row in idx]
    for r, atoms in enumerate(atoms_per_row):
        expected = np.sort((3 * np.asarray(atoms)[:, None] + np.arange(3)).ravel())
        np.testing.assert_array_equal(S.indices[S.indptr[r]:S.indptr[r + 1]], expected,
                                      err_msg=f"row {r}, atoms {tuple(atoms)}")


def test_no_coordinates_gives_empty_matrix(water):
    S = B_sparse(water.coords)
    assert sp.issparse(S)
    assert S.shape == (0, 3 * water.n_atoms)
    assert S.nnz == 0


# --------------------- 3. Input --------------------- #

def test_python_lists_are_accepted(water):
    ics = water.ics
    S_list = b_matrix_sparse(water.coords.tolist(), ics["bonds"].tolist(),
                             ics["angles"].tolist(), [], [], [])
    S_arr = B_sparse(water.coords, bonds=ics["bonds"], angles=ics["angles"])
    np.testing.assert_array_equal(S_list.toarray(), S_arr.toarray())


@pytest.mark.parametrize("bad_bonds", [[[0, 1, 2]], [0, 1], [[[0, 1]]]])
def test_wrong_index_shape_raises(water, bad_bonds):
    with pytest.raises(ValueError):
        B_sparse(water.coords, bonds=bad_bonds)


# --------------------- 4. sparsity() --------------------- #

def test_sparsity_of_sparse_matrix(molecule):
    S = B_sparse(molecule.coords, **molecule.ics)
    info = sparsity(S)
    rows, cols = S.shape
    assert (info["rows"], info["cols"]) == (rows, cols)
    assert info["nnz_stored"] == S.nnz
    assert info["nnz_numeric"] == np.count_nonzero(S.data)
    assert info["density_stored"] == pytest.approx(S.nnz / (rows * cols))
    assert info["dense_bytes"] == rows * cols * 8
    assert info["sparse_bytes"] == S.data.nbytes + S.indices.nbytes + S.indptr.nbytes


def test_sparsity_same_numerical_nonzeros_for_dense_and_sparse(molecule):
    S = B_sparse(molecule.coords, **molecule.ics)
    D = B_dense(molecule.coords, **molecule.ics)
    assert sparsity(D)["nnz_numeric"] == sparsity(S)["nnz_numeric"]
    assert sparsity(D)["density_numeric"] == pytest.approx(sparsity(S)["density_numeric"])


def test_sparsity_counts_stored_zeros_separately(water):
    """Water lies in the yz-plane: all x-derivatives are exactly 0. They are stored
    (structural non-zeros) but not numerical non-zeros."""
    S = B_sparse(water.coords, **water.ics)
    info = sparsity(S)
    assert info["nnz_stored"] == S.nnz
    assert info["nnz_numeric"] < info["nnz_stored"]


def test_sparsity_tolerance(water):
    S = B_sparse(water.coords, **water.ics)
    assert sparsity(S, tol=np.abs(S.data).max())["nnz_numeric"] == 0


def test_sparsity_of_empty_matrix(water):
    """No division by zero for a matrix without rows."""
    info = sparsity(B_sparse(water.coords))
    assert info["nnz_stored"] == 0
    assert info["density_stored"] == 0.0 and info["density_numeric"] == 0.0


def test_sparse_needs_less_memory_for_hexane():
    """The point of the sparse version: already at 20 atoms CSR is much smaller."""
    mol = MOLECULES["hexane"]
    info = sparsity(B_sparse(mol.coords, **mol.ics))
    assert info["sparse_bytes"] < info["dense_bytes"] / 2
