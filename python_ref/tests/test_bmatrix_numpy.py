"""
Tests for bmatrix_numpy.b_matrix on the IC sets of the C++ generator
(test_molecules/ic_sets/*.json).

Types of checks:
  0. input data  - the IC set files belong to the geometries in conftest.py
  1. interface   - shapes, empty input, bad input, row order
  2. derivatives - every analytic B-row equals the finite-difference gradient
                   of the value of its internal coordinate
  3. invariance  - rows do not change under translation / rotation of the molecule

Run by doing

python3 -m pytest tests/test_bmatrix_numpy.py -v 
"""
import numpy as np
import pytest

import bmatrix_numpy as bm
from conftest import MOLECULES, ic_set, load_ic_json

EMPTY2 = np.empty((0, 2), dtype=np.int64)
EMPTY3 = np.empty((0, 3), dtype=np.int64)
EMPTY4 = np.empty((0, 4), dtype=np.int64)

def B_of(X, bonds=EMPTY2, angles=EMPTY3, linear_angles=EMPTY3,
         out_of_plane=EMPTY4, dihedrals=EMPTY4):
    """b_matrix with every coordinate type optional (missing = empty)."""
    return bm.b_matrix(X, bonds, angles, linear_angles, out_of_plane, dihedrals)

def without_linear(ics):
    """Linear bends use fixed directions in space -> not rotation invariant."""
    return {**ics, "linear_angles": EMPTY3}

# --- Value function of the internal coordinates 
# Used for FD later on

def bond_length(X, i, j):
    return np.linalg.norm(X[j] - X[i])


def bond_angle(X, i, c, k):
    u, v = X[i] - X[c], X[k] - X[c]
    return np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))


def out_of_plane(X, c, wag, a, b):
    """Angle between the bond c->wag and the plane (a, c, b)."""
    unit = lambda v: v / np.linalg.norm(v)
    e_w = unit(X[wag] - X[c])
    n = np.cross(unit(X[a] - X[c]), unit(X[b] - X[c]))
    return np.arcsin(np.clip(np.dot(e_w, n) / np.linalg.norm(n), -1, 1))


def dihedral(X, i, j, k, l):
    """Signed dihedral of the chain i-j-k-l in (-pi, pi]."""
    b0, b1, b2 = X[j] - X[i], X[k] - X[j], X[l] - X[k]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    return np.arctan2(np.linalg.norm(b1) * np.dot(b0, n2), np.dot(n1, n2))


VALUE = {"bonds": bond_length, "angles": bond_angle,
         "out_of_plane": out_of_plane, "dihedrals": dihedral}

def numerical_gradient(f, X, h=1e-6, periodic=False):
    """Central finite differences of a scalar f(X) w.r.t. all 3N coordinates."""
    X = np.array(X, dtype=float)  # writable copy (conftest coords are read-only)
    flat = X.reshape(-1)          # view: changing flat changes X
    g = np.zeros(X.size)
    for n in range(X.size):
        old = flat[n]
        flat[n] = old + h
        fp = f(X)
        flat[n] = old - h
        fm = f(X)
        flat[n] = old
        d = fp - fm
        if periodic:  # dihedrals jump by 2 pi at +-pi
            d = np.remainder(d + np.pi, 2 * np.pi) - np.pi
        g[n] = d / (2 * h)
    return g


# every (molecule, coordinate type) that exists, e.g. ("h2o2", "dihedrals")
FD_CASES = [(name, kind) for name in MOLECULES for kind in VALUE if len(ic_set(name)[kind])]


# --------------- O. Test the input data -------------------------

def test_ic_set_belongs_to_geometry(molecule):
    """The JSON was generated from the same geometry as in conftest.py."""
    data = load_ic_json(molecule.name)
    assert tuple(data["symbols"]) == molecule.symbols
    np.testing.assert_allclose(data["coords"], molecule.coords, atol=1e-9)


def test_indices_are_valid_atoms(molecule):
    for kind, idx in molecule.ics.items():
        assert np.all((idx >= 0) & (idx < molecule.n_atoms)), kind


# --------------- 1. Interface -------------------------

def test_shape(molecule):
    B = B_of(molecule.coords, **molecule.ics)
    n_ic = sum(len(idx) for idx in molecule.ics.values())
    assert B.shape == (n_ic, 3 * molecule.n_atoms)


def test_no_coordinates_gives_empty_matrix(water):
    assert B_of(water.coords).shape == (0, 3 * water.n_atoms)


def test_python_lists_are_accepted(water):
    ics = water.ics
    B_list = bm.b_matrix(water.coords.tolist(), ics["bonds"].tolist(), ics["angles"].tolist(),
                         [], [], [])
    B_arr = B_of(water.coords, bonds=ics["bonds"], angles=ics["angles"])
    np.testing.assert_array_equal(B_list, B_arr)


@pytest.mark.parametrize("bad_bonds", [[[0, 1, 2]], [0, 1], [[[0, 1]]]])
def test_wrong_index_shape_raises(water, bad_bonds):
    with pytest.raises(ValueError):
        B_of(water.coords, bonds=bad_bonds)


def test_row_order(molecule):
    """Rows: bonds, angles, linear angles, out-of-plane, dihedrals."""
    X = molecule.coords
    B = B_of(X, **molecule.ics)
    blocks = [B_of(X, **{kind: idx}) for kind, idx in molecule.ics.items()]
    np.testing.assert_array_equal(B, np.vstack(blocks))


def test_rows_only_touch_their_atoms(molecule):
    """A row is zero except in the columns of the atoms of its coordinate."""
    B = B_of(molecule.coords, **molecule.ics)
    atoms_per_row = [row for idx in molecule.ics.values() for row in idx]
    for row, atoms in zip(B, atoms_per_row):
        others = np.ones(molecule.n_atoms, dtype=bool)
        others[atoms] = False
        assert np.all(row.reshape(-1, 3)[others] == 0.0)


# --------------- 2. Derivatives vs Finite differences -------------------------

@pytest.mark.parametrize("name, kind", FD_CASES, ids=[f"{n}-{k}" for n, k in FD_CASES])
def test_rows_match_finite_differences(name, kind):
    mol = MOLECULES[name]
    idx = mol.ics[kind]
    B = B_of(mol.coords, **{kind: idx})
    for row, atoms in zip(B, idx):
        num = numerical_gradient(lambda X: VALUE[kind](X, *atoms), mol.coords,
                                 periodic=(kind == "dihedrals"))
        np.testing.assert_allclose(row, num, atol=1e-6, err_msg=f"{kind} {tuple(atoms)}")


def test_bond_rows_are_unit_vectors(molecule):
    bonds = molecule.ics["bonds"]
    B = B_of(molecule.coords, bonds=bonds).reshape(len(bonds), -1, 3)
    for row, (i, j) in zip(B, bonds):
        assert np.linalg.norm(row[j]) == pytest.approx(1.0)
        np.testing.assert_allclose(row[i], -row[j])


# --------------- 3. Invariance -------------------------

def test_translation_invariance(molecule):
    """Moving all atoms by the same vector changes no coordinate:
    for every row the derivatives summed over all atoms are zero."""
    B = B_of(molecule.coords, **molecule.ics)
    np.testing.assert_allclose(B.reshape(len(B), -1, 3).sum(axis=1), 0.0, atol=1e-10)


def test_rotation_invariance(molecule):
    """Rotating the molecule changes no coordinate:
    sum over atoms of r_a x dq/dr_a = 0 for every row."""
    X = molecule.coords
    B = B_of(X, **without_linear(molecule.ics))
    torque = np.cross(X[None], B.reshape(len(B), -1, 3)).sum(axis=1)
    np.testing.assert_allclose(torque, 0.0, atol=1e-10)


def test_rotated_molecule_gives_rotated_rows(molecule):
    """B(X R^T) = B(X) R^T: the rows turn together with the molecule."""
    a, b, c = 0.3, -1.1, 2.0
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    R = Rz @ Ry @ Rx
    ics = without_linear(molecule.ics)
    B = B_of(molecule.coords, **ics).reshape(-1, molecule.n_atoms, 3)
    B_rot = B_of(molecule.coords @ R.T, **ics).reshape(-1, molecule.n_atoms, 3)
    np.testing.assert_allclose(B_rot, B @ R.T, atol=1e-10)


# --------------------- Linear molecules --------------------- #

@pytest.mark.parametrize("name", [n for n in MOLECULES if len(ic_set(n)["linear_angles"])])
def test_linear_angle_rows(name):
    """Each linear bend comes as a pair (first plane, second plane): both directions
    are perpendicular to the bond axis and to each other."""
    mol = MOLECULES[name]
    lin = mol.ics["linear_angles"]
    assert len(lin) % 2 == 0
    B = B_of(mol.coords, linear_angles=lin).reshape(len(lin), mol.n_atoms, 3)
    for k in range(0, len(lin), 2):
        i, _, j = lin[k]  # (end, centre, end)
        axis = mol.coords[j] - mol.coords[i]
        axis /= np.linalg.norm(axis)
        first, second = B[k], B[k + 1]
        np.testing.assert_allclose(first @ axis, 0.0, atol=1e-12)
        np.testing.assert_allclose(second @ axis, 0.0, atol=1e-12)
        assert np.dot(first[i], second[i]) == pytest.approx(0.0, abs=1e-12)
        assert np.linalg.norm(first[i]) > 0 and np.linalg.norm(second[i]) > 0
