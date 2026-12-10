"""Compare the C++ B-matrix against the Python reference implementation (bmatrix.py).

Run from the repo root after building:
    python -m pytest tests -v
"""
from dataclasses import dataclass

import numpy as np
import pytest

import bmatrix as py_bm      # Python reference
import nomodeco_cpp as cpp   # C++ module
from ic_convert import ic_to_indices

ATOL = 1e-10


@dataclass
class Atom:  # minimal stand-in for Nomodeco's atom objects (.symbol, .coordinates)
    symbol: str
    coordinates: np.ndarray


def compare(symbols, coords, bonds=(), angles=(), linear_angles=(), out_of_plane=(), dihedrals=()):
    coords = np.asarray(coords, dtype=float)
    atoms = [Atom(s, c) for s, c in zip(symbols, coords)]
    B_py = py_bm.b_matrix(atoms, list(bonds), list(angles), list(linear_angles),
                          list(out_of_plane), list(dihedrals), idof=0)
    idx = ic_to_indices(symbols, bonds, angles, linear_angles, out_of_plane, dihedrals)
    B_cpp = cpp.b_matrix(coords, **idx)
    assert B_cpp.shape == B_py.shape
    np.testing.assert_allclose(B_cpp, B_py, atol=ATOL, rtol=1e-9)
    return B_cpp


# ---------------------------------------------------------------- molecules
H2O = (["O1", "H2", "H3"],
       [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])

CO2 = (["C1", "O2", "O3"],  # linear along z
       [[0.0, 0.0, 0.0], [0.0, 0.0, 1.16], [0.0, 0.0, -1.16]])

NH3 = (["N1", "H2", "H3", "H4"],
       [[0.0, 0.0, 0.1173], [0.0, 0.9377, -0.2739],
        [0.8121, -0.4689, -0.2739], [-0.8121, -0.4689, -0.2739]])

H2CO = (["C1", "O2", "H3", "H4"],  # planar
        [[0.0, 0.0, -0.53], [0.0, 0.0, 0.68], [0.0, 0.94, -1.11], [0.0, -0.94, -1.11]])

ETHANOL = (["C1", "C2", "O3", "H4", "H5", "H6", "H7", "H8", "H9"],
           [[-1.17, -0.40, 0.00], [0.17, 0.33, 0.00], [1.20, -0.65, 0.00],
            [-1.27, -1.04, 0.88], [-1.27, -1.04, -0.88], [-2.00, 0.31, 0.00],
            [0.26, 0.97, 0.88], [0.26, 0.97, -0.88], [2.04, -0.17, 0.00]])


def test_water_bonds_and_angle():
    compare(*H2O, bonds=[("O1", "H2"), ("O1", "H3")], angles=[("H2", "O1", "H3")])


def test_co2_linear_angles_both_planes():
    compare(*CO2, bonds=[("C1", "O2"), ("C1", "O3")],
            linear_angles=[("O2", "C1", "O3"), ("O2", "C1", "O3")])


def test_ammonia_out_of_plane_pyramidal():
    s = NH3[0]
    oop = [("N1", "H2", "H3", "H4"), ("N1", "H3", "H2", "H4"), ("N1", "H4", "H2", "H3")]
    compare(*NH3, bonds=[("N1", h) for h in s[1:]], angles=[("H2", "N1", "H3")], out_of_plane=oop)


def test_formaldehyde_out_of_plane_planar():
    compare(*H2CO, bonds=[("C1", "O2"), ("C1", "H3"), ("C1", "H4")],
            out_of_plane=[("C1", "O2", "H3", "H4")])


def test_ethanol_all_types():
    compare(*ETHANOL,
            bonds=[("C1", "C2"), ("C2", "O3"), ("C1", "H4"), ("C1", "H5"), ("C1", "H6"),
                   ("C2", "H7"), ("C2", "H8"), ("O3", "H9")],
            angles=[("C1", "C2", "O3"), ("H4", "C1", "C2"), ("H7", "C2", "O3"), ("C2", "O3", "H9")],
            out_of_plane=[("C1", "H4", "H5", "H6")],
            dihedrals=[("H4", "C1", "C2", "O3"), ("C1", "C2", "O3", "H9"), ("H6", "C1", "C2", "H7")])


@pytest.mark.parametrize("seed", range(20))
def test_random_geometries(seed):
    """Random molecules + random ICs: exercises the general (non-planar) branches."""
    rng = np.random.default_rng(seed)
    n = 8
    symbols = [f"X{i}" for i in range(n)]
    coords = rng.normal(scale=1.5, size=(n, 3))
    pick = lambda k, m: [tuple(symbols[j] for j in rng.choice(n, k, replace=False)) for _ in range(m)]
    compare(symbols, coords, bonds=pick(2, 6), angles=pick(3, 6), linear_angles=pick(3, 2),
            out_of_plane=pick(4, 3), dihedrals=pick(4, 5))


# ------------------------------------------------- physical sanity checks
def numerical_jacobian(q, coords, h=1e-6):
    x0 = np.asarray(coords, float).ravel()
    cols = [(q((x0 + h * e).reshape(-1, 3)) - q((x0 - h * e).reshape(-1, 3))) / (2 * h)
            for e in np.eye(x0.size)]
    return np.array(cols).T


def signed_dihedral(x, i, j, k, l):
    b0, b1, b2 = x[j] - x[i], x[k] - x[j], x[l] - x[k]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    m = np.cross(n1, b1 / np.linalg.norm(b1))
    return np.arctan2(m @ n2, n1 @ n2)


def oop_angle(x, center, wag, c, d):
    """Angle of bond center->wag with the plane (center, c, d) (Wilson's theta)."""
    e = lambda a, b: (x[b] - x[a]) / np.linalg.norm(x[b] - x[a])
    n = np.cross(e(center, c), e(center, d))
    return np.arcsin(e(center, wag) @ n / np.linalg.norm(n))


def test_bond_and_angle_rows_match_finite_differences():
    """Independent of the Python code: B rows are dq/dx, check numerically."""
    symbols, coords = H2O
    idx = ic_to_indices(symbols, bonds=[("O1", "H2")], angles=[("H2", "O1", "H3")])
    B = cpp.b_matrix(np.array(coords), **idx)
    q = lambda x: np.array([py_bm.bond_length(x[0], x[1]), py_bm.bond_angle(x[1], x[0], x[2])])
    np.testing.assert_allclose(B, numerical_jacobian(q, coords), atol=1e-7)


@pytest.mark.parametrize("seed", range(10))
def test_wilson_torsion_and_oop_match_finite_differences(seed):
    """The corrected (Wilson) convention gives the true derivatives of the signed
    dihedral angle and of the out-of-plane angle, also for non-planar geometries."""
    rng = np.random.default_rng(100 + seed)
    # Two bonded "centers" 0 and 1 with substituents -> no near-linear angles
    x = np.array([[0, 0, 0], [1.5, 0, 0], [-0.5, 1.0, 0.2], [2.0, 0.3, 1.0], [-0.4, -0.6, 0.9]], float)
    x += rng.normal(scale=0.15, size=x.shape)
    idx = dict(bonds=np.zeros((0, 2), np.int32), angles=np.zeros((0, 3), np.int32),
               linear_angles=np.zeros((0, 3), np.int32),
               out_of_plane=np.array([[0, 2, 1, 4]], np.int32),   # (central, wag, c, d)
               dihedrals=np.array([[2, 0, 1, 3]], np.int32))
    B = cpp.b_matrix(x, **idx, convention=cpp.Convention.wilson)
    q = lambda y: np.array([oop_angle(y, 0, 2, 1, 4), signed_dihedral(y, 2, 0, 1, 3)])
    J = numerical_jacobian(q, x)
    np.testing.assert_allclose(B[0], J[0], atol=1e-6)
    # sign of the dihedral is a convention: Wilson's s-vectors have the opposite sign of atan2
    np.testing.assert_allclose(B[1], -J[1], atol=1e-6)


def test_wilson_rows_are_translation_invariant():
    """Every row of B must sum to zero in x, y and z (moving the molecule changes nothing)."""
    symbols, coords = ETHANOL
    idx = ic_to_indices(symbols, bonds=[("C1", "C2")], angles=[("C1", "C2", "O3")],
                        out_of_plane=[("C1", "H4", "H5", "H6")],
                        dihedrals=[("H4", "C1", "C2", "O3"), ("C1", "C2", "O3", "H9")])
    B = cpp.b_matrix(np.array(coords), **idx, convention=cpp.Convention.wilson)
    np.testing.assert_allclose(B.reshape(B.shape[0], -1, 3).sum(axis=1), 0.0, atol=1e-12)


def test_python_convention_torsion_is_not_translation_invariant():
    """Documents the suspected bug in bmatrix.py: its torsion rows do not sum to zero.
    If this test starts failing, the Python reference was fixed -> update the C++ default."""
    symbols, coords = ETHANOL
    idx = ic_to_indices(symbols, dihedrals=[("H4", "C1", "C2", "O3")])
    B = cpp.b_matrix(np.array(coords), **idx)  # python convention
    assert np.abs(B.reshape(1, -1, 3).sum(axis=1)).max() > 1e-3


# ------------------------------------------------------------ API / batch
def test_batch_equals_single():
    symbols, coords = ETHANOL
    coords = np.array(coords)
    sets = []
    for dih in [("H4", "C1", "C2", "O3"), ("C1", "C2", "O3", "H9")]:
        sets.append(cpp.ICSet(**ic_to_indices(symbols, bonds=[("C1", "C2")],
                                              angles=[("C1", "C2", "O3")], dihedrals=[dih])))
    batch = cpp.b_matrix_batch(coords, sets * 50)
    assert len(batch) == 100
    for k, B in enumerate(batch):
        np.testing.assert_array_equal(B, cpp.b_matrix_set(coords, sets[k % 2]))


def test_invalid_index_raises():
    with pytest.raises(IndexError):
        cpp.b_matrix(np.zeros((2, 3)), np.array([[0, 5]], dtype=np.int32),
                     np.zeros((0, 3), np.int32), np.zeros((0, 3), np.int32),
                     np.zeros((0, 4), np.int32), np.zeros((0, 4), np.int32))
