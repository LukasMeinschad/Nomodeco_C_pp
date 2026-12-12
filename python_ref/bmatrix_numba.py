"""
B-Matrix Construction -- compiled with Numba

Same formulas and interface as bmatrix_numpy.py and the C++ module. The structure
is close to the C++ code: an explicit loop over every coordinate with small helper
functions, compiled to machine code by Numba.

The first call compiles the code (~1-2 s). With cache=True the compiled code is
stored on disk (__pycache__), so later program runs skip that step.

How to interface:

    B = b_matrix(coords, bonds, angles, linear_angles, out_of_plane, dihedrals)
        coords          (n_atoms, 3) float64 array
        bonds           (n, 2) int64 array  (i, j)
        angles          (n, 3) int64 array  (i, center, k)
        linear_angles   (n, 3) int64 array  (i, center, k), even rows: first plane, odd rows: second plane
        out_of_plane    (n, 4) int64 array  (center, wag, c, d)
        dihedrals       (n, 4) int64 array  (i, j, k, l)

    All arguments must be NumPy arrays (Numba cannot type Python lists of tuples
    or an empty list). A missing coordinate type is an empty array of the right
    width, e.g. np.empty((0, 3), dtype=np.int64).
"""
import numpy as np
from numba import njit

# --------------------- Helpers on single 3-vectors --------------------- #


@njit(cache=True, inline="always")
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, inline="always")
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


@njit(cache=True, inline="always")
def _norm(a):
    return np.sqrt(_dot(a, a))


@njit(cache=True, inline="always")
def _unit(v):
    """Unit vector and length of v."""
    r = _norm(v)
    return v / r, r


@njit(cache=True, inline="always")
def _cos_angle(e1, e2):
    """Cosine of the angle between two unit vectors, clipped to [-1, 1]."""
    return min(1.0, max(-1.0, _dot(e1, e2)))


@njit(cache=True, inline="always")
def _sin_from_cos(c):
    """Sine of an angle in [0, pi] given its cosine."""
    return np.sqrt(max(0.0, 1.0 - c * c))


@njit(cache=True, inline="always")
def _put(B, row, atom, v):
    """B[row, 3*atom : 3*atom + 3] = v"""
    B[row, 3 * atom] = v[0]
    B[row, 3 * atom + 1] = v[1]
    B[row, 3 * atom + 2] = v[2]


# --------------------- B-Matrix Entries --------------------- #
# Names as in original/bmatrix.py (A = central atom). Every function takes
# positions as 3-vectors and returns the derivatives as 3-vectors.


@njit(cache=True)
def angle_entries(A, B, C):
    """Angle C <- A -> B. Returns the derivatives for atoms A, B, C."""
    e_ab, r_ab = _unit(B - A)
    e_ac, r_ac = _unit(C - A)
    c = _cos_angle(e_ab, e_ac)
    s = _sin_from_cos(c)
    d_b = (e_ab * c - e_ac) / (r_ab * s)
    d_c = (e_ac * c - e_ab) / (r_ac * s)
    return -(d_b + d_c), d_b, d_c


@njit(cache=True)
def linear_angle_entries(A, B, C, second_plane):
    """Linear angle C <- A -> B. second_plane selects the second bending direction."""
    e_ab, r_ab = _unit(B - A)
    r_ac = _norm(C - A)
    # Rotation about the y-axis by +90 degrees: (x, y, z) -> (z, y, -x)
    u = np.array([e_ab[2], e_ab[1], -e_ab[0]])
    direction = _cross(e_ab, u) if second_plane else u
    d_b = -direction / r_ab
    d_c = -direction / r_ac
    return -(d_b + d_c), d_b, d_c


@njit(cache=True)
def torsion_entries(A, B, C, D):
    """Torsion B - A - C - D (A, C central). Returns the derivatives for A, B, C, D."""
    e_ba, r_ab = _unit(A - B)  # B -> A
    e_ac, r_ac = _unit(C - A)  # A -> C
    e_dc, r_cd = _unit(C - D)  # D -> C
    e_ca = -e_ac
    cos_a = _cos_angle(-e_ba, e_ac)  # angle B-A-C
    cos_c = _cos_angle(e_ca, -e_dc)  # angle A-C-D
    sin2_a = 1.0 - cos_a * cos_a
    sin2_c = 1.0 - cos_c * cos_c
    x_a = _cross(e_ba, e_ac)  # normal of plane B-A-C
    x_c = _cross(e_dc, e_ca)  # normal of plane A-C-D

    d_b = -x_a / (r_ab * sin2_a)
    d_d = -x_c / (r_cd * sin2_c)
    d_a = x_a / (r_ab * sin2_a) - cos_a / (r_ac * sin2_a) * x_a - cos_c / (r_ac * sin2_c) * x_c
    d_c = x_c / (r_cd * sin2_c) - cos_c / (r_ac * sin2_c) * x_c - cos_a / (r_ac * sin2_a) * x_a
    return d_a, d_b, d_c, d_d


@njit(cache=True)
def out_of_plane_entries(A, B, C, D):
    """Out-of-plane: B, C, D bound to A; B is the wagging atom. Returns derivatives for A, B, C, D."""
    e_ab, r_ab = _unit(B - A)
    e_ac, r_ac = _unit(C - A)
    e_ad, r_ad = _unit(D - A)
    cos_b = _cos_angle(e_ac, e_ad)  # angle C-A-D
    cos_c = _cos_angle(e_ab, e_ad)  # angle B-A-D
    cos_d = _cos_angle(e_ab, e_ac)  # angle B-A-C
    sin_b, sin_c, sin_d = _sin_from_cos(cos_b), _sin_from_cos(cos_c), _sin_from_cos(cos_d)

    n = _cross(e_ac, e_ad) / sin_b  # unit normal of plane C-A-D
    theta = np.arcsin(min(1.0, max(0.0, _dot(e_ab, n))))  # clipped to [0, 1] as in the original

    if abs(theta) <= 1e-8:  # same as np.isclose(theta, 0) in the NumPy version
        d_b = n / r_ab
        d_c = n * (sin_c / sin_b) / r_ac
        d_d = n * (sin_d / sin_b) / r_ad
    else:
        cos_t = np.cos(theta)
        d_b = (n / cos_t - np.tan(theta) * e_ab) / r_ab
        d_c = n * ((cos_b * cos_c - cos_d) / (cos_t * sin_b * sin_b)) / r_ac
        d_d = n * ((cos_b * cos_d - cos_c) / (cos_t * sin_b * sin_b)) / r_ad
    return -(d_b + d_c + d_d), d_b, d_c, d_d


# --------------------- Assembly of the B-Matrix --------------------- #


@njit(cache=True)
def b_matrix(coords, bonds, angles, linear_angles, out_of_plane, dihedrals):
    """
    Wilson B-matrix of shape (n_internal, 3 * n_atoms).

    Rows are ordered: bonds, angles, linear angles, out-of-plane, dihedrals.
    See the module docstring for the shapes of the arguments.
    """
    X = coords
    n_ic = (bonds.shape[0] + angles.shape[0] + linear_angles.shape[0]
            + out_of_plane.shape[0] + dihedrals.shape[0])
    B = np.zeros((n_ic, 3 * X.shape[0]))
    row = 0

    # Bonds (i, j)
    for k in range(bonds.shape[0]):
        i, j = bonds[k, 0], bonds[k, 1]
        e, _ = _unit(X[j] - X[i])
        _put(B, row, i, -e)
        _put(B, row, j, e)
        row += 1

    # Angles (t0, t1, t2): A = t1, B = t0, C = t2
    for k in range(angles.shape[0]):
        t0, t1, t2 = angles[k, 0], angles[k, 1], angles[k, 2]
        d_a, d_b, d_c = angle_entries(X[t1], X[t0], X[t2])
        _put(B, row, t0, d_b)
        _put(B, row, t1, d_a)
        _put(B, row, t2, d_c)
        row += 1

    # Linear angles (t0, t1, t2): even row -> first plane, odd row -> second plane
    for k in range(linear_angles.shape[0]):
        t0, t1, t2 = linear_angles[k, 0], linear_angles[k, 1], linear_angles[k, 2]
        d_a, d_b, d_c = linear_angle_entries(X[t1], X[t0], X[t2], k % 2 == 1)
        _put(B, row, t0, d_b)
        _put(B, row, t1, d_a)
        _put(B, row, t2, d_c)
        row += 1

    # Out-of-plane (t0, t1, t2, t3): A = t1, B = t0, C = t2, D = t3 (as in the original)
    for k in range(out_of_plane.shape[0]):
        t0, t1, t2, t3 = out_of_plane[k, 0], out_of_plane[k, 1], out_of_plane[k, 2], out_of_plane[k, 3]
        d_a, d_b, d_c, d_d = out_of_plane_entries(X[t1], X[t0], X[t2], X[t3])
        _put(B, row, t0, d_a)
        _put(B, row, t1, d_b)
        _put(B, row, t2, d_c)
        _put(B, row, t3, d_d)
        row += 1

    # Dihedrals (t0, t1, t2, t3): A = t1, B = t0, C = t2, D = t3
    for k in range(dihedrals.shape[0]):
        t0, t1, t2, t3 = dihedrals[k, 0], dihedrals[k, 1], dihedrals[k, 2], dihedrals[k, 3]
        d_a, d_b, d_c, d_d = torsion_entries(X[t1], X[t0], X[t2], X[t3])
        _put(B, row, t0, d_b)
        _put(B, row, t1, d_a)
        _put(B, row, t2, d_c)
        _put(B, row, t3, d_d)
        row += 1

    return B
