"""
B-Matrix Construction -- vectorized with NumPy

Same formulas as in the original B-Matrix construction (original/bmatrix.py), but:

    + atoms are given as integer indices (same interface as the C++ module)
    + every coordinate type is computed for all coordinates at once with array operations
    + every quantity (bond length, angle, ...) is computed only once

How to interface:

    B = b_matrix(coords, bonds, angles, linear_angles, out_of_plane, dihedrals)
        coords          (n_atoms, 3) float
        bonds           (n, 2) int  (i, j)
        angles          (n, 3) int  (i, center, k)
        linear_angles   (n, 3) int  (i, center, k), even rows: first plane, odd rows: second plane
        out_of_plane    (n, 4) int  (center, wag, c, d)
        dihedrals       (n, 4) int  (i, j, k, l)
"""
import numpy as np

# --------------------- Helper Functions --------------------- #
# All helpers work on (n, 3) arrays, i.e. n vectors at once.


def _norm(v: np.ndarray) -> np.ndarray:
    """Row-wise length of the vectors -> shape (n,)."""
    return np.linalg.norm(v, axis=1)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise dot product -> shape (n,)."""
    return np.einsum("ij,ij->i", a, b)


def _unit(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise unit vectors (n, 3) and their lengths (n,)."""
    r = _norm(v)
    return v / r[:, None], r


def _cos_angle(e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Cosine of the angle between unit vectors, clipped to [-1, 1]."""
    return np.clip(_dot(e1, e2), -1.0, 1.0)


def _sin_from_cos(c: np.ndarray) -> np.ndarray:
    """Sine of an angle in [0, pi] given its cosine."""
    return np.sqrt(np.maximum(0.0, 1.0 - c**2))


def _put(B: np.ndarray, rows: np.ndarray, atoms: np.ndarray, values: np.ndarray) -> None:
    """B[rows[k], 3*atoms[k] : 3*atoms[k] + 3] = values[k] for all k at once."""
    B[rows[:, None], 3 * atoms[:, None] + np.arange(3)] = values


# --------------------- B-Matrix Entries --------------------- #
# Names as in original/bmatrix.py (A = central atom). Every function takes
# (n, 3) arrays of positions and returns (n, 3) arrays of derivatives.


def angle_entries(
    A: np.ndarray, B: np.ndarray, C: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angle C <- A -> B. Returns the derivatives for atoms A, B, C."""
    e_ab, r_ab = _unit(B - A)
    e_ac, r_ac = _unit(C - A)
    c = _cos_angle(e_ab, e_ac)[:, None]
    s = _sin_from_cos(c)
    d_b = (e_ab * c - e_ac) / (r_ab[:, None] * s)
    d_c = (e_ac * c - e_ab) / (r_ac[:, None] * s)
    return -(d_b + d_c), d_b, d_c


def linear_angle_entries(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, second_plane: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear angle C <- A -> B. second_plane is a boolean array of shape (n,)."""
    e_ab, r_ab = _unit(B - A)
    r_ac = _norm(C - A)
    # Rotation about the y-axis by +90 degrees: (x, y, z) -> (z, y, -x)
    u = np.stack([e_ab[:, 2], e_ab[:, 1], -e_ab[:, 0]], axis=1)
    direction = np.where(second_plane[:, None], np.cross(e_ab, u), u)
    d_b = -direction / r_ab[:, None]
    d_c = -direction / r_ac[:, None]
    return -(d_b + d_c), d_b, d_c


def torsion_entries(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Torsion B - A - C - D (A, C central). Returns the derivatives for A, B, C, D."""
    e_ba, r_ab = _unit(A - B)  # B -> A
    e_ac, r_ac = _unit(C - A)  # A -> C
    e_dc, r_cd = _unit(C - D)  # D -> C
    e_ca = -e_ac
    cos_a = _cos_angle(-e_ba, e_ac)  # angle B-A-C
    cos_c = _cos_angle(e_ca, -e_dc)  # angle A-C-D
    sin2_a = (1.0 - cos_a**2)[:, None]
    sin2_c = (1.0 - cos_c**2)[:, None]
    x_a = np.cross(e_ba, e_ac)  # normal of plane B-A-C
    x_c = np.cross(e_dc, e_ca)  # normal of plane A-C-D
    r_ab, r_ac, r_cd = r_ab[:, None], r_ac[:, None], r_cd[:, None]
    cos_a, cos_c = cos_a[:, None], cos_c[:, None]

    d_b = -x_a / (r_ab * sin2_a)
    d_d = -x_c / (r_cd * sin2_c)
    d_a = x_a / (r_ab * sin2_a) - cos_a / (r_ac * sin2_a) * x_a - cos_c / (r_ac * sin2_c) * x_c
    d_c = x_c / (r_cd * sin2_c) - cos_c / (r_ac * sin2_c) * x_c - cos_a / (r_ac * sin2_a) * x_a
    return d_a, d_b, d_c, d_d


def out_of_plane_entries(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-plane: B, C, D bound to A; B is the wagging atom. Returns derivatives for A, B, C, D."""
    e_ab, r_ab = _unit(B - A)
    e_ac, r_ac = _unit(C - A)
    e_ad, r_ad = _unit(D - A)
    cos_b = _cos_angle(e_ac, e_ad)  # angle C-A-D
    cos_c = _cos_angle(e_ab, e_ad)  # angle B-A-D
    cos_d = _cos_angle(e_ab, e_ac)  # angle B-A-C
    sin_b, sin_c, sin_d = _sin_from_cos(cos_b), _sin_from_cos(cos_c), _sin_from_cos(cos_d)

    n = np.cross(e_ac, e_ad) / sin_b[:, None]  # unit normal of plane C-A-D
    theta = np.arcsin(np.clip(_dot(e_ab, n), 0.0, 1.0))  # clipped to [0, 1] as in the original
    planar = np.isclose(theta, 0)[:, None]
    cos_t, tan_t = np.cos(theta)[:, None], np.tan(theta)[:, None]
    sin2_b = (sin_b**2)[:, None]

    d_b = np.where(planar, n, n / cos_t - tan_t * e_ab) / r_ab[:, None]
    d_c = n * np.where(
        planar, (sin_c / sin_b)[:, None], (cos_b * cos_c - cos_d)[:, None] / (cos_t * sin2_b)
    ) / r_ac[:, None]
    d_d = n * np.where(
        planar, (sin_d / sin_b)[:, None], (cos_b * cos_d - cos_c)[:, None] / (cos_t * sin2_b)
    ) / r_ad[:, None]
    return -(d_b + d_c + d_d), d_b, d_c, d_d


# --------------------- Assembly of the B-Matrix --------------------- #


def _as_idx(a, width: int) -> np.ndarray:
    """Convert an index list to an (n, width) int64 array; empty input gives (0, width)."""
    idx = np.asarray(a, dtype=np.int64)
    if idx.size == 0:
        return idx.reshape(0, width)
    if idx.ndim != 2 or idx.shape[1] != width:
        raise ValueError(f"expected index array of shape (n, {width}), got {idx.shape}")
    return idx


def b_matrix(coords, bonds, angles, linear_angles, out_of_plane, dihedrals) -> np.ndarray:
    """
    Wilson B-matrix of shape (n_internal, 3 * n_atoms).

    Rows are ordered: bonds, angles, linear angles, out-of-plane, dihedrals.
    See the module docstring for the shapes of the arguments.
    """
    X = np.asarray(coords, dtype=float)
    bonds, angles = _as_idx(bonds, 2), _as_idx(angles, 3)
    linear_angles = _as_idx(linear_angles, 3)
    out_of_plane, dihedrals = _as_idx(out_of_plane, 4), _as_idx(dihedrals, 4)

    blocks = [bonds, angles, linear_angles, out_of_plane, dihedrals]
    n_ic = sum(len(b) for b in blocks)
    B = np.zeros((n_ic, 3 * len(X)))
    offsets = np.cumsum([0] + [len(b) for b in blocks])  # first row of each block

    # Bonds (i, j)
    if len(bonds):
        rows = offsets[0] + np.arange(len(bonds))
        i, j = bonds.T
        e, _ = _unit(X[j] - X[i])
        _put(B, rows, i, -e)
        _put(B, rows, j, e)

    # Angles (t0, t1, t2): A = t1, B = t0, C = t2
    if len(angles):
        rows = offsets[1] + np.arange(len(angles))
        t0, t1, t2 = angles.T
        d_a, d_b, d_c = angle_entries(X[t1], X[t0], X[t2])
        _put(B, rows, t0, d_b)
        _put(B, rows, t1, d_a)
        _put(B, rows, t2, d_c)

    # Linear angles (t0, t1, t2): even row -> first plane, odd row -> second plane
    if len(linear_angles):
        k = np.arange(len(linear_angles))
        rows = offsets[2] + k
        t0, t1, t2 = linear_angles.T
        d_a, d_b, d_c = linear_angle_entries(X[t1], X[t0], X[t2], k % 2 == 1)
        _put(B, rows, t0, d_b)
        _put(B, rows, t1, d_a)
        _put(B, rows, t2, d_c)

    # Out-of-plane (t0, t1, t2, t3): A = t1, B = t0, C = t2, D = t3 (as in the original)
    if len(out_of_plane):
        rows = offsets[3] + np.arange(len(out_of_plane))
        t0, t1, t2, t3 = out_of_plane.T
        d_a, d_b, d_c, d_d = out_of_plane_entries(X[t1], X[t0], X[t2], X[t3])
        _put(B, rows, t0, d_a)
        _put(B, rows, t1, d_b)
        _put(B, rows, t2, d_c)
        _put(B, rows, t3, d_d)

    # Dihedrals (t0, t1, t2, t3): A = t1, B = t0, C = t2, D = t3
    if len(dihedrals):
        rows = offsets[4] + np.arange(len(dihedrals))
        t0, t1, t2, t3 = dihedrals.T
        d_a, d_b, d_c, d_d = torsion_entries(X[t1], X[t0], X[t2], X[t3])
        _put(B, rows, t0, d_b)
        _put(B, rows, t1, d_a)
        _put(B, rows, t2, d_c)
        _put(B, rows, t3, d_d)

    return B
