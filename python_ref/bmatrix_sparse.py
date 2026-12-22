""" 
Wilson B-Matrix -- sparse version (with NumPy + scipy.sparse CSR)

Same values as bmatrix_numpy.b_matrix() but no dense (n_ic, 3*n_atoms) array is ever created

    bond 2 atoms -> 6,   angle / linear angle 3 atoms -> 9,
    out-of-plane / dihedral 4 atoms -> 12 entries per row
"""
import numpy as np
import scipy.sparse as sp

# the per-coordinate derivative formulas are the same as in the dense version
from bmatrix_numpy import (_as_idx, _unit, angle_entries, linear_angle_entries,
                           out_of_plane_entries, torsion_entries)

def _rows(atoms, vectors):
    """ 
    CSR pieces for one coordinate type

    atoms : (n, k) int, atom of each of the k blocks of every row
    vectors : list of k (n, 3) arrays, the derivative vectors for those atoms
    returns : data (n * 3k,), columns (n * 3k,)
    """
    n, k = atoms.shape
    cols = 3 * atoms[:, :, None] + np.arange(3) # (n, k ,3) x, y, z column
    vals = np.stack(vectors, axis=1)
    return vals.reshape(n * 3 * k), cols.reshape(n * 3 * k)

def b_matrix_sparse(coords, bonds, angles, linear_angles, out_of_plane, dihedrals):
    """
    Wilson B-matrix as a scipy.sparse CSR matrix of shape (n_internal, 3 * n_atoms).

    Same arguments and row order as bmatrix_numpy.b_matrix (bonds, angles,
    linear angles, out-of-plane, dihedrals); only the x, y, z entries of the
    atoms of each coordinate are stored, columns sorted within every row.
    """
    X = np.asarray(coords, dtype=float)
    bonds, angles = _as_idx(bonds, 2), _as_idx(angles, 3)
    linear_angles = _as_idx(linear_angles, 3)
    out_of_plane, dihedrals = _as_idx(out_of_plane, 4), _as_idx(dihedrals, 4)

    data, cols, per_row = [], [], []   # collected per coordinate type, in row order

    def add(atoms, vectors):
        d, c = _rows(atoms, vectors)
        data.append(d)
        cols.append(c)
        per_row.append(np.full(len(atoms), 3 * atoms.shape[1]))

    # Bonds (i, j)
    if len(bonds):
        i, j = bonds.T
        e, _ = _unit(X[j] - X[i])
        add(bonds, [-e, e])

    # Angles (t0, t1, t2): A=t1, B=t0, C=t2 (as in bmatrix.py)
    if len(angles):
        t0, t1, t2 = angles.T
        d_a, d_b, d_c = angle_entries(X[t1], X[t0], X[t2])
        add(angles, [d_b, d_a, d_c])

    # Linear angles: even row -> first plane, odd row -> second plane
    if len(linear_angles):
        t0, t1, t2 = linear_angles.T
        second = np.arange(len(linear_angles)) % 2 == 1
        d_a, d_b, d_c = linear_angle_entries(X[t1], X[t0], X[t2], second)
        add(linear_angles, [d_b, d_a, d_c])

    # Out-of-plane (t0, t1, t2, t3): A=t0 (central), B=t1 (wagging), C=t2, D=t3
    if len(out_of_plane):
        t0, t1, t2, t3 = out_of_plane.T
        d_a, d_b, d_c, d_d = out_of_plane_entries(X[t0], X[t1], X[t2], X[t3])
        add(out_of_plane, [d_a, d_b, d_c, d_d])

    # Dihedrals (t0, t1, t2, t3): A=t1, B=t0, C=t2, D=t3 (as in bmatrix.py)
    if len(dihedrals):
        t0, t1, t2, t3 = dihedrals.T
        d_a, d_b, d_c, d_d = torsion_entries(X[t1], X[t0], X[t2], X[t3])
        add(dihedrals, [d_b, d_a, d_c, d_d])

    n_ic, n_cols = sum(len(p) for p in per_row), 3 * len(X)
    if n_ic == 0:
        return sp.csr_matrix((0, n_cols))

    indptr = np.concatenate([[0], np.cumsum(np.concatenate(per_row))])
    B = sp.csr_matrix((np.concatenate(data), np.concatenate(cols).astype(np.int32), indptr),
                      shape=(n_ic, n_cols))
    B.sort_indices()   # columns ascending within each row, like Eigen (canonical CSR)
    return B

def sparsity(B, tol=0.0):
    """Same numbers as the C++ sparsity(): structural (stored) and numerical non-zeros."""
    rows, cols = B.shape
    total = rows * cols
    if sp.issparse(B):
        nnz_stored = B.nnz
        nnz_numeric = int(np.count_nonzero(np.abs(B.data) > tol))
        sparse_bytes = B.data.nbytes + B.indices.nbytes + B.indptr.nbytes
    else:   # dense numpy array
        nnz_stored = nnz_numeric = int(np.count_nonzero(np.abs(B) > tol))
        sparse_bytes = nnz_numeric * (8 + 4) + (rows + 1) * 4   # what CSR would need
    return {
        "rows": rows, "cols": cols,
        "nnz_stored": nnz_stored, "nnz_numeric": nnz_numeric,
        "density_stored": nnz_stored / total if total else 0.0,
        "density_numeric": nnz_numeric / total if total else 0.0,
        "dense_bytes": total * 8, "sparse_bytes": sparse_bytes,
    }

