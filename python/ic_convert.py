"""Convert Nomodeco's name-based internal coordinates into index arrays for C++.

Nomodeco stores ICs as tuples of atom *names*, e.g. ("O1", "H2"). The C++
kernels work on integer atom indices, so we translate once here.

Usage:
    arrays = ic_to_indices(atom_symbols, bonds, angles, linear_angles, out_of_plane, dihedrals)
    B = nomodeco_cpp.b_matrix(coords, **arrays)
"""
import numpy as np

_WIDTH = {"bonds": 2, "angles": 3, "linear_angles": 3, "out_of_plane": 4, "dihedrals": 4}


def _to_array(tuples, index, width):
    arr = np.array([[index[a] for a in t] for t in tuples], dtype=np.int32)
    return arr.reshape(-1, width)  # also gives the right shape (0, width) for empty lists


def ic_to_indices(atom_symbols, bonds=(), angles=(), linear_angles=(), out_of_plane=(), dihedrals=()):
    """Return a dict of int32 arrays, ready to pass as keyword arguments to
    nomodeco_cpp.b_matrix / nomodeco_cpp.ICSet."""
    index = {s: i for i, s in enumerate(atom_symbols)}
    lists = dict(bonds=bonds, angles=angles, linear_angles=linear_angles,
                 out_of_plane=out_of_plane, dihedrals=dihedrals)
    return {k: _to_array(v, index, _WIDTH[k]) for k, v in lists.items()}


def ic_dict_entry_to_indices(atom_symbols, entry):
    """Convert one entry of Nomodeco's ic_dict (keys like "bonds",
    "angles", "linear valence angles", "out of plane angles", "dihedrals")."""
    return ic_to_indices(
        atom_symbols,
        bonds=entry.get("bonds", ()),
        angles=entry.get("angles", ()),
        linear_angles=entry.get("linear valence angles", ()),
        out_of_plane=entry.get("out of plane angles", ()),
        dihedrals=entry.get("dihedrals", ()),
    )
