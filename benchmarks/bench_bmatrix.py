"""Benchmark: Python bmatrix.py vs C++ (single call) vs C++ batch (OpenMP).

Run from the repo root after building:
    python benchmarks/bench_bmatrix.py
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "build"), str(ROOT / "python")]
import bmatrix as py_bm      # noqa: E402
import nomodeco_cpp as cpp   # noqa: E402
from ic_convert import ic_to_indices  # noqa: E402


@dataclass
class Atom:
    symbol: str
    coordinates: np.ndarray


def chain_molecule(n, seed=0):
    """Zig-zag chain of n atoms with all bonds, angles and dihedrals along the chain."""
    rng = np.random.default_rng(seed)
    x = np.array([[1.5 * i, 0.5 * (i % 2), 0.0] for i in range(n)]) + rng.normal(scale=0.1, size=(n, 3))
    s = [f"C{i}" for i in range(n)]
    bonds = [(s[i], s[i + 1]) for i in range(n - 1)]
    angles = [(s[i], s[i + 1], s[i + 2]) for i in range(n - 2)]
    dihedrals = [(s[i], s[i + 1], s[i + 2], s[i + 3]) for i in range(n - 3)]
    return s, x, bonds, angles, dihedrals


def timeit(f, min_time=0.3):
    f()  # warm-up
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min_time:
        f()
        n += 1
    return (time.perf_counter() - t0) / n


def main():
    print(f"OpenMP threads available: {cpp.max_threads()}\n")
    print(f"{'atoms':>6} {'n_ic':>5} | {'Python [ms]':>12} {'C++ [us]':>10} {'speedup':>9}")
    for n in (5, 10, 20, 40, 80):
        s, x, bonds, angles, dihedrals = chain_molecule(n)
        atoms = [Atom(a, c) for a, c in zip(s, x)]
        idx = ic_to_indices(s, bonds, angles, (), (), dihedrals)
        t_py = timeit(lambda: py_bm.b_matrix(atoms, bonds, angles, [], [], dihedrals, 0))
        t_cpp = timeit(lambda: cpp.b_matrix(x, **idx))
        n_ic = len(bonds) + len(angles) + len(dihedrals)
        print(f"{n:>6} {n_ic:>5} | {t_py * 1e3:>12.3f} {t_cpp * 1e6:>10.2f} {t_py / t_cpp:>8.0f}x")

    # Batch: many IC sets for one molecule -> this is where OpenMP pays off
    n_sets = 5000
    s, x, bonds, angles, dihedrals = chain_molecule(20)
    ic_set = cpp.ICSet(**ic_to_indices(s, bonds, angles, (), (), dihedrals))
    sets = [ic_set] * n_sets
    print(f"\nBatch of {n_sets} IC sets (20 atoms, {len(ic_set)} ICs each):")
    t1 = None
    max_t = cpp.max_threads()  # read once: set_num_threads changes max_threads()
    for threads in sorted(t for t in {1, 2, 4, 8, 16, max_t} if t <= max_t):
        cpp.set_num_threads(threads)
        t = timeit(lambda: cpp.b_matrix_batch(x, sets), min_time=1.0)
        # pure C++ time, without converting 5000 objects between Python and C++
        t_core = min(cpp.time_b_matrix_batch(x, ic_set, n_sets) for _ in range(20))
        t1 = t1 or (t, t_core)
        print(f"  {threads:>2} threads: incl. Python I/O {t * 1e3:7.2f} ms ({t1[0] / t:4.2f}x) | "
              f"C++ only {t_core * 1e3:6.2f} ms ({t1[1] / t_core:4.2f}x)")
    cpp.set_num_threads(max_t)


if __name__ == "__main__":
    main()
