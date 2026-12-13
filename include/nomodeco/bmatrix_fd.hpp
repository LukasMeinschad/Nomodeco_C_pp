#pragma once
// B-matrix from finite differences of the value functions in internal_coords.hpp.
// B(row, 3*atom + k) = dq_row / dx_(atom, k), k = 0,1,2 for x,y,z.
// Same shape and row order as b_matrix(); used to validate it.

#include "nomodeco/bmatrix.hpp"
#include "nomodeco/finite_difference.hpp"

namespace nomodeco {

// Throws std::out_of_range for invalid atom indices
BMatrix b_matrix_fd(const Eigen::Ref<const Coords>& coords, const ICSet& ics,
                    const FiniteDifference& fd = FiniteDifference());

}  // namespace nomodeco
