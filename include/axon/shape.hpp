#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace axon {

/// Size of each dimension, outermost first. An empty Shape is a rank-0 (scalar) tensor.
using Shape = std::vector<std::size_t>;

/// Elements to skip in memory to move one step along each dimension.
using Strides = std::vector<std::size_t>;

/// Number of elements a tensor of this shape holds.
/// Rank 0 gives 1; any dimension of size 0 gives 0.
/// Throws ShapeError if the count does not fit in std::size_t.
[[nodiscard]] std::size_t numel(std::span<const std::size_t> shape);

/// Row-major strides for a contiguous tensor of this shape, e.g. (2, 3, 4) -> (12, 4, 1).
[[nodiscard]] Strides contiguous_strides(std::span<const std::size_t> shape);

/// Readable form for error messages, e.g. "(2, 3)". Rank 0 gives "()".
[[nodiscard]] std::string shape_to_string(std::span<const std::size_t> shape);

/// Shape that broadcasting `a` with `b` produces, following NumPy rules.
/// Throws ShapeError if the shapes are incompatible.
[[nodiscard]] Shape broadcast_shapes(std::span<const std::size_t> a,
                                     std::span<const std::size_t> b);

} // namespace axon
