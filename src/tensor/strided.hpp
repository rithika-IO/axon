#pragma once

// Private header: lives in src/. Only the library, the CLI and the tests may include it (D39).

#include "axon/shape.hpp"

#include <cstddef>
#include <vector>

namespace axon::detail {

/// Calls fn(position) once per element, in row-major order, where position is
/// the element's index in storage. Works for any strides (contiguous,
/// transposed, sliced or broadcast). Does nothing when the shape has a size-0
/// dimension; calls fn exactly once (with `offset`) for rank 0.
template <typename Fn>
void for_each_position(const Shape& shape, const Strides& strides, std::size_t offset, Fn&& fn) {
    const std::size_t count = axon::numel(shape);

    // Visit every element in row-major order, like an odometer: the last
    // dimension turns fastest, and when it passes its end it resets to 0 and
    // carries one step into the dimension before it.
    std::vector<std::size_t> index(shape.size(), 0);
    std::size_t position = offset;
    for (std::size_t n = 0; n < count; ++n) {
        fn(position);
        for (std::size_t d = shape.size(); d > 0; --d) {
            const std::size_t dim = d - 1;
            ++index[dim];
            position += strides[dim];
            if (index[dim] < shape[dim]) {
                break;
            }
            position -= index[dim] * strides[dim]; // undo the whole run of this dimension
            index[dim] = 0;
        }
    }
}

} // namespace axon::detail
