#include "axon/shape.hpp"

#include "axon/errors.hpp"

#include <algorithm>
#include <limits>
#include <string>

namespace axon {

std::size_t numel(std::span<const std::size_t> shape) {
    if (std::find(shape.begin(), shape.end(), std::size_t{0}) != shape.end()) {
        return 0;
    }

    std::size_t count = 1;
    for (const std::size_t dim : shape) {
        if (count > std::numeric_limits<std::size_t>::max() / dim) {
            throw ShapeError("numel: shape " + shape_to_string(shape) +
                             " has more elements than std::size_t can count");
        }
        count *= dim;
    }
    return count;
}

Strides contiguous_strides(std::span<const std::size_t> shape) {
    Strides strides(shape.size());
    std::size_t step = 1;
    for (std::size_t i = shape.size(); i > 0; --i) {
        strides[i - 1] = step;
        step *= std::max<std::size_t>(shape[i - 1], 1);
    }
    return strides;
}

std::string shape_to_string(std::span<const std::size_t> shape) {
    std::string out = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += std::to_string(shape[i]);
    }
    out += ")";
    return out;
}

Shape broadcast_shapes(std::span<const std::size_t> a, std::span<const std::size_t> b) {
    const std::size_t rank = std::max(a.size(), b.size());
    Shape result(rank);

    // i counts dimensions from the right: i == 0 is the last dimension.
    for (std::size_t i = 0; i < rank; ++i) {
        const std::size_t dim_a = i < a.size() ? a[a.size() - 1 - i] : 1;
        const std::size_t dim_b = i < b.size() ? b[b.size() - 1 - i] : 1;

        if (dim_a != dim_b && dim_a != 1 && dim_b != 1) {
            throw ShapeError("cannot broadcast " + shape_to_string(a) + " with " +
                             shape_to_string(b));
        }
        result[rank - 1 - i] = (dim_a == 1) ? dim_b : dim_a;
    }
    return result;
}

} // namespace axon
