#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

namespace axon {

namespace {

constexpr std::size_t summary_threshold = 1000; // more elements than this are summarised
constexpr std::size_t summary_count = 6;        // elements shown in a summary
constexpr std::size_t prefix_width = 7;         // length of "tensor("

// Writes the block that dimension `dim` spans as "[...]". `next` is the position in
// `values` (row-major) of the next element to print; each element moves it on by one.
void print_block(std::ostream& out, const std::vector<float>& values, const Shape& shape,
                 std::size_t dim, std::size_t& next) {
    const bool last_dim = dim + 1 == shape.size();
    out << '[';
    for (std::size_t i = 0; i < shape[dim]; ++i) {
        if (i > 0) {
            if (last_dim) {
                out << ", ";
            } else {
                // A new line, indented so this row's '[' sits under the previous row's '['.
                out << ",\n" << std::string(prefix_width + dim + 1, ' ');
            }
        }
        if (last_dim) {
            out << values[next];
            ++next;
        } else {
            print_block(out, values, shape, dim + 1, next);
        }
    }
    out << ']';
}

} // namespace

// Only writes with <<, so the stream's flags, precision and fill are never changed.
std::ostream& operator<<(std::ostream& out, const Tensor& t) {
    out << "tensor(";
    if (t.rank() == 0) {
        out << t.item();
    } else if (t.numel() == 0) {
        out << "[]";
    } else if (t.numel() > summary_threshold) {
        const std::vector<float> values = t.to_vector();
        out << '[';
        for (std::size_t i = 0; i < summary_count; ++i) {
            out << values[i] << ", ";
        }
        out << "...]";
    } else {
        // to_vector() gives the elements in row-major order, even for non-contiguous views.
        const std::vector<float> values = t.to_vector();
        std::size_t next = 0;
        print_block(out, values, t.shape(), 0, next);
    }
    out << ", shape=" << shape_to_string(t.shape()) << ')';
    return out;
}

} // namespace axon
