#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "autograd/engine.hpp"
#include "kernels/matmul.hpp"

namespace axon {

Tensor matmul(const Tensor& a, const Tensor& b) {
    detail::reject_if_recording("matmul", {a, b});
    if (a.rank() != 2 || b.rank() != 2) {
        throw ShapeError("matmul: needs two rank-2 tensors, got shapes " +
                         shape_to_string(a.shape()) + " and " + shape_to_string(b.shape()));
    }
    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = b.shape()[1];
    if (b.shape()[0] != k) {
        throw ShapeError("matmul: inner sizes differ in shapes " + shape_to_string(a.shape()) +
                         " and " + shape_to_string(b.shape()));
    }

    // numel throws ShapeError if m * n overflows. That can happen even when both
    // inputs are empty, e.g. (2^33, 0) x (0, 2^33); a plain m * n would wrap and
    // the kernel would then write far past the end of `result`.
    const Shape out_shape{m, n};
    const std::size_t count = axon::numel(out_shape);

    // Local variables, not temporaries: the raw pointers below stay valid only
    // while these tensors keep their storage alive.
    const Tensor a_contig = a.contiguous();
    const Tensor b_contig = b.contiguous();
    std::vector<float> result(count);
    kernels::matmul_naive(a_contig.data(), b_contig.data(), result.data(), m, k, n);
    return Tensor::from_vector(out_shape, std::move(result));
}

} // namespace axon
