#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "autograd/engine.hpp"
#include "autograd/node.hpp"
#include "kernels/matmul.hpp"

namespace axon {

namespace {

// Checks the shapes and computes the product. Runs in no-grad mode, because contiguous() has
// no gradient rule and would refuse to run while recording (D18).
Tensor matmul_values(const Tensor& a, const Tensor& b) {
    const NoGradGuard no_grad;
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
    kernels::matmul_tiled(a_contig.data(), b_contig.data(), result.data(), m, k, n);
    return Tensor::from_vector(out_shape, std::move(result));
}

// Gradient rule (docs/design/autograd.md). With a (m, k), b (k, n) and grad_output (m, n):
//   a gets grad_output * b^T, which is (m, n) x (n, k) = (m, k);
//   b gets a^T * grad_output, which is (k, m) x (m, n) = (k, n).
// Each is a whole matrix product, so one that nobody needs is skipped (D38). In the first layer
// that is the gradient of the data.
struct MatmulNode final : detail::Node {
    [[nodiscard]] detail::InputGrads backward(const Tensor& grad_output) const override {
        detail::InputGrads grads(2); // both empty
        if (needs_grad(0)) {
            grads[0] = matmul(grad_output, input(1).transpose(0, 1));
        }
        if (needs_grad(1)) {
            grads[1] = matmul(input(0).transpose(0, 1), grad_output);
        }
        return grads;
    }
};

} // namespace

Tensor matmul(const Tensor& a, const Tensor& b) {
    // The calculation is a separate function so that its NoGradGuard has ended before record()
    // runs: arguments are evaluated before the call, and the guard is destroyed when
    // matmul_values returns. With a guard still active here, record() would see grad mode
    // disabled and record nothing, so a and b would silently get no gradient.
    return detail::record<MatmulNode>(matmul_values(a, b), {a, b});
}

} // namespace axon
