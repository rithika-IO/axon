#include "axon/ops.hpp"

#include "axon/autograd.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "autograd/engine.hpp"
#include "autograd/node.hpp"

namespace axon {

// D12 relies on IEEE 754 floats (inf and NaN instead of traps).
static_assert(std::numeric_limits<float>::is_iec559, "axon needs IEEE 754 floats (D12)");

namespace {

// Simple, correct version: each op materialises its inputs with to_vector()
// and builds a new tensor. Phase 6 replaces these helpers with fast strided
// kernels (deliberate technical debt).

// Both helpers run in no-grad mode: their internal views and copies are not part of the
// graph. Only the final result is recorded, by the public function that calls them.

template <typename Op>
Tensor binary_op(const Tensor& a, const Tensor& b, Op op) {
    const NoGradGuard no_grad;
    Shape out = axon::broadcast_shapes(a.shape(), b.shape()); // throws ShapeError naming both
    const std::vector<float> x = a.broadcast_to(out).to_vector();
    const std::vector<float> y = b.broadcast_to(out).to_vector();
    std::vector<float> result(x.size());
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = op(x[i], y[i]);
    }
    return Tensor::from_vector(std::move(out), std::move(result));
}

template <typename Op>
Tensor unary_op(const Tensor& a, Op op) {
    const NoGradGuard no_grad;
    std::vector<float> values = a.to_vector();
    for (float& v : values) {
        v = op(v);
    }
    return Tensor::from_vector(a.shape(), std::move(values));
}

// ---- Gradient rules (docs/design/autograd.md) ---------------------------
// Each node gets the gradient of its output and returns one gradient per input. A broadcast
// input was used at several output positions, so sum_to adds those positions up.

// d(a + b)/da = d(a + b)/db = 1.
struct AddNode final : detail::Node {
    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        return {detail::sum_to(grad_output, input_shape(0)),
                detail::sum_to(grad_output, input_shape(1))};
    }
};

// d(a - b)/da = 1, d(a - b)/db = -1.
struct SubNode final : detail::Node {
    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        return {detail::sum_to(grad_output, input_shape(0)),
                detail::sum_to(neg(grad_output), input_shape(1))};
    }
};

// d(a * b)/da = b, d(a * b)/db = a: each input's gradient uses the other input's values,
// which the node keeps alive.
struct MulNode final : detail::Node {
    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        return {detail::sum_to(mul(grad_output, input(1)), input_shape(0)),
                detail::sum_to(mul(grad_output, input(0)), input_shape(1))};
    }
};

// d(-a)/da = -1.
struct NegNode final : detail::Node {
    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        return {neg(grad_output)};
    }
};

// d relu(a)/da = 1 where a > 0 and 0 where a <= 0 (D19 decides a == 0). This selects a value
// rather than multiplying by a 0/1 mask, because 0 * inf is NaN. NaN <= 0 is false, so where
// a is NaN the gradient passes through, just as relu passes the NaN itself through.
struct ReluNode final : detail::Node {
    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        const std::vector<float> x = input(0).to_vector();
        std::vector<float> grad = grad_output.to_vector();
        for (std::size_t i = 0; i < grad.size(); ++i) {
            if (x[i] <= 0.0f) {
                grad[i] = 0.0f;
            }
        }
        return {Tensor::from_vector(input_shape(0), std::move(grad))};
    }
};

} // namespace

// ---- Binary -------------------------------------------------------------

Tensor add(const Tensor& a, const Tensor& b) {
    return detail::record<AddNode>(binary_op(a, b, [](float x, float y) { return x + y; }),
                                   {a, b});
}

Tensor sub(const Tensor& a, const Tensor& b) {
    return detail::record<SubNode>(binary_op(a, b, [](float x, float y) { return x - y; }),
                                   {a, b});
}

Tensor mul(const Tensor& a, const Tensor& b) {
    return detail::record<MulNode>(binary_op(a, b, [](float x, float y) { return x * y; }),
                                   {a, b});
}

Tensor div(const Tensor& a, const Tensor& b) {
    detail::reject_if_recording("div", {a, b});
    return binary_op(a, b, [](float x, float y) { return x / y; });
}

// ---- Unary --------------------------------------------------------------

Tensor neg(const Tensor& a) {
    return detail::record<NegNode>(unary_op(a, [](float x) { return -x; }), {a});
}

Tensor relu(const Tensor& a) {
    // NaN < 0 is false, so NaN passes through unchanged.
    return detail::record<ReluNode>(unary_op(a, [](float x) { return x < 0.0f ? 0.0f : x; }), {a});
}

// std:: prefix needed: inside namespace axon, a plain exp or log would find
// axon::exp(const Tensor&) and axon::log(const Tensor&) instead.
Tensor exp(const Tensor& a) {
    detail::reject_if_recording("exp", {a});
    return unary_op(a, [](float x) { return std::exp(x); });
}

Tensor log(const Tensor& a) {
    detail::reject_if_recording("log", {a});
    return unary_op(a, [](float x) { return std::log(x); });
}

// ---- Operators ----------------------------------------------------------

Tensor operator+(const Tensor& a, const Tensor& b) {
    return add(a, b);
}

Tensor operator-(const Tensor& a, const Tensor& b) {
    return sub(a, b);
}

Tensor operator*(const Tensor& a, const Tensor& b) {
    return mul(a, b);
}

Tensor operator/(const Tensor& a, const Tensor& b) {
    return div(a, b);
}

Tensor operator-(const Tensor& a) {
    return neg(a);
}

Tensor operator+(const Tensor& a, float s) {
    return add(a, Tensor::full({}, s));
}

Tensor operator-(const Tensor& a, float s) {
    return sub(a, Tensor::full({}, s));
}

Tensor operator*(const Tensor& a, float s) {
    return mul(a, Tensor::full({}, s));
}

Tensor operator/(const Tensor& a, float s) {
    return div(a, Tensor::full({}, s));
}

Tensor operator+(float s, const Tensor& a) {
    return add(Tensor::full({}, s), a);
}

Tensor operator-(float s, const Tensor& a) {
    return sub(Tensor::full({}, s), a);
}

Tensor operator*(float s, const Tensor& a) {
    return mul(Tensor::full({}, s), a);
}

Tensor operator/(float s, const Tensor& a) {
    return div(Tensor::full({}, s), a);
}

} // namespace axon
