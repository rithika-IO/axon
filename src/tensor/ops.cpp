#include "axon/ops.hpp"

#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace axon {

// D12 relies on IEEE 754 floats (inf and NaN instead of traps).
static_assert(std::numeric_limits<float>::is_iec559, "axon needs IEEE 754 floats (D12)");

namespace {

// Simple, correct version: each op materialises its inputs with to_vector()
// and builds a new tensor. Phase 6 replaces these helpers with fast strided
// kernels (deliberate technical debt).

template <typename Op>
Tensor binary_op(const Tensor& a, const Tensor& b, Op op) {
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
    std::vector<float> values = a.to_vector();
    for (float& v : values) {
        v = op(v);
    }
    return Tensor::from_vector(a.shape(), std::move(values));
}

} // namespace

// ---- Binary -------------------------------------------------------------

Tensor add(const Tensor& a, const Tensor& b) {
    return binary_op(a, b, [](float x, float y) { return x + y; });
}

Tensor sub(const Tensor& a, const Tensor& b) {
    return binary_op(a, b, [](float x, float y) { return x - y; });
}

Tensor mul(const Tensor& a, const Tensor& b) {
    return binary_op(a, b, [](float x, float y) { return x * y; });
}

Tensor div(const Tensor& a, const Tensor& b) {
    return binary_op(a, b, [](float x, float y) { return x / y; });
}

// ---- Unary --------------------------------------------------------------

Tensor neg(const Tensor& a) {
    return unary_op(a, [](float x) { return -x; });
}

Tensor relu(const Tensor& a) {
    // NaN < 0 is false, so NaN passes through unchanged.
    return unary_op(a, [](float x) { return x < 0.0f ? 0.0f : x; });
}

// std:: prefix needed: inside namespace axon, a plain exp or log would find
// axon::exp(const Tensor&) and axon::log(const Tensor&) instead.
Tensor exp(const Tensor& a) {
    return unary_op(a, [](float x) { return std::exp(x); });
}

Tensor log(const Tensor& a) {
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
