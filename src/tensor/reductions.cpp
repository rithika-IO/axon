#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "autograd/engine.hpp"
#include "autograd/node.hpp"

namespace axon {

namespace {

// A "group" is the `count` elements data[first], data[first + step], ...,
// data[first + (count - 1) * step]: the elements that reduce to one output value.

// Sum of a group, accumulated in double (D13).
double sum_group(const std::vector<float>& data, std::size_t first, std::size_t count,
                 std::size_t step) {
    double total = 0.0;
    for (std::size_t k = 0; k < count; ++k) {
        total += static_cast<double>(data[first + k * step]);
    }
    return total;
}

// Position (0 .. count - 1) of the largest element of a non-empty group (D14):
// starts from the first element, never from 0; ties keep the first position;
// the first NaN wins.
std::size_t argmax_group(const std::vector<float>& data, std::size_t first, std::size_t count,
                         std::size_t step) {
    std::size_t best = 0;
    float best_value = data[first];
    if (std::isnan(best_value)) {
        return 0;
    }
    for (std::size_t k = 1; k < count; ++k) {
        const float value = data[first + k * step];
        if (std::isnan(value)) {
            return k;
        }
        if (value > best_value) { // strict: an equal value does not replace the first
            best = k;
            best_value = value;
        }
    }
    return best;
}

// `shape` with dimension `dim` kept as size 1 (keepdim) or removed.
Shape reduced_shape(const Shape& shape, std::size_t dim, bool keepdim) {
    Shape out = shape;
    if (keepdim) {
        out[dim] = 1;
    } else {
        out.erase(out.begin() + static_cast<std::ptrdiff_t>(dim));
    }
    return out;
}

// Reduces every element of `a` as one group into a rank-0 tensor.
// reduce(data, first, count, step) returns the float result for one group.
template <typename Reduce>
Tensor reduce_all(const char* op, const Tensor& a, bool needs_elements, Reduce reduce) {
    const std::vector<float> data = a.to_vector();
    if (needs_elements && data.empty()) {
        throw ShapeError(std::string(op) + ": cannot reduce a tensor with no elements, shape " +
                         shape_to_string(a.shape()));
    }
    return Tensor::from_vector({}, {reduce(data, 0, data.size(), 1)});
}

// Reduces `a` along `dim`. to_vector() gives the elements in row-major order,
// so with outer = product of the dims before `dim`, n = shape[dim] and
// inner = product of the dims after it, element (o, k, i) is at
// o * (n * inner) + k * inner + i. Each (o, i) is one group of n elements, inner apart.
template <typename Reduce>
Tensor reduce_dim(const char* op, const Tensor& a, std::size_t dim, bool keepdim,
                  bool needs_elements, Reduce reduce) {
    const Shape& shape = a.shape();
    if (dim >= a.rank()) {
        throw IndexError(std::string(op) + ": dimension " + std::to_string(dim) +
                         " is out of range for shape " + shape_to_string(shape) +
                         (a.rank() == 0 ? " (a rank-0 tensor has no dimensions to reduce)" : ""));
    }
    if (needs_elements && shape[dim] == 0) {
        throw ShapeError(std::string(op) + ": cannot reduce dimension " + std::to_string(dim) +
                         " of size 0 in shape " + shape_to_string(shape));
    }

    std::size_t outer = 1;
    for (std::size_t d = 0; d < dim; ++d) {
        outer *= shape[d];
    }
    const std::size_t n = shape[dim];
    std::size_t inner = 1;
    for (std::size_t d = dim + 1; d < shape.size(); ++d) {
        inner *= shape[d];
    }

    const std::vector<float> data = a.to_vector();
    std::vector<float> out(outer * inner);
    for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t i = 0; i < inner; ++i) {
            out[o * inner + i] = reduce(data, o * n * inner + i, n, inner);
        }
    }
    return Tensor::from_vector(reduced_shape(shape, dim, keepdim), std::move(out));
}

// The per-group reductions, shared by the whole-tensor and per-dimension forms.

float sum_reducer(const std::vector<float>& data, std::size_t first, std::size_t count,
                  std::size_t step) {
    return static_cast<float>(sum_group(data, first, count, step));
}

float mean_reducer(const std::vector<float>& data, std::size_t first, std::size_t count,
                   std::size_t step) {
    // count == 0 gives 0.0 / 0.0 = NaN (D12, D14).
    return static_cast<float>(sum_group(data, first, count, step) / static_cast<double>(count));
}

float max_reducer(const std::vector<float>& data, std::size_t first, std::size_t count,
                  std::size_t step) {
    return data[first + argmax_group(data, first, count, step) * step];
}

float argmax_reducer(const std::vector<float>& data, std::size_t first, std::size_t count,
                     std::size_t step) {
    return static_cast<float>(argmax_group(data, first, count, step)); // exact below 2^24 (D14)
}

// ---- Gradient rules (docs/design/autograd.md) ---------------------------

// Whole-tensor sum: every element adds to the result exactly once, so each one gets the
// output's gradient.
struct SumNode final : detail::Node {
    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        return {Tensor::full(input_shape(0), grad_output.item())};
    }
};

// Whole-tensor mean: the sum rule divided by the number of elements. With no elements this
// divides by 0, but then the gradient has no elements either, so the value is never stored.
struct MeanNode final : detail::Node {
    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        const Shape& shape = input_shape(0);
        const float count = static_cast<float>(axon::numel(shape));
        return {Tensor::full(shape, grad_output.item() / count)};
    }
};

// The step shared by the rules along a dimension: gives every member of a group the gradient
// of the output element it was reduced to. Reshaping to the keepdim shape first makes this
// work whether or not the operation used keepdim. The result is a read-only broadcast view.
Tensor expand_to_groups(const Tensor& grad_output, const Shape& shape, std::size_t dim) {
    return grad_output.reshape(reduced_shape(shape, dim, true)).broadcast_to(shape);
}

// Sum along `dim`: every element adds to one output element exactly once.
struct SumDimNode final : detail::Node {
    explicit SumDimNode(std::size_t reduced_dim) : dim{reduced_dim} {}

    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        return {expand_to_groups(grad_output, input_shape(0), dim)};
    }

    std::size_t dim;
};

// Mean along `dim`: the sum rule divided by the group size. As in MeanNode, a size of 0
// divides by 0 only when the gradient has no elements.
struct MeanDimNode final : detail::Node {
    explicit MeanDimNode(std::size_t reduced_dim) : dim{reduced_dim} {}

    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        const Shape& shape = input_shape(0);
        const float count = static_cast<float>(shape[dim]);
        // Divide before expanding: there are fewer elements to divide.
        return {expand_to_groups(grad_output / count, shape, dim)};
    }

    std::size_t dim;
};

} // namespace

Tensor sum(const Tensor& a) {
    return detail::record<SumNode>(reduce_all("sum", a, false, sum_reducer), {a});
}

Tensor mean(const Tensor& a) {
    return detail::record<MeanNode>(reduce_all("mean", a, false, mean_reducer), {a});
}

Tensor max(const Tensor& a) {
    detail::reject_if_recording("max", {a});
    return reduce_all("max", a, true, max_reducer);
}

Tensor sum(const Tensor& a, std::size_t dim, bool keepdim) {
    // An invalid dim throws in reduce_dim, before anything is recorded.
    return detail::record<SumDimNode>(reduce_dim("sum", a, dim, keepdim, false, sum_reducer), {a},
                                      dim);
}

Tensor mean(const Tensor& a, std::size_t dim, bool keepdim) {
    return detail::record<MeanDimNode>(reduce_dim("mean", a, dim, keepdim, false, mean_reducer),
                                       {a}, dim);
}

Tensor max(const Tensor& a, std::size_t dim, bool keepdim) {
    detail::reject_if_recording("max", {a});
    return reduce_dim("max", a, dim, keepdim, true, max_reducer);
}

Tensor argmax(const Tensor& a, std::size_t dim, bool keepdim) {
    detail::reject_if_recording("argmax", {a});
    return reduce_dim("argmax", a, dim, keepdim, true, argmax_reducer);
}

} // namespace axon
