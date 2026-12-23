#include "axon/loss.hpp"

#include "axon/errors.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "autograd/engine.hpp"
#include "autograd/node.hpp"

namespace axon {

namespace {

// Gradient rule (D22): d loss / d logits = (probabilities - one_hot(labels)) / N, times the
// gradient of the loss itself. The probabilities are kept from the forward pass, in row-major
// order.
struct SoftmaxCrossEntropyNode final : detail::Node {
    SoftmaxCrossEntropyNode(std::vector<double> row_probabilities,
                            std::vector<std::size_t> row_labels)
        : probabilities{std::move(row_probabilities)}, labels{std::move(row_labels)} {}

    [[nodiscard]] std::vector<Tensor> backward(const Tensor& grad_output) const override {
        const Shape& shape = input_shape(0);
        const std::size_t rows = shape[0];
        const std::size_t classes = shape[1];
        const double scale = static_cast<double>(grad_output.item()) / static_cast<double>(rows);
        std::vector<float> grad(probabilities.size());
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t c = 0; c < classes; ++c) {
                const double one_hot = c == labels[i] ? 1.0 : 0.0;
                const std::size_t at = i * classes + c;
                grad[at] = static_cast<float>((probabilities[at] - one_hot) * scale);
            }
        }
        return {Tensor::from_vector(shape, std::move(grad))};
    }

    std::vector<double> probabilities;
    std::vector<std::size_t> labels;
};

void check_arguments(const Tensor& logits, const std::vector<std::size_t>& labels) {
    const Shape& shape = logits.shape();
    if (shape.size() != 2) {
        throw ShapeError("softmax_cross_entropy: logits must have shape (N, C), got shape " +
                         shape_to_string(shape));
    }
    if (shape[0] == 0) {
        throw ShapeError("softmax_cross_entropy: the batch is empty, logits have shape " +
                         shape_to_string(shape));
    }
    if (labels.size() != shape[0]) {
        throw ShapeError("softmax_cross_entropy: logits of shape " + shape_to_string(shape) +
                         " need " + std::to_string(shape[0]) + " labels, got " +
                         std::to_string(labels.size()));
    }
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] >= shape[1]) {
            throw IndexError("softmax_cross_entropy: row " + std::to_string(i) + " has label " +
                             std::to_string(labels[i]) + ", but there are only " +
                             std::to_string(shape[1]) + " classes");
        }
    }
}

} // namespace

Tensor softmax_cross_entropy(const Tensor& logits, const std::vector<std::size_t>& labels) {
    check_arguments(logits, labels);
    const std::size_t rows = logits.shape()[0];
    const std::size_t classes = logits.shape()[1]; // at least 1: every label is below it
    const std::vector<float> z = logits.to_vector();

    std::vector<double> probabilities(z.size());
    double total = 0.0;
    for (std::size_t i = 0; i < rows; ++i) {
        const std::size_t row = i * classes; // position of the row's first element
        double largest = static_cast<double>(z[row]);
        for (std::size_t c = 1; c < classes; ++c) {
            largest = std::max(largest, static_cast<double>(z[row + c]));
        }

        // Every exponent is at most 0, so exp cannot overflow, and the largest term is
        // exp(0) = 1, so the sum is at least 1. A NaN logit makes the sum, and so the loss, NaN.
        double sum = 0.0;
        for (std::size_t c = 0; c < classes; ++c) {
            const double term = std::exp(static_cast<double>(z[row + c]) - largest);
            probabilities[row + c] = term;
            sum += term;
        }
        for (std::size_t c = 0; c < classes; ++c) {
            probabilities[row + c] /= sum;
        }
        total += std::log(sum) - (static_cast<double>(z[row + labels[i]]) - largest);
    }

    const float loss = static_cast<float>(total / static_cast<double>(rows));
    return detail::record<SoftmaxCrossEntropyNode>(Tensor::full({}, loss), {logits},
                                                   std::move(probabilities), labels);
}

} // namespace axon
