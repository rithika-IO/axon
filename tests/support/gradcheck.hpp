#pragma once

// Test helper: checks the gradients that backward() computes against numeric gradients from
// central differences. Header-only, used only by the tests.

#include "axon/autograd.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

#include <gtest/gtest.h>

namespace axon::test {

struct GradcheckOptions {
    float h = 1e-3f;    // step for the central difference
    double rtol = 1e-2; // allowed difference, relative to the numeric gradient
    double atol = 1e-3; // allowed difference, absolute
};

/// A loss: builds a rank-0 tensor from the inputs, using only operations with gradient rules.
using LossFunction = std::function<Tensor(const std::vector<Tensor>&)>;

/// Compares, for every element of every input, the analytic gradient d f / d input from
/// backward() with the numeric gradient (f(x + h) - f(x - h)) / 2h. They match when
/// |analytic - numeric| <= atol + rtol * |numeric|. Every input must be a leaf that requires
/// grad; afterwards it holds the analytic gradient. Use as
///     EXPECT_TRUE(gradcheck(f, {a, b}));
/// On failure the message lists each mismatch with its input and element index.
inline ::testing::AssertionResult gradcheck(const LossFunction& f, std::vector<Tensor> inputs,
                                            const GradcheckOptions& options = {}) {
    // ---- analytic gradients, from backward()
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].is_leaf() || !inputs[i].requires_grad()) {
            return ::testing::AssertionFailure()
                   << "input " << i << " must be a leaf that requires grad";
        }
        inputs[i].zero_grad();
    }
    const Tensor loss = f(inputs);
    if (loss.rank() != 0) {
        return ::testing::AssertionFailure()
               << "the loss must be rank 0, but has shape " << shape_to_string(loss.shape());
    }
    loss.backward();
    std::vector<std::vector<float>> analytic;
    for (const Tensor& input : inputs) {
        // An input the loss does not depend on gets no gradient, which means zero.
        analytic.push_back(input.has_grad() ? input.grad().to_vector()
                                            : std::vector<float>(input.numel(), 0.0f));
    }

    // ---- numeric gradients, from central differences
    // In no-grad mode, and each perturbed input is a new tensor made with from_vector, so no
    // requires-grad tensor is ever written to (D17).
    const NoGradGuard no_grad;
    ::testing::AssertionResult result = ::testing::AssertionSuccess();
    bool ok = true;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const std::vector<float> values = inputs[i].to_vector();
        for (std::size_t j = 0; j < values.size(); ++j) {
            std::vector<Tensor> perturbed = inputs;
            std::vector<float> shifted = values;

            const float up = values[j] + options.h;
            shifted[j] = up;
            perturbed[i] = Tensor::from_vector(inputs[i].shape(), shifted);
            const double f_up = static_cast<double>(f(perturbed).item());

            const float down = values[j] - options.h;
            shifted[j] = down;
            perturbed[i] = Tensor::from_vector(inputs[i].shape(), shifted);
            const double f_down = static_cast<double>(f(perturbed).item());

            // Divide by the step actually taken: x + h and x - h are rounded to float, so
            // their distance is not exactly 2h.
            const double numeric =
                (f_up - f_down) / (static_cast<double>(up) - static_cast<double>(down));
            const double expected = static_cast<double>(analytic[i][j]);
            const double allowed = options.atol + options.rtol * std::abs(numeric);
            if (!(std::abs(expected - numeric) <= allowed)) { // NaN-safe: NaN fails
                if (ok) {
                    result = ::testing::AssertionFailure() << "gradients differ:";
                    ok = false;
                }
                result << "\n  input " << i << ", element " << j << ": analytic " << expected
                       << ", numeric " << numeric;
            }
        }
    }
    return result;
}

} // namespace axon::test
