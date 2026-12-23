#pragma once

// Optimizers: they update parameters from their gradients. See docs/design/training.md.

#include "axon/tensor.hpp"

#include <vector>

namespace axon {

/// Stochastic gradient descent with momentum (D23). For every parameter p with a gradient:
///     v = momentum * v + gradient
///     p = p - lr * v
/// where v, the velocity, starts at 0. With momentum 0 this is plain gradient descent.
class Sgd {
public:
    /// `parameters` are handles, e.g. from Module::parameters(), so step() updates the layers
    /// they came from. Throws axon::Error unless lr is finite and positive, momentum is in
    /// [0, 1), and every parameter is a leaf that requires grad.
    explicit Sgd(std::vector<Tensor> parameters, float lr, float momentum = 0.0f);

    /// Updates every parameter in place (D20). One without a stored gradient is skipped, and
    /// so is its velocity.
    void step();
    /// Forgets the gradient of every parameter. Call it before each backward().
    void zero_grad() noexcept;

private:
    std::vector<Tensor> parameters_;
    std::vector<Tensor> velocities_; // velocities_[i] belongs to parameters_[i]
    float lr_;
    float momentum_;
};

} // namespace axon
