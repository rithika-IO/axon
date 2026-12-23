#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/optim.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace axon {

Sgd::Sgd(std::vector<Tensor> parameters, float lr, float momentum)
    : parameters_{std::move(parameters)}, lr_{lr}, momentum_{momentum} {
    // Written as !(valid), so that NaN, which fails every comparison, is rejected too.
    if (!(std::isfinite(lr) && lr > 0.0f)) {
        throw Error("Sgd: lr must be finite and positive, got " + std::to_string(lr));
    }
    if (!(momentum >= 0.0f && momentum < 1.0f)) {
        throw Error("Sgd: momentum must be at least 0 and below 1, got " +
                    std::to_string(momentum));
    }
    velocities_.reserve(parameters_.size());
    for (std::size_t i = 0; i < parameters_.size(); ++i) {
        const Tensor& p = parameters_[i];
        if (!p.is_leaf() || !p.requires_grad()) {
            throw Error("Sgd: parameter " + std::to_string(i) + " with shape " +
                        shape_to_string(p.shape()) + " must be a leaf that requires grad");
        }
        velocities_.push_back(Tensor::zeros(p.shape()));
    }
}

void Sgd::step() {
    const NoGradGuard no_grad; // the update is not part of any graph, and D17 needs the guard
    for (std::size_t i = 0; i < parameters_.size(); ++i) {
        Tensor& p = parameters_[i];
        if (!p.has_grad()) {
            continue;
        }
        // The velocity belongs to this optimizer alone, so its handle can simply be replaced.
        // The parameter is shared with a layer, so it must be written in place (D20).
        velocities_[i] = momentum_ * velocities_[i] + p.grad();
        p.copy_from(p - lr_ * velocities_[i]);
    }
}

void Sgd::zero_grad() noexcept {
    for (Tensor& p : parameters_) {
        p.zero_grad();
    }
}

} // namespace axon
