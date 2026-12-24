#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/nn.hpp"
#include "axon/ops.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace axon::nn {

namespace {

// He uniform values: U(-b, b) with b = sqrt(6 / inputs) (D21). Checks the sizes first, so
// the division below never sees inputs == 0.
Tensor he_uniform(std::size_t inputs, std::size_t outputs, Generator& gen) {
    if (inputs == 0 || outputs == 0) {
        throw ShapeError("Linear: sizes must be at least 1, got inputs " + std::to_string(inputs) +
                         " and outputs " + std::to_string(outputs));
    }
    const float bound = static_cast<float>(std::sqrt(6.0 / static_cast<double>(inputs)));
    return Tensor::uniform({inputs, outputs}, -bound, bound, gen);
}

} // namespace

// ---- Module -------------------------------------------------------------

Module::~Module() = default;

std::vector<Tensor> Module::parameters() const {
    return {};
}

// ---- Linear -------------------------------------------------------------

Linear::Linear(std::size_t inputs, std::size_t outputs, Generator& gen)
    : weight_{he_uniform(inputs, outputs, gen)}, bias_{Tensor::zeros({outputs})} {
    weight_.set_requires_grad(true);
    bias_.set_requires_grad(true);
}

Tensor Linear::forward(const Tensor& x) const {
    return matmul(x, weight_) + bias_; // matmul checks the shape of x
}

std::vector<Tensor> Linear::parameters() const {
    return {weight_, bias_};
}

// ---- ReLU ---------------------------------------------------------------

Tensor ReLU::forward(const Tensor& x) const {
    return relu(x);
}

// ---- Sequential ---------------------------------------------------------

Tensor Sequential::forward(const Tensor& x) const {
    Tensor out = x;
    for (const std::unique_ptr<Module>& module : modules_) {
        out = module->forward(out);
    }
    return out;
}

std::vector<Tensor> Sequential::parameters() const {
    std::vector<Tensor> all;
    for (const std::unique_ptr<Module>& module : modules_) {
        const std::vector<Tensor> own = module->parameters();
        all.insert(all.end(), own.begin(), own.end());
    }
    return all;
}

// ---- Mlp ----------------------------------------------------------------

Mlp::Mlp(std::vector<std::size_t> sizes, Generator& gen) : sizes_{std::move(sizes)} {
    if (sizes_.size() < 2) {
        throw ShapeError("Mlp: needs at least 2 sizes, inputs and outputs, got " +
                         std::to_string(sizes_.size()));
    }
    for (std::size_t i = 1; i < sizes_.size(); ++i) {
        if (i > 1) {
            layers_.add<ReLU>();
        }
        layers_.add<Linear>(sizes_[i - 1], sizes_[i], gen);
    }
}

Tensor Mlp::forward(const Tensor& x) const {
    return layers_.forward(x);
}

std::vector<Tensor> Mlp::parameters() const {
    return layers_.parameters();
}

const std::vector<std::size_t>& Mlp::sizes() const noexcept {
    return sizes_;
}

} // namespace axon::nn
