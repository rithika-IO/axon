#pragma once

// Layers: the building blocks of a network. See docs/design/training.md.

#include "axon/tensor.hpp"

#include <concepts>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace axon {

class Generator;

namespace nn {

/// Base class of every layer.
class Module {
public:
    virtual ~Module();

    // A copy would share its parameters with the original, because Tensor is a handle, so
    // modules are neither copied nor moved.
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    Module(Module&&) = delete;
    Module& operator=(Module&&) = delete;

    /// The layer's output for the batch `x`.
    [[nodiscard]] virtual Tensor forward(const Tensor& x) const = 0;
    /// Handles to the tensors to train, in a fixed order. They share storage and gradients
    /// with the layer. None by default.
    [[nodiscard]] virtual std::vector<Tensor> parameters() const;

protected:
    Module() = default; // only derived classes can be created
};

/// A fully connected layer: forward(x) is matmul(x, weight) + bias.
class Linear final : public Module {
public:
    /// weight has shape (inputs, outputs) and starts with He uniform values from `gen`; bias
    /// has shape (outputs) and starts at 0 (D21). Throws ShapeError if a size is 0.
    Linear(std::size_t inputs, std::size_t outputs, Generator& gen);

    /// `x` has shape (N, inputs) and the result (N, outputs). Throws ShapeError otherwise.
    [[nodiscard]] Tensor forward(const Tensor& x) const override;
    /// {weight, bias}.
    [[nodiscard]] std::vector<Tensor> parameters() const override;

private:
    Tensor weight_;
    Tensor bias_;
};

/// Applies relu to every element. Has no parameters.
class ReLU final : public Module {
public:
    [[nodiscard]] Tensor forward(const Tensor& x) const override;
};

/// Owns a list of modules and runs them in order, each on the output of the one before:
///     nn::Sequential net;
///     net.add<nn::Linear>(2, 8, gen).add<nn::ReLU>().add<nn::Linear>(8, 2, gen);
class Sequential final : public Module {
public:
    /// Creates an M from `args`, appends it and returns *this, so that calls can be chained.
    template <std::derived_from<Module> M, typename... Args>
    Sequential& add(Args&&... args) {
        modules_.push_back(std::make_unique<M>(std::forward<Args>(args)...));
        return *this;
    }

    /// Returns `x` itself when there are no modules.
    [[nodiscard]] Tensor forward(const Tensor& x) const override;
    /// The parameters of every module, in the order the modules were added.
    [[nodiscard]] std::vector<Tensor> parameters() const override;

private:
    std::vector<std::unique_ptr<Module>> modules_;
};

/// A multilayer perceptron: Linear layers with ReLU between them and none after the last. Unlike
/// a Sequential it knows its layer sizes, so a model file can describe it (D32).
class Mlp final : public Module {
public:
    /// `sizes` go from the inputs to the outputs: {784, 128, 10} has one hidden layer of 128
    /// units. Throws ShapeError for fewer than 2 sizes or a size of 0.
    Mlp(std::vector<std::size_t> sizes, Generator& gen);

    /// `x` has shape (N, first size) and the result (N, last size). Throws ShapeError otherwise.
    [[nodiscard]] Tensor forward(const Tensor& x) const override;
    /// The weight and the bias of every Linear layer, in order.
    [[nodiscard]] std::vector<Tensor> parameters() const override;
    /// The layer sizes, as given to the constructor.
    [[nodiscard]] const std::vector<std::size_t>& sizes() const noexcept;

private:
    std::vector<std::size_t> sizes_;
    Sequential layers_;
};

} // namespace nn

} // namespace axon
