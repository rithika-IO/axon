#pragma once

// Private header: lives in src/, so code outside the library cannot include it.

#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <memory>
#include <vector>

#include "tensor/tensor_impl.hpp"

namespace axon::detail {

/// One recorded operation: the grad_fn of the tensor it produced. Each operation with a
/// gradient rule derives from Node (e.g. AddNode in src/tensor/ops.cpp) and implements
/// backward(). See docs/design/autograd.md and ADR-001.
struct Node {
    Node() noexcept;
    virtual ~Node();

    // Nodes are shared through shared_ptr, never copied or moved.
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;
    Node(Node&&) = delete;
    Node& operator=(Node&&) = delete;

    /// Given the gradient of this node's output, returns one gradient per input, in order,
    /// each with that input's shape. Called by backward() in no-grad mode.
    [[nodiscard]] virtual std::vector<Tensor> backward(const Tensor& grad_output) const = 0;

    /// Input i as a Tensor (sharing its impl), e.g. to read its values in a gradient rule.
    [[nodiscard]] Tensor input(std::size_t i) const;
    /// Shape of input i.
    [[nodiscard]] const Shape& input_shape(std::size_t i) const;

    /// The operation's inputs, in order. Owning them keeps them alive for backward().
    std::vector<std::shared_ptr<TensorImpl>> inputs;
};

} // namespace axon::detail
