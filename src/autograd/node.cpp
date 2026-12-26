#include "autograd/node.hpp"

#include "axon/autograd.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <atomic>
#include <cstddef>

#include "tensor/tensor_access.hpp"
#include "tensor/tensor_impl.hpp"

namespace axon {

namespace {

// Atomic because grad mode is per thread, so graphs may be built and freed on several
// threads at once; a plain counter could then lose updates.
std::atomic<std::size_t> live_nodes{0};

} // namespace

std::size_t autograd_live_nodes() noexcept {
    return live_nodes.load();
}

namespace detail {

Node::Node() noexcept {
    ++live_nodes;
}

Node::~Node() {
    --live_nodes;
}

Tensor Node::input(std::size_t i) const {
    return TensorAccess::from_impl(inputs[i]);
}

const Shape& Node::input_shape(std::size_t i) const {
    return inputs[i]->shape;
}

bool Node::needs_grad(std::size_t i) const {
    return inputs[i]->requires_grad;
}

} // namespace detail

} // namespace axon
