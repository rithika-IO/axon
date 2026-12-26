#pragma once

// Private header: lives in src/. Only the library, the CLI and the tests may include it (D39).

#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace axon::detail {

struct Node; // a recorded operation; see src/autograd/node.hpp

/// The raw numbers. Several TensorImpls (views) can share one Storage.
struct Storage {
    std::vector<float> data;
};

/// How one tensor looks at a Storage, and its place in the autograd graph.
struct TensorImpl {
    std::shared_ptr<Storage> storage;
    Shape shape;
    Strides strides;
    std::size_t offset = 0; // index in storage->data of the element at (0, 0, ...)

    // Autograd (docs/design/autograd.md).
    bool requires_grad = false;    // set by the user on leaves; always true on non-leaves
    std::optional<Tensor> grad;    // stored only on leaves, by backward() (D16)
    std::shared_ptr<Node> grad_fn; // the operation that produced this tensor; null on a leaf
};

} // namespace axon::detail
