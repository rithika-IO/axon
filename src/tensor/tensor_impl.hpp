#pragma once

// Private header: lives in src/, so code outside the library cannot include it.

#include "axon/shape.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace axon::detail {

/// The raw numbers. Several TensorImpls (views) can share one Storage.
struct Storage {
    std::vector<float> data;
};

/// How one tensor looks at a Storage. Phase 3 adds grad and grad_fn here.
struct TensorImpl {
    std::shared_ptr<Storage> storage;
    Shape shape;
    Strides strides;
    std::size_t offset = 0; // index in storage->data of the element at (0, 0, ...)
};

} // namespace axon::detail
