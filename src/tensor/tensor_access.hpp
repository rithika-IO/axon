#pragma once

// Private header: lives in src/. Only the library, the CLI and the tests may include it (D39).

#include "axon/tensor.hpp"

#include <memory>
#include <utility>

namespace axon::detail {

struct TensorImpl;

/// The one way for library internals (the autograd engine and nodes) to reach a Tensor's
/// private impl, or to wrap an impl in a Tensor. Tensor declares this struct a friend, so its
/// constructor can stay private for everyone else.
struct TensorAccess {
    [[nodiscard]] static const std::shared_ptr<TensorImpl>& impl(const Tensor& t) noexcept {
        return t.impl_;
    }

    [[nodiscard]] static Tensor from_impl(std::shared_ptr<TensorImpl> impl) {
        return Tensor{std::move(impl)};
    }
};

} // namespace axon::detail
