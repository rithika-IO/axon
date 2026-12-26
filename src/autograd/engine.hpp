#pragma once

// Private header: lives in src/. Only the library, the CLI and the tests may include it (D39).
// The autograd engine: recording operations and running backward(). See
// docs/design/autograd.md.

#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <initializer_list>
#include <memory>
#include <utility>

#include "autograd/node.hpp"
#include "tensor/tensor_impl.hpp"

namespace axon::detail {

/// True when an operation on `inputs` must be recorded: grad mode is enabled and at least
/// one input requires grad.
[[nodiscard]] bool should_record(std::initializer_list<Tensor> inputs) noexcept;

/// Makes `node` the grad_fn of `output`, with `inputs` as the node's inputs, and marks
/// `output` as requiring grad. `output` must be a new result that is not yet in any graph.
void attach(const Tensor& output, std::shared_ptr<Node> node, std::initializer_list<Tensor> inputs);

/// Returns `output`, recorded as NodeT applied to `inputs` when should_record(inputs).
/// The node is allocated only when it is needed. Use it as the last step of an operation:
///     return detail::record<AddNode>(binary_op(a, b, plus), {a, b});
/// Any further arguments go to NodeT's constructor, for rules that need more than the inputs:
///     return detail::record<SumDimNode>(reduce_dim(...), {a}, dim);
template <typename NodeT, typename... Args>
[[nodiscard]] Tensor record(Tensor output, std::initializer_list<Tensor> inputs, Args&&... args) {
    if (should_record(inputs)) {
        attach(output, std::make_shared<NodeT>(std::forward<Args>(args)...), inputs);
    }
    return output;
}

/// D18: throws axon::Error naming `op` when should_record(inputs), for operations that have
/// no gradient rule yet. Call it first in such an operation, before any other work.
void reject_if_recording(const char* op, std::initializer_list<Tensor> inputs);

/// Sums `grad` down to `shape`, the shape of an input that was broadcast to grad's shape:
/// leading dimensions the input did not have are summed away, and dimensions where the
/// input has size 1 are summed with keepdim. Returns `grad` itself when the shapes match.
/// Call only in no-grad mode (inside a gradient rule).
[[nodiscard]] Tensor sum_to(const Tensor& grad, const Shape& shape);

/// The engine behind Tensor::backward(): propagates a gradient of ones from `root` to every
/// leaf that requires grad and that `root` depends on. The caller has checked `root`.
void run_backward(const std::shared_ptr<TensorImpl>& root);

} // namespace axon::detail
