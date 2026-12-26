#include "autograd/engine.hpp"

#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "autograd/node.hpp"
#include "tensor/tensor_access.hpp"
#include "tensor/tensor_impl.hpp"

namespace axon::detail {

namespace {

// Every tensor reachable from `root` through grad_fn, following only inputs that require
// grad, ordered so that each tensor comes after all of its inputs (a topological order).
//
// This is a depth-first search that adds a tensor once all its inputs are added. It uses an
// explicit stack of frames instead of recursion, so a long chain of operations cannot
// overflow the call stack.
std::vector<TensorImpl*> topological_order(TensorImpl* root) {
    struct Frame {
        TensorImpl* impl;
        std::size_t next_input; // the input of impl->grad_fn to visit next
    };

    std::vector<TensorImpl*> order;
    std::unordered_set<const TensorImpl*> visited;
    std::vector<Frame> stack;
    visited.insert(root);
    stack.push_back(Frame{root, 0});

    while (!stack.empty()) {
        Frame& top = stack.back();
        const Node* node = top.impl->grad_fn.get();
        if (node != nullptr && top.next_input < node->inputs.size()) {
            TensorImpl* input = node->inputs[top.next_input].get();
            // Advance before push_back: push_back may move the frames to new memory, and
            // `top` would then refer to freed memory.
            ++top.next_input;
            if (input->requires_grad && visited.insert(input).second) {
                stack.push_back(Frame{input, 0});
            }
        } else {
            // All inputs are in `order` already (or need no gradient), so this one can follow.
            order.push_back(top.impl);
            stack.pop_back();
        }
    }
    return order;
}

// Adds `grad` to the gradient waiting for `impl`: gradients that reach the same tensor
// along several paths are summed.
void accumulate(std::unordered_map<const TensorImpl*, Tensor>& pending, const TensorImpl* impl,
                const Tensor& grad) {
    const auto [it, inserted] = pending.try_emplace(impl, grad);
    if (!inserted) {
        it->second = axon::add(it->second, grad);
    }
}

} // namespace

bool should_record(std::initializer_list<Tensor> inputs) noexcept {
    if (!is_grad_enabled()) {
        return false;
    }
    for (const Tensor& input : inputs) {
        if (input.requires_grad()) {
            return true;
        }
    }
    return false;
}

void attach(const Tensor& output, std::shared_ptr<Node> node,
            std::initializer_list<Tensor> inputs) {
    for (const Tensor& input : inputs) {
        node->inputs.push_back(TensorAccess::impl(input));
    }
    const std::shared_ptr<TensorImpl>& impl = TensorAccess::impl(output);
    impl->requires_grad = true;
    impl->grad_fn = std::move(node);
}

void reject_if_recording(const char* op, std::initializer_list<Tensor> inputs) {
    if (!should_record(inputs)) {
        return;
    }
    std::string shapes;
    for (const Tensor& input : inputs) {
        shapes += (shapes.empty() ? "" : " and ") + shape_to_string(input.shape());
    }
    throw Error(std::string(op) + ": has no gradient rule yet, but an input requires grad " +
                "(input shapes " + shapes + "); call it under axon::NoGradGuard or on tensors " +
                "that do not require grad (D18)");
}

Tensor sum_to(const Tensor& grad, const Shape& shape) {
    Tensor result = grad;
    // Broadcasting aligns shapes from the right, so extra dimensions are at the front.
    while (result.rank() > shape.size()) {
        result = axon::sum(result, 0);
    }
    for (std::size_t dim = 0; dim < shape.size(); ++dim) {
        if (shape[dim] == 1 && result.shape()[dim] != 1) {
            result = axon::sum(result, dim, true);
        }
    }
    return result;
}

void run_backward(const std::shared_ptr<TensorImpl>& root) {
    const NoGradGuard no_grad; // computing gradients records nothing (D16)

    const std::vector<TensorImpl*> order = topological_order(root.get());

    // The gradient waiting for each tensor. The raw pointers stay valid: the graph owns every
    // tensor in it, and `root` keeps the graph alive.
    std::unordered_map<const TensorImpl*, Tensor> pending;
    pending.try_emplace(root.get(), Tensor::ones(root->shape));

    // From the root towards the leaves: every tensor's gradient is complete before it is
    // used, because everything that consumes the tensor comes later in `order`.
    for (std::size_t i = order.size(); i > 0; --i) {
        TensorImpl* impl = order[i - 1];
        const auto found = pending.find(impl);
        if (found == pending.end()) {
            continue; // not reached by any gradient (cannot happen in a well-formed graph)
        }
        const Tensor grad = found->second;
        pending.erase(found); // no longer needed, so free it early

        if (impl->grad_fn != nullptr) {
            const Node& node = *impl->grad_fn;
            const InputGrads input_grads = node.backward(grad);
            for (std::size_t k = 0; k < node.inputs.size(); ++k) {
                if (node.needs_grad(k)) {
                    // value() throws if a rule left out a gradient that is needed (D38).
                    accumulate(pending, node.inputs[k].get(), input_grads[k].value());
                }
            }
        } else if (impl->requires_grad) {
            // A leaf: store or add (D16). The first store is a copy, so a leaf's gradient never
            // shares storage with another tensor (add, for example, hands the same gradient to
            // both of its inputs).
            if (impl->grad.has_value()) {
                impl->grad = axon::add(*impl->grad, grad);
            } else {
                impl->grad = grad.clone();
            }
        }
    }
}

} // namespace axon::detail
