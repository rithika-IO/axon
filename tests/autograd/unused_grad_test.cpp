#include "axon/autograd.hpp"
#include "axon/ops.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "autograd/node.hpp"
#include "tensor/tensor_access.hpp"
#include "tensor/tensor_impl.hpp"

using axon::Tensor;
using axon::detail::InputGrads;
using axon::detail::Node;

namespace {

// a = [[1, 2], [3, 4]] and b = [[5, 6], [7, 8]]. For a gradient of ones, a gets
// [[11, 15], [11, 15]] and b gets [[4, 4], [6, 6]].
Tensor make_a() {
    return Tensor::from_vector({2, 2}, {1, 2, 3, 4});
}

Tensor make_b() {
    return Tensor::from_vector({2, 2}, {5, 6, 7, 8});
}

// What the gradient rule of `output` returns for a gradient of ones.
InputGrads run_rule(const Tensor& output) {
    const axon::NoGradGuard no_grad; // as in the engine
    const Node& node = *axon::detail::TensorAccess::impl(output)->grad_fn;
    return node.backward(Tensor::ones(output.shape()));
}

} // namespace

TEST(UnusedGrad, MatmulLeavesTheFirstEntryEmpty) {
    const Tensor a = make_a();
    Tensor b = make_b();
    b.set_requires_grad(true);
    const InputGrads grads = run_rule(axon::matmul(a, b));
    ASSERT_EQ(grads.size(), std::size_t{2});
    EXPECT_FALSE(grads[0].has_value());
    ASSERT_TRUE(grads[1].has_value());
    EXPECT_EQ(grads[1].value().to_vector(), (std::vector<float>{4, 4, 6, 6}));
}

TEST(UnusedGrad, MatmulLeavesTheSecondEntryEmpty) {
    Tensor a = make_a();
    const Tensor b = make_b();
    a.set_requires_grad(true);
    const InputGrads grads = run_rule(axon::matmul(a, b));
    ASSERT_EQ(grads.size(), std::size_t{2});
    ASSERT_TRUE(grads[0].has_value());
    EXPECT_EQ(grads[0].value().to_vector(), (std::vector<float>{11, 15, 11, 15}));
    EXPECT_FALSE(grads[1].has_value());
}

TEST(UnusedGrad, MatmulFillsBothEntriesWhenBothAreNeeded) {
    Tensor a = make_a();
    Tensor b = make_b();
    a.set_requires_grad(true);
    b.set_requires_grad(true);
    const InputGrads grads = run_rule(axon::matmul(a, b));
    ASSERT_EQ(grads.size(), std::size_t{2});
    EXPECT_TRUE(grads[0].has_value());
    EXPECT_TRUE(grads[1].has_value());
}

TEST(UnusedGrad, BackwardStillFillsTheWeight) {
    const Tensor data = make_a();
    Tensor weight = make_b();
    weight.set_requires_grad(true);
    axon::sum(axon::matmul(data, weight)).backward();
    ASSERT_TRUE(weight.has_grad());
    EXPECT_EQ(weight.grad().to_vector(), (std::vector<float>{4, 4, 6, 6}));
    EXPECT_FALSE(data.has_grad());
}
