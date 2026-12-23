#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using axon::NoGradGuard;
using axon::Shape;
using axon::Tensor;

namespace {

// A leaf that requires grad, like a parameter.
Tensor param(Shape shape, std::vector<float> values) {
    Tensor t = Tensor::from_vector(std::move(shape), std::move(values));
    t.set_requires_grad(true);
    return t;
}

} // namespace

// ---- flags ----------------------------------------------------------------

TEST(AutogradFlags, NewTensorIsALeafThatDoesNotRequireGrad) {
    const Tensor t = Tensor::zeros({2});
    EXPECT_TRUE(t.is_leaf());
    EXPECT_FALSE(t.requires_grad());
    EXPECT_FALSE(t.has_grad());
}

TEST(AutogradFlags, SetRequiresGradOnALeaf) {
    Tensor t = Tensor::zeros({2});
    t.set_requires_grad(true);
    EXPECT_TRUE(t.requires_grad());
    EXPECT_TRUE(t.is_leaf());
    t.set_requires_grad(false);
    EXPECT_FALSE(t.requires_grad());
}

TEST(AutogradFlags, RecordedResultsAreNonLeavesThatRequireGrad) {
    const Tensor x = param({2}, {1, 2});
    for (const Tensor& y : {x + Tensor::zeros({2}), -x, axon::sum(x)}) {
        EXPECT_FALSE(y.is_leaf());
        EXPECT_TRUE(y.requires_grad());
        EXPECT_FALSE(y.has_grad());
    }
}

TEST(AutogradFlags, SetRequiresGradOnANonLeafThrows) {
    const Tensor x = param({2}, {1, 2});
    Tensor y = x + x;
    EXPECT_THROW(y.set_requires_grad(false), axon::Error);
    EXPECT_THROW(y.set_requires_grad(true), axon::Error);
}

// ---- recording ------------------------------------------------------------

TEST(AutogradRecording, PlainInputsRecordNothing) {
    const std::size_t before = axon::autograd_live_nodes();
    const Tensor a = Tensor::ones({2});
    const Tensor c = axon::sum(-(a + a));
    EXPECT_TRUE(c.is_leaf());
    EXPECT_FALSE(c.requires_grad());
    EXPECT_EQ(axon::autograd_live_nodes(), before);
}

TEST(AutogradRecording, OneInputThatRequiresGradIsEnough) {
    const Tensor x = param({2}, {1, 2});
    const Tensor y = x + Tensor::ones({2});
    EXPECT_TRUE(y.requires_grad());
    EXPECT_FALSE(y.is_leaf());
}

TEST(AutogradRecording, NoGradGuardRecordsNothing) {
    const Tensor x = param({2}, {1, 2});
    const std::size_t before = axon::autograd_live_nodes();
    const NoGradGuard no_grad;
    for (const Tensor& y : {x + x, -x, axon::sum(x), x + 1.0f}) {
        EXPECT_TRUE(y.is_leaf());
        EXPECT_FALSE(y.requires_grad());
    }
    EXPECT_EQ(axon::autograd_live_nodes(), before);
}

// ---- gradients ------------------------------------------------------------

TEST(AutogradBackward, SumGivesOnes) {
    const Tensor x = param({2, 3}, {1, 2, 3, 4, 5, 6});
    axon::sum(x).backward();
    EXPECT_EQ(x.grad().shape(), (Shape{2, 3}));
    EXPECT_EQ(x.grad().to_vector(), std::vector<float>(6, 1.0f));
}

TEST(AutogradBackward, AddGivesOnesToBothInputs) {
    const Tensor a = param({2, 2}, {1, 2, 3, 4});
    const Tensor b = param({2, 2}, {5, 6, 7, 8});
    axon::sum(a + b).backward();
    EXPECT_EQ(a.grad().to_vector(), std::vector<float>(4, 1.0f));
    EXPECT_EQ(b.grad().to_vector(), std::vector<float>(4, 1.0f));
    // Add hands the same gradient to both inputs; the stored gradients are still separate.
    EXPECT_FALSE(a.grad().shares_storage_with(b.grad()));
}

TEST(AutogradBackward, NegGivesMinusOnes) {
    const Tensor a = param({3}, {1, 2, 3});
    axon::sum(-a).backward();
    EXPECT_EQ(a.grad().to_vector(), (std::vector<float>{-1, -1, -1}));
}

TEST(AutogradBackward, BroadcastInputGetsColumnSums) {
    const Tensor a = param({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor b = param({3}, {10, 20, 30});
    axon::sum(a + b).backward();
    EXPECT_EQ(a.grad().shape(), (Shape{2, 3}));
    EXPECT_EQ(a.grad().to_vector(), std::vector<float>(6, 1.0f));
    // Each element of b was added to both rows.
    EXPECT_EQ(b.grad().shape(), (Shape{3}));
    EXPECT_EQ(b.grad().to_vector(), (std::vector<float>{2, 2, 2}));
}

TEST(AutogradBackward, SizeOneDimensionsAreSummedWithKeepdim) {
    const Tensor col = param({2, 1}, {1, 2});
    const Tensor row = param({1, 3}, {10, 20, 30});
    axon::sum(col + row).backward(); // (2, 3)
    EXPECT_EQ(col.grad().shape(), (Shape{2, 1}));
    EXPECT_EQ(col.grad().to_vector(), (std::vector<float>{3, 3}));
    EXPECT_EQ(row.grad().shape(), (Shape{1, 3}));
    EXPECT_EQ(row.grad().to_vector(), (std::vector<float>{2, 2, 2}));
}

TEST(AutogradBackward, RankZeroInputs) {
    const Tensor x = param({}, {5});
    x.backward(); // a rank-0 leaf is its own loss
    EXPECT_EQ(x.grad().shape(), (Shape{}));
    EXPECT_EQ(x.grad().item(), 1.0f);

    const Tensor s = param({}, {1});
    const Tensor a = param({2, 3}, {1, 2, 3, 4, 5, 6});
    axon::sum(a + s).backward(); // s is broadcast to all 6 positions
    EXPECT_EQ(s.grad().shape(), (Shape{}));
    EXPECT_EQ(s.grad().item(), 6.0f);
}

TEST(AutogradBackward, SizeZeroDimension) {
    const Tensor a = param({0, 3}, {});
    const Tensor b = param({3}, {1, 2, 3});
    axon::sum(a + b).backward(); // no elements, so the loss is 0 and nothing depends on b
    EXPECT_EQ(a.grad().shape(), (Shape{0, 3}));
    EXPECT_EQ(b.grad().to_vector(), (std::vector<float>{0, 0, 0}));
}

TEST(AutogradBackward, ScalarOperatorForms) {
    Tensor x = param({2}, {1, 2});
    axon::sum(x + 1.0f).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{1, 1}));
    x.zero_grad();
    axon::sum(1.0f + x).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{1, 1}));
}

TEST(AutogradBackward, ReusedTensorGetsSummedGradient) {
    const Tensor x = param({2}, {1, 2});
    axon::sum(x + x).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{2, 2}));
}

TEST(AutogradBackward, DiamondGraph) {
    // y is used on three paths: loss = sum((y + x) + (-y) + y) with y = x + x, i.e. 3x.
    const Tensor x = param({2}, {1, 2});
    const Tensor y = x + x;
    const Tensor left = y + x;
    const Tensor right = -y;
    axon::sum(left + right + y).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{3, 3}));
}

TEST(AutogradBackward, OnlyLeavesThatRequireGradStoreGradients) {
    const Tensor x = param({2}, {1, 2});
    const Tensor c = Tensor::ones({2});
    const Tensor y = x + c;
    axon::sum(y).backward();
    EXPECT_TRUE(x.has_grad());
    EXPECT_FALSE(c.has_grad()); // a leaf that does not require grad
    EXPECT_FALSE(y.has_grad()); // a non-leaf (D16)
    EXPECT_THROW(static_cast<void>(c.grad()), axon::Error);
}

TEST(AutogradBackward, RepeatedBackwardAccumulatesUntilZeroGrad) {
    Tensor x = param({2}, {1, 2});
    const Tensor loss = axon::sum(x + x);
    loss.backward();
    loss.backward(); // the graph is kept, and the gradients add up (D16)
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{4, 4}));

    x.zero_grad();
    EXPECT_FALSE(x.has_grad());
    loss.backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{2, 2}));
}

TEST(AutogradBackward, NeedsExactlyOneElement) {
    const Tensor x = param({2}, {1, 2});
    EXPECT_THROW((x + x).backward(), axon::ShapeError);
    EXPECT_THROW(param({0}, {}).backward(), axon::ShapeError);
}

TEST(AutogradBackward, NeedsRequiresGrad) {
    EXPECT_THROW(axon::sum(Tensor::ones({2})).backward(), axon::Error);
}

// ---- sub and mul ----------------------------------------------------------

TEST(AutogradBackward, SubGivesPlusAndMinusOnes) {
    const Tensor a = param({2}, {1, 2});
    const Tensor b = param({2}, {5, 7});
    axon::sum(a - b).backward();
    EXPECT_EQ(a.grad().to_vector(), (std::vector<float>{1, 1}));
    EXPECT_EQ(b.grad().to_vector(), (std::vector<float>{-1, -1}));
}

TEST(AutogradBackward, MulGivesEachInputTheOther) {
    const Tensor a = param({3}, {1, 2, 3});
    const Tensor b = param({3}, {4, 5, 6});
    axon::sum(a * b).backward();
    EXPECT_EQ(a.grad().to_vector(), (std::vector<float>{4, 5, 6}));
    EXPECT_EQ(b.grad().to_vector(), (std::vector<float>{1, 2, 3}));
}

TEST(AutogradBackward, SquareGivesTwiceTheInput) {
    const Tensor x = param({3}, {1, -2, 3});
    axon::sum(x * x).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{2, -4, 6}));
}

TEST(AutogradBackward, BroadcastMulSumsOverRepeatedPositions) {
    // col * row is the (2, 3) outer product col[i] * row[j].
    const Tensor col = param({2, 1}, {1, 2});
    const Tensor row = param({1, 3}, {10, 20, 30});
    axon::sum(col * row).backward();
    // d/dcol[i] = sum over j of row[j] = 60; d/drow[j] = sum over i of col[i] = 3.
    EXPECT_EQ(col.grad().shape(), (Shape{2, 1}));
    EXPECT_EQ(col.grad().to_vector(), (std::vector<float>{60, 60}));
    EXPECT_EQ(row.grad().shape(), (Shape{1, 3}));
    EXPECT_EQ(row.grad().to_vector(), (std::vector<float>{3, 3, 3}));
}

TEST(AutogradBackward, ScalarMulAndSubForms) {
    Tensor x = param({2}, {1, 2});
    axon::sum(2.0f * x).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{2, 2}));
    x.zero_grad();
    axon::sum(x * 2.0f).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{2, 2}));
    x.zero_grad();
    axon::sum(1.0f - x).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{-1, -1}));
    x.zero_grad();
    axon::sum(x - 1.0f).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{1, 1}));
}

TEST(AutogradBackward, ChainRuleThroughMulAndSub) {
    // loss = sum((x * y - x) * y) = sum(x * y^2 - x * y), so
    // d/dx = y^2 - y and d/dy = 2 * x * y - x.
    const Tensor x = param({2}, {1, 2});
    const Tensor y = param({2}, {3, 4});
    axon::sum((x * y - x) * y).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{6, 12}));
    EXPECT_EQ(y.grad().to_vector(), (std::vector<float>{5, 14}));
}

// ---- sum along a dimension, and mean --------------------------------------

TEST(AutogradBackward, SumAlongADimSendsEachOutputGradientToItsGroup) {
    // The weights give each output element a different gradient.
    Tensor x = param({2, 3}, {1, 2, 3, 4, 5, 6});
    axon::sum(axon::sum(x, 0) * Tensor::from_vector({3}, {1, 2, 3})).backward();
    EXPECT_EQ(x.grad().shape(), (Shape{2, 3}));
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{1, 2, 3, 1, 2, 3}));

    x.zero_grad();
    axon::sum(axon::sum(x, 1) * Tensor::from_vector({2}, {10, 20})).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{10, 10, 10, 20, 20, 20}));

    x.zero_grad();
    axon::sum(axon::sum(x, 1, true) * Tensor::from_vector({2, 1}, {10, 20})).backward();
    EXPECT_EQ(x.grad().shape(), (Shape{2, 3}));
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{10, 10, 10, 20, 20, 20}));
}

TEST(AutogradBackward, MeanDividesByTheNumberOfElements) {
    const Tensor x = param({2, 2}, {1, 2, 3, 4});
    axon::mean(x).backward();
    EXPECT_EQ(x.grad().shape(), (Shape{2, 2}));
    EXPECT_EQ(x.grad().to_vector(), std::vector<float>(4, 0.25f));

    const Tensor s = param({}, {5}); // rank 0: the mean of one element is that element
    axon::mean(s).backward();
    EXPECT_EQ(s.grad().shape(), (Shape{}));
    EXPECT_EQ(s.grad().item(), 1.0f);
}

TEST(AutogradBackward, MeanAlongADimDividesByTheSizeOfThatDim) {
    Tensor x = param({2, 3}, {1, 2, 3, 4, 5, 6});
    axon::sum(axon::mean(x, 0) * Tensor::from_vector({3}, {2, 4, 6})).backward(); // groups of 2
    EXPECT_EQ(x.grad().shape(), (Shape{2, 3}));
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{1, 2, 3, 1, 2, 3}));

    x.zero_grad();
    axon::sum(axon::mean(x, 1, true) * Tensor::from_vector({2, 1}, {3, 6})).backward(); // of 3
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{1, 1, 1, 2, 2, 2}));
}

TEST(AutogradBackward, ReductionsOfSizeZeroInputsGiveEmptyGradients) {
    Tensor x = param({2, 0}, {});
    const auto expect_empty_grad = [&x](const Tensor& loss) {
        x.zero_grad();
        loss.backward();
        EXPECT_EQ(x.grad().shape(), (Shape{2, 0}));
    };
    expect_empty_grad(axon::mean(x));
    for (const std::size_t dim : {std::size_t{0}, std::size_t{1}}) {
        for (const bool keepdim : {false, true}) {
            expect_empty_grad(axon::sum(axon::sum(x, dim, keepdim)));
            expect_empty_grad(axon::sum(axon::mean(x, dim, keepdim)));
        }
    }
}

TEST(AutogradRecording, ReductionAlongAnInvalidDimStillThrowsIndexError) {
    const Tensor x = param({2, 3}, {1, 2, 3, 4, 5, 6});
    const std::size_t before = axon::autograd_live_nodes();
    EXPECT_THROW(static_cast<void>(axon::sum(x, 2)), axon::IndexError);
    EXPECT_THROW(static_cast<void>(axon::mean(x, 2)), axon::IndexError);
    EXPECT_EQ(axon::autograd_live_nodes(), before);
}

// ---- relu -----------------------------------------------------------------

TEST(AutogradBackward, ReluPassesTheGradientOnlyWhereTheInputIsPositive) {
    const Tensor x = param({2, 3}, {-2, 0, 3, 4, -5, 0});
    const Tensor w = Tensor::from_vector({2, 3}, {10, 20, 30, 40, 50, 60});
    axon::sum(axon::relu(x) * w).backward();
    EXPECT_EQ(x.grad().shape(), (Shape{2, 3}));
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{0, 0, 30, 40, 0, 0})); // 0 at x == 0 (D19)
}

TEST(AutogradBackward, ReluBlocksAnInfiniteGradient) {
    // A 0/1 mask would compute 0 * inf = NaN for the first two elements.
    const float inf = std::numeric_limits<float>::infinity();
    const Tensor x = param({3}, {-1, 0, 1});
    axon::sum(axon::relu(x) * Tensor::full({3}, inf)).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{0, 0, inf}));
}

TEST(AutogradBackward, ReluPassesTheGradientWhereTheInputIsNaN) {
    const Tensor x = param({2}, {std::numeric_limits<float>::quiet_NaN(), -1});
    axon::sum(axon::relu(x) * 3.0f).backward();
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{3, 0}));
}

TEST(AutogradBackward, ReluOfRankZeroAndSizeZeroInputs) {
    const Tensor s = param({}, {2});
    axon::relu(s).backward();
    EXPECT_EQ(s.grad().shape(), (Shape{}));
    EXPECT_EQ(s.grad().item(), 1.0f);

    const Tensor empty = param({2, 0}, {});
    axon::sum(axon::relu(empty)).backward();
    EXPECT_EQ(empty.grad().shape(), (Shape{2, 0}));
}

// ---- matmul ---------------------------------------------------------------

TEST(AutogradBackward, MatmulGivesEachInputAProductWithTheOther) {
    const Tensor a = param({2, 2}, {1, 2, 3, 4});
    const Tensor b = param({2, 2}, {5, 6, 7, 8});
    axon::sum(axon::matmul(a, b)).backward();
    EXPECT_EQ(a.grad().to_vector(), (std::vector<float>{11, 15, 11, 15})); // row sums of b
    EXPECT_EQ(b.grad().to_vector(), (std::vector<float>{4, 4, 6, 6}));     // column sums of a
}

TEST(AutogradBackward, MatmulOfATensorWithItselfSumsBothGradients) {
    const Tensor x = param({2, 2}, {1, 2, 3, 4});
    axon::sum(axon::matmul(x, x)).backward();
    // As the left input {3, 7, 3, 7}, as the right input {4, 4, 6, 6}.
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{7, 11, 9, 13}));
}

TEST(AutogradBackward, MatmulWithANonContiguousLeaf) {
    // Transposed before it is marked, so this view is itself the leaf: [[1, 2], [3, 4]].
    Tensor a = Tensor::from_vector({2, 2}, {1, 3, 2, 4}).transpose(0, 1);
    a.set_requires_grad(true);
    ASSERT_FALSE(a.is_contiguous());
    const Tensor b = param({2, 2}, {5, 6, 7, 8});
    axon::sum(axon::matmul(a, b)).backward();
    EXPECT_EQ(a.grad().to_vector(), (std::vector<float>{11, 15, 11, 15}));
    EXPECT_EQ(b.grad().to_vector(), (std::vector<float>{4, 4, 6, 6}));
}

TEST(AutogradBackward, MatmulWithOnlyOneInputThatRequiresGrad) {
    const Tensor plain = Tensor::from_vector({2, 2}, {1, 2, 3, 4});
    const Tensor right = param({2, 2}, {5, 6, 7, 8});
    axon::sum(axon::matmul(plain, right)).backward();
    EXPECT_EQ(right.grad().to_vector(), (std::vector<float>{4, 4, 6, 6}));
    EXPECT_FALSE(plain.has_grad());

    const Tensor left = param({2, 2}, {1, 2, 3, 4});
    axon::sum(axon::matmul(left, plain)).backward();
    EXPECT_EQ(left.grad().to_vector(), (std::vector<float>{3, 7, 3, 7})); // row sums of plain
    EXPECT_FALSE(plain.has_grad());
}

TEST(AutogradBackward, MatmulOfEmptyInputs) {
    // Inner size 0: the product is (2, 3) zeros, and neither input has any elements.
    const Tensor a = param({2, 0}, {});
    const Tensor b = param({0, 3}, {});
    axon::sum(axon::matmul(a, b)).backward();
    EXPECT_EQ(a.grad().shape(), (Shape{2, 0}));
    EXPECT_EQ(b.grad().shape(), (Shape{0, 3}));

    // Outer size 0: the product has no elements, so nothing depends on d.
    const Tensor c = param({0, 3}, {});
    const Tensor d = param({3, 2}, {1, 2, 3, 4, 5, 6});
    axon::sum(axon::matmul(c, d)).backward();
    EXPECT_EQ(c.grad().shape(), (Shape{0, 3}));
    EXPECT_EQ(d.grad().shape(), (Shape{3, 2}));
    EXPECT_EQ(d.grad().to_vector(), std::vector<float>(6, 0.0f));
}

TEST(AutogradRecording, MatmulShapeErrorsStillThrow) {
    const Tensor x = param({2, 3}, {1, 2, 3, 4, 5, 6});
    const std::size_t before = axon::autograd_live_nodes();
    EXPECT_THROW(static_cast<void>(axon::matmul(x, x)), axon::ShapeError); // inner sizes 3 and 2
    EXPECT_THROW(static_cast<void>(axon::matmul(x, Tensor::ones({3}))), axon::ShapeError); // rank
    EXPECT_EQ(axon::autograd_live_nodes(), before);
    // The guard inside matmul also ends when an exception leaves it.
    EXPECT_TRUE(axon::is_grad_enabled());
}

// ---- writes (D17) ---------------------------------------------------------

TEST(AutogradSet, ThrowsWhileRecording) {
    Tensor x = param({2}, {1, 2});
    EXPECT_THROW(x.set({0}, 5.0f), axon::Error);
    EXPECT_EQ(x.at({0}), 1.0f);
}

TEST(AutogradSet, WorksUnderNoGradGuard) {
    Tensor x = param({2}, {1, 2});
    {
        const NoGradGuard no_grad;
        x.set({0}, 5.0f);
    }
    EXPECT_EQ(x.at({0}), 5.0f);
}

// ---- graph lifetime -------------------------------------------------------

TEST(AutogradMemory, GraphIsFreedWithItsLastTensor) {
    const std::size_t before = axon::autograd_live_nodes();
    const Tensor x = param({2}, {1, 2});
    {
        const Tensor y = x + x;              // AddNode
        const Tensor loss = axon::sum(-y);   // NegNode, SumNode
        EXPECT_EQ(axon::autograd_live_nodes(), before + 3);
        loss.backward();
        EXPECT_EQ(axon::autograd_live_nodes(), before + 3); // backward builds no graph (D16)
    }
    EXPECT_EQ(axon::autograd_live_nodes(), before);
    // The leaf and its gradient outlive the graph.
    EXPECT_EQ(x.grad().to_vector(), (std::vector<float>{-2, -2}));
}

TEST(AutogradMemory, LongChainBackPropagates) {
    const std::size_t before = axon::autograd_live_nodes();
    const Tensor x = param({}, {0});
    {
        Tensor y = x;
        for (int i = 0; i < 1000; ++i) {
            y = y + x;
        }
        y.backward(); // the traversal is iterative, so depth does not matter
    }
    EXPECT_EQ(x.grad().item(), 1001.0f);
    EXPECT_EQ(axon::autograd_live_nodes(), before);
}
