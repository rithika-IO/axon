#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/loss.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "support/gradcheck.hpp"

using axon::Generator;
using axon::Shape;
using axon::softmax_cross_entropy;
using axon::Tensor;
using axon::test::gradcheck;

namespace {

using Labels = std::vector<std::size_t>;

} // namespace

// ---- values ---------------------------------------------------------------

TEST(SoftmaxCrossEntropy, EqualLogitsGiveTheLogOfTheClassCount) {
    const Tensor loss = softmax_cross_entropy(Tensor::zeros({2, 10}), {3, 7});
    EXPECT_EQ(loss.shape(), (Shape{}));
    EXPECT_FLOAT_EQ(loss.item(), std::log(10.0f));
}

TEST(SoftmaxCrossEntropy, HugeLogitsStayFinite) {
    // exp(1000) alone would overflow, even in double.
    const Tensor logits = Tensor::from_vector({1, 2}, {1000, 0});
    EXPECT_EQ(softmax_cross_entropy(logits, {0}).item(), 0.0f);
    EXPECT_EQ(softmax_cross_entropy(logits, {1}).item(), 1000.0f);
}

TEST(SoftmaxCrossEntropy, AddingAConstantToARowChangesNothing) {
    const Tensor logits = Tensor::from_vector({2, 3}, {1, 2, 3, -1, 0, 4});
    const Tensor shifted = Tensor::from_vector({2, 3}, {101, 102, 103, -1, 0, 4});
    const Labels labels{0, 2};
    EXPECT_FLOAT_EQ(softmax_cross_entropy(shifted, labels).item(),
                    softmax_cross_entropy(logits, labels).item());
}

TEST(SoftmaxCrossEntropy, IsTheMeanOverTheRows) {
    const Tensor both = Tensor::from_vector({2, 2}, {1000, 0, 0, 0});
    // Row 0 has loss 1000 and row 1 has loss ln(2).
    EXPECT_FLOAT_EQ(softmax_cross_entropy(both, {1, 0}).item(), (1000.0f + std::log(2.0f)) / 2.0f);
}

TEST(SoftmaxCrossEntropy, NonContiguousLogits) {
    // The transpose is {{1000, 0}, {0, 1000}}, so each row is certain of its label.
    const Tensor logits = Tensor::from_vector({2, 2}, {1000, 0, 0, 1000}).transpose(0, 1);
    EXPECT_EQ(softmax_cross_entropy(logits, {0, 1}).item(), 0.0f);
    const Tensor wide = Tensor::from_vector({3, 1}, {0, 1000, 0}).transpose(0, 1); // (1, 3)
    EXPECT_EQ(softmax_cross_entropy(wide, {1}).item(), 0.0f);
}

TEST(SoftmaxCrossEntropy, NaNLogitGivesNaNLoss) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // Wherever the NaN is, also when it is not the label's logit.
    EXPECT_TRUE(std::isnan(
        softmax_cross_entropy(Tensor::from_vector({1, 3}, {nan, 1, 2}), {2}).item()));
    EXPECT_TRUE(std::isnan(
        softmax_cross_entropy(Tensor::from_vector({1, 3}, {1, 2, nan}), {0}).item()));
}

// ---- gradients ------------------------------------------------------------

TEST(SoftmaxCrossEntropy, GradientIsProbabilitiesMinusOneHotOverBatchSize) {
    Tensor logits = Tensor::zeros({2, 2});
    logits.set_requires_grad(true);
    softmax_cross_entropy(logits, {0, 1}).backward();
    EXPECT_EQ(logits.grad().shape(), (Shape{2, 2}));
    EXPECT_EQ(logits.grad().to_vector(), (std::vector<float>{-0.25f, 0.25f, 0.25f, -0.25f}));
}

TEST(SoftmaxCrossEntropy, Gradcheck) {
    Generator gen{13};
    Tensor logits = Tensor::uniform({4, 3}, -1.0f, 1.0f, gen);
    logits.set_requires_grad(true);
    const Labels labels{0, 2, 1, 2};
    EXPECT_TRUE(gradcheck(
        [labels](const std::vector<Tensor>& xs) { return softmax_cross_entropy(xs[0], labels); },
        {logits}));
    // Scaled, so that the gradient entering the rule is 2 instead of 1.
    EXPECT_TRUE(gradcheck(
        [labels](const std::vector<Tensor>& xs) {
            return softmax_cross_entropy(xs[0], labels) * 2.0f;
        },
        {logits}));
}

TEST(SoftmaxCrossEntropy, RecordsNothingUnderNoGradGuard) {
    Tensor logits = Tensor::zeros({2, 2});
    logits.set_requires_grad(true);
    const std::size_t before = axon::autograd_live_nodes();
    const axon::NoGradGuard no_grad;
    EXPECT_FALSE(softmax_cross_entropy(logits, {0, 1}).requires_grad());
    EXPECT_EQ(axon::autograd_live_nodes(), before);
}

// ---- errors ---------------------------------------------------------------

TEST(SoftmaxCrossEntropy, WrongShapesThrowShapeError) {
    const auto loss = [](const Shape& shape, const Labels& labels) {
        static_cast<void>(softmax_cross_entropy(Tensor::zeros(shape), labels));
    };
    EXPECT_THROW(loss({3}, {0}), axon::ShapeError);          // rank 1
    EXPECT_THROW(loss({}, {0}), axon::ShapeError);           // rank 0
    EXPECT_THROW(loss({1, 2, 3}, {0}), axon::ShapeError);    // rank 3
    EXPECT_THROW(loss({0, 3}, {}), axon::ShapeError);        // empty batch
    EXPECT_THROW(loss({2, 3}, {0}), axon::ShapeError);       // too few labels
    EXPECT_THROW(loss({2, 3}, {0, 1, 2}), axon::ShapeError); // too many labels
}

TEST(SoftmaxCrossEntropy, LabelOutOfRangeThrowsIndexErrorNamingRowLabelAndClasses) {
    try {
        static_cast<void>(softmax_cross_entropy(Tensor::zeros({2, 3}), {0, 5}));
        FAIL() << "expected axon::IndexError";
    } catch (const axon::IndexError& e) {
        const std::string message = e.what();
        for (const char* part : {"row 1", "label 5", "3 classes"}) {
            EXPECT_NE(message.find(part), std::string::npos) << message;
        }
    }
    // The first label that is out of range, and no classes at all.
    EXPECT_THROW(static_cast<void>(softmax_cross_entropy(Tensor::zeros({1, 3}), {3})),
                 axon::IndexError);
    EXPECT_THROW(static_cast<void>(softmax_cross_entropy(Tensor::zeros({1, 0}), {0})),
                 axon::IndexError);
}
