#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using axon::Shape;
using axon::Tensor;

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

} // namespace

// ---- binary, same shape ---------------------------------------------------

TEST(OpsBinary, SameShapeAddSubMulDiv) {
    const Tensor a = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor b = Tensor::from_vector({2, 3}, {2, 2, 2, 4, 4, 4});

    const Tensor sum = axon::add(a, b);
    EXPECT_EQ(sum.shape(), (Shape{2, 3}));
    EXPECT_EQ(sum.to_vector(), (std::vector<float>{3, 4, 5, 8, 9, 10}));
    EXPECT_EQ(axon::sub(a, b).to_vector(), (std::vector<float>{-1, 0, 1, 0, 1, 2}));
    EXPECT_EQ(axon::mul(a, b).to_vector(), (std::vector<float>{2, 4, 6, 16, 20, 24}));
    EXPECT_EQ(axon::div(a, b).to_vector(), (std::vector<float>{0.5f, 1, 1.5f, 1, 1.25f, 1.5f}));
}

TEST(OpsBinary, OperatorsMatchFunctions) {
    const Tensor a = Tensor::from_vector({3}, {1, 2, 3});
    const Tensor b = Tensor::from_vector({3}, {4, 8, 16});
    EXPECT_EQ((a + b).to_vector(), axon::add(a, b).to_vector());
    EXPECT_EQ((a - b).to_vector(), axon::sub(a, b).to_vector());
    EXPECT_EQ((a * b).to_vector(), axon::mul(a, b).to_vector());
    EXPECT_EQ((a / b).to_vector(), axon::div(a, b).to_vector());
    EXPECT_EQ((-a).to_vector(), axon::neg(a).to_vector());
}

TEST(OpsBinary, NonContiguousInput) {
    // Transposing (3, 2) {0..5} gives a (2, 3) view reading {0, 2, 4, 1, 3, 5}.
    const Tensor t = Tensor::from_vector({3, 2}, {0, 1, 2, 3, 4, 5}).transpose(0, 1);
    ASSERT_FALSE(t.is_contiguous());
    const Tensor c = Tensor::from_vector({2, 3}, {10, 20, 30, 40, 50, 60});
    const Tensor r = t + c;
    EXPECT_EQ(r.shape(), (Shape{2, 3}));
    EXPECT_EQ(r.to_vector(), (std::vector<float>{10, 22, 34, 41, 53, 65}));
}

TEST(OpsBinary, ResultIsContiguousAndSharesNoStorage) {
    const Tensor a = Tensor::from_vector({2, 2}, {1, 2, 3, 4});
    const Tensor b = Tensor::zeros({2, 2});

    const Tensor sum = a + b;
    EXPECT_TRUE(sum.is_contiguous());
    EXPECT_FALSE(sum.shares_storage_with(a));
    EXPECT_FALSE(sum.shares_storage_with(b));

    const Tensor activated = axon::relu(a);
    EXPECT_TRUE(activated.is_contiguous());
    EXPECT_FALSE(activated.shares_storage_with(a));
}

// ---- broadcasting ---------------------------------------------------------

TEST(OpsBroadcast, MatrixPlusVector) {
    const Tensor m = Tensor::from_vector({2, 3}, {0, 1, 2, 3, 4, 5});
    const Tensor v = Tensor::from_vector({3}, {10, 20, 30});
    const Tensor r = m + v;
    EXPECT_EQ(r.shape(), (Shape{2, 3}));
    EXPECT_EQ(r.to_vector(), (std::vector<float>{10, 21, 32, 13, 24, 35}));
}

TEST(OpsBroadcast, ColumnTimesRowIsOuterProduct) {
    const Tensor column = Tensor::from_vector({2, 1}, {1, 2});
    const Tensor row = Tensor::from_vector({1, 3}, {3, 4, 5});
    const Tensor r = column * row;
    EXPECT_EQ(r.shape(), (Shape{2, 3}));
    EXPECT_EQ(r.to_vector(), (std::vector<float>{3, 4, 5, 6, 8, 10}));
}

TEST(OpsBroadcast, RankZeroPlusMatrix) {
    const Tensor scalar = Tensor::from_vector({}, {5});
    const Tensor m = Tensor::from_vector({2, 2}, {1, 2, 3, 4});
    const Tensor r = scalar + m;
    EXPECT_EQ(r.shape(), (Shape{2, 2}));
    EXPECT_EQ(r.to_vector(), (std::vector<float>{6, 7, 8, 9}));
}

TEST(OpsBroadcast, RankZeroPlusRankZeroIsRankZero) {
    const Tensor r = Tensor::from_vector({}, {2}) + Tensor::from_vector({}, {3});
    EXPECT_EQ(r.rank(), 0U);
    EXPECT_EQ(r.item(), 5.0f);
}

TEST(OpsBroadcast, SizeZeroDimension) {
    const Tensor r = Tensor::zeros({0, 3}) + Tensor::ones({3});
    EXPECT_EQ(r.shape(), (Shape{0, 3}));
    EXPECT_EQ(r.numel(), 0U);
    EXPECT_TRUE(r.to_vector().empty());
}

TEST(OpsBroadcast, IncompatibleShapesThrowShapeErrorNamingBoth) {
    const Tensor a = Tensor::zeros({2, 3});
    const Tensor b = Tensor::zeros({4});
    try {
        static_cast<void>(a + b);
        FAIL() << "expected axon::ShapeError";
    } catch (const axon::ShapeError& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("(2, 3)"), std::string::npos) << message;
        EXPECT_NE(message.find("(4)"), std::string::npos) << message;
    }
}

// ---- scalar operands ------------------------------------------------------

TEST(OpsScalar, TensorOnTheLeft) {
    const Tensor x = Tensor::from_vector({3}, {1, 2, 4});
    EXPECT_EQ((x + 1.0f).to_vector(), (std::vector<float>{2, 3, 5}));
    EXPECT_EQ((x - 1.0f).to_vector(), (std::vector<float>{0, 1, 3}));
    EXPECT_EQ((x * 2.0f).to_vector(), (std::vector<float>{2, 4, 8}));
    EXPECT_EQ((x / 2.0f).to_vector(), (std::vector<float>{0.5f, 1, 2}));
    EXPECT_EQ((x + 1.0f).shape(), (Shape{3}));
}

TEST(OpsScalar, ScalarOnTheLeft) {
    const Tensor x = Tensor::from_vector({3}, {1, 2, 4});
    EXPECT_EQ((1.0f + x).to_vector(), (std::vector<float>{2, 3, 5}));
    EXPECT_EQ((1.0f - x).to_vector(), (std::vector<float>{0, -1, -3}));
    EXPECT_EQ((2.0f * x).to_vector(), (std::vector<float>{2, 4, 8}));
    EXPECT_EQ((2.0f / x).to_vector(), (std::vector<float>{2, 1, 0.5f}));
    EXPECT_EQ((2.0f / x).shape(), (Shape{3}));
}

// ---- unary ----------------------------------------------------------------

TEST(OpsUnary, Neg) {
    const Tensor x = Tensor::from_vector({3}, {1, -2, 0});
    EXPECT_EQ(axon::neg(x).to_vector(), (std::vector<float>{-1, 2, 0}));
}

TEST(OpsUnary, ReluOnNegativeZeroPositiveAndNaN) {
    const Tensor r = axon::relu(Tensor::from_vector({4}, {-1.5f, 0, 2, kNaN}));
    EXPECT_EQ(r.at({0}), 0.0f);
    EXPECT_EQ(r.at({1}), 0.0f);
    EXPECT_EQ(r.at({2}), 2.0f);
    EXPECT_TRUE(std::isnan(r.at({3})));
}

TEST(OpsUnary, ExpOfZeroAndLogOfOne) {
    EXPECT_FLOAT_EQ(axon::exp(Tensor::zeros({})).item(), 1.0f);
    EXPECT_FLOAT_EQ(axon::log(Tensor::ones({})).item(), 0.0f);

    const std::vector<float> values{0.5f, 1.0f, 2.0f};
    const std::vector<float> round_trip =
        axon::log(axon::exp(Tensor::from_vector({3}, values))).to_vector();
    for (std::size_t i = 0; i < values.size(); ++i) {
        EXPECT_FLOAT_EQ(round_trip[i], values[i]);
    }
}

TEST(OpsUnary, RankZeroSizeZeroAndNonContiguous) {
    const Tensor scalar = axon::neg(Tensor::full({}, 3.0f));
    EXPECT_EQ(scalar.rank(), 0U);
    EXPECT_EQ(scalar.item(), -3.0f);

    const Tensor empty = axon::relu(Tensor::zeros({2, 0}));
    EXPECT_EQ(empty.shape(), (Shape{2, 0}));
    EXPECT_EQ(empty.numel(), 0U);

    // Transposed (2, 2) {1, 2, 3, 4} reads {1, 3, 2, 4}.
    const Tensor t = Tensor::from_vector({2, 2}, {1, 2, 3, 4}).transpose(0, 1);
    const Tensor r = -t;
    EXPECT_TRUE(r.is_contiguous());
    EXPECT_EQ(r.to_vector(), (std::vector<float>{-1, -3, -2, -4}));
}

// ---- IEEE 754 special values (D12) ----------------------------------------

TEST(OpsIeee, DivisionByZeroGivesInfinity) {
    Tensor r = Tensor::zeros({});
    EXPECT_NO_THROW(r = 1.0f / Tensor::zeros({}));
    EXPECT_EQ(r.item(), kInf);

    EXPECT_NO_THROW(r = axon::div(Tensor::from_vector({2}, {1, -1}), Tensor::zeros({2})));
    EXPECT_EQ(r.to_vector(), (std::vector<float>{kInf, -kInf}));
}

TEST(OpsIeee, LogOfZeroAndNegative) {
    Tensor r = Tensor::zeros({});
    EXPECT_NO_THROW(r = axon::log(Tensor::from_vector({2}, {0, -1})));
    EXPECT_EQ(r.at({0}), -kInf);
    EXPECT_TRUE(std::isnan(r.at({1})));
}

TEST(OpsIeee, NaNPropagates) {
    const Tensor x = Tensor::from_vector({1}, {kNaN});
    EXPECT_TRUE(std::isnan((x + 1.0f).item()));
    EXPECT_TRUE(std::isnan((x * 0.0f).item()));
    EXPECT_TRUE(std::isnan(axon::exp(x).item()));
}
