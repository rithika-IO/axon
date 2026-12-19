#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using axon::Shape;
using axon::Tensor;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// The (2, 3) tensor used by most tests:
//   1 5 3
//   4 2 6
Tensor sample() {
    return Tensor::from_vector({2, 3}, {1, 5, 3, 4, 2, 6});
}

// A tensor of this shape holding 0, 1, 2, ... in row-major order.
Tensor iota(const Shape& shape) {
    std::vector<float> values(axon::numel(shape));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i);
    }
    return Tensor::from_vector(shape, std::move(values));
}

} // namespace

// ---- whole tensor ---------------------------------------------------------

TEST(ReduceAll, WholeTensorSumMeanMax) {
    const Tensor x = sample();
    const Tensor s = axon::sum(x);
    EXPECT_EQ(s.shape(), (Shape{}));
    EXPECT_EQ(s.item(), 21.0f);

    const Tensor m = axon::mean(x);
    EXPECT_EQ(m.rank(), 0U);
    EXPECT_FLOAT_EQ(m.item(), 3.5f);

    const Tensor mx = axon::max(x);
    EXPECT_EQ(mx.rank(), 0U);
    EXPECT_EQ(mx.item(), 6.0f);
}

TEST(ReduceAll, RankZeroInputReturnsItsValue) {
    const Tensor scalar = Tensor::full({}, -2.5f);
    EXPECT_EQ(axon::sum(scalar).item(), -2.5f);
    EXPECT_FLOAT_EQ(axon::mean(scalar).item(), -2.5f);
    EXPECT_EQ(axon::max(scalar).item(), -2.5f);
}

// ---- along one dimension --------------------------------------------------

TEST(ReduceDim, SumAlongEachDim) {
    const Tensor x = sample();
    const Tensor d0 = axon::sum(x, 0);
    EXPECT_EQ(d0.shape(), (Shape{3}));
    EXPECT_EQ(d0.to_vector(), (std::vector<float>{5, 7, 9}));
    const Tensor d1 = axon::sum(x, 1);
    EXPECT_EQ(d1.shape(), (Shape{2}));
    EXPECT_EQ(d1.to_vector(), (std::vector<float>{9, 12}));

    const Tensor k0 = axon::sum(x, 0, true);
    EXPECT_EQ(k0.shape(), (Shape{1, 3}));
    EXPECT_EQ(k0.to_vector(), (std::vector<float>{5, 7, 9}));
    const Tensor k1 = axon::sum(x, 1, true);
    EXPECT_EQ(k1.shape(), (Shape{2, 1}));
    EXPECT_EQ(k1.to_vector(), (std::vector<float>{9, 12}));
}

TEST(ReduceDim, MeanAlongEachDim) {
    const Tensor x = sample();
    const Tensor d0 = axon::mean(x, 0);
    EXPECT_EQ(d0.shape(), (Shape{3}));
    EXPECT_FLOAT_EQ(d0.at({0}), 2.5f);
    EXPECT_FLOAT_EQ(d0.at({1}), 3.5f);
    EXPECT_FLOAT_EQ(d0.at({2}), 4.5f);
    const Tensor d1 = axon::mean(x, 1);
    EXPECT_EQ(d1.shape(), (Shape{2}));
    EXPECT_FLOAT_EQ(d1.at({0}), 3.0f);
    EXPECT_FLOAT_EQ(d1.at({1}), 4.0f);

    const Tensor k0 = axon::mean(x, 0, true);
    EXPECT_EQ(k0.shape(), (Shape{1, 3}));
    EXPECT_FLOAT_EQ(k0.at({0, 2}), 4.5f);
    const Tensor k1 = axon::mean(x, 1, true);
    EXPECT_EQ(k1.shape(), (Shape{2, 1}));
    EXPECT_FLOAT_EQ(k1.at({1, 0}), 4.0f);
}

TEST(ReduceDim, MaxAlongEachDim) {
    const Tensor x = sample();
    const Tensor d0 = axon::max(x, 0);
    EXPECT_EQ(d0.shape(), (Shape{3}));
    EXPECT_EQ(d0.to_vector(), (std::vector<float>{4, 5, 6}));
    const Tensor d1 = axon::max(x, 1);
    EXPECT_EQ(d1.shape(), (Shape{2}));
    EXPECT_EQ(d1.to_vector(), (std::vector<float>{5, 6}));

    const Tensor k0 = axon::max(x, 0, true);
    EXPECT_EQ(k0.shape(), (Shape{1, 3}));
    EXPECT_EQ(k0.to_vector(), (std::vector<float>{4, 5, 6}));
    const Tensor k1 = axon::max(x, 1, true);
    EXPECT_EQ(k1.shape(), (Shape{2, 1}));
    EXPECT_EQ(k1.to_vector(), (std::vector<float>{5, 6}));
}

TEST(ReduceDim, ArgmaxAlongEachDim) {
    const Tensor x = sample();
    const Tensor d0 = axon::argmax(x, 0);
    EXPECT_EQ(d0.shape(), (Shape{3}));
    EXPECT_EQ(d0.to_vector(), (std::vector<float>{1, 0, 1}));
    const Tensor d1 = axon::argmax(x, 1);
    EXPECT_EQ(d1.shape(), (Shape{2}));
    EXPECT_EQ(d1.to_vector(), (std::vector<float>{1, 2}));

    const Tensor k0 = axon::argmax(x, 0, true);
    EXPECT_EQ(k0.shape(), (Shape{1, 3}));
    EXPECT_EQ(k0.to_vector(), (std::vector<float>{1, 0, 1}));
    const Tensor k1 = axon::argmax(x, 1, true);
    EXPECT_EQ(k1.shape(), (Shape{2, 1}));
    EXPECT_EQ(k1.to_vector(), (std::vector<float>{1, 2}));
}

TEST(ReduceDim, MiddleDimensionOfRank3) {
    // Element (o, k, i) of iota (2, 3, 4) is o * 12 + k * 4 + i.
    const Tensor x = iota({2, 3, 4});
    const Tensor s = axon::sum(x, 1);
    EXPECT_EQ(s.shape(), (Shape{2, 4}));
    EXPECT_EQ(s.to_vector(), (std::vector<float>{12, 15, 18, 21, 48, 51, 54, 57}));
    EXPECT_EQ(axon::max(x, 1).to_vector(), (std::vector<float>{8, 9, 10, 11, 20, 21, 22, 23}));
    EXPECT_EQ(axon::argmax(x, 1).to_vector(), std::vector<float>(8, 2.0f));
    EXPECT_EQ(axon::sum(x, 1, true).shape(), (Shape{2, 1, 4}));
}

TEST(ReduceDim, NonContiguousInputMatchesContiguous) {
    const Tensor t = sample().transpose(0, 1); // (3, 2): rows {1, 4}, {5, 2}, {3, 6}
    ASSERT_FALSE(t.is_contiguous());
    const Tensor c = t.contiguous();
    for (std::size_t dim = 0; dim < 2; ++dim) {
        EXPECT_EQ(axon::sum(t, dim).to_vector(), axon::sum(c, dim).to_vector());
        EXPECT_EQ(axon::mean(t, dim).to_vector(), axon::mean(c, dim).to_vector());
        EXPECT_EQ(axon::max(t, dim).to_vector(), axon::max(c, dim).to_vector());
        EXPECT_EQ(axon::argmax(t, dim).to_vector(), axon::argmax(c, dim).to_vector());
    }
    EXPECT_EQ(axon::argmax(t, 1).to_vector(), (std::vector<float>{1, 0, 1}));
    EXPECT_EQ(axon::sum(t).item(), axon::sum(c).item());
}

TEST(ReduceDim, KeepdimResultBroadcasts) {
    const Tensor x = sample();
    const Tensor shifted = x - axon::max(x, 1, true);
    EXPECT_EQ(shifted.shape(), x.shape());
    EXPECT_EQ(shifted.to_vector(), (std::vector<float>{-4, 0, -2, -2, -4, 0}));
}

TEST(ReduceDim, ResultsAreContiguousAndShareNoStorage) {
    const Tensor x = sample();
    const Tensor column = Tensor::from_vector({2, 1}, {7, 8});
    const std::vector<Tensor> results{
        axon::sum(x),           axon::mean(x),          axon::max(x),
        axon::sum(x, 0),        axon::mean(x, 1, true), axon::max(x, 0, true),
        axon::argmax(x, 1),     axon::sum(column, 1),   axon::max(column, 1, true)};
    for (const Tensor& r : results) {
        EXPECT_TRUE(r.is_contiguous());
        EXPECT_FALSE(r.shares_storage_with(x));
        EXPECT_FALSE(r.shares_storage_with(column));
    }
}

// ---- max and argmax details -----------------------------------------------

TEST(ReduceMax, AllNegativeReturnsNegativeMaximum) {
    const Tensor x = Tensor::from_vector({1, 3}, {-3, -1, -2});
    EXPECT_EQ(axon::max(x).item(), -1.0f);
    EXPECT_EQ(axon::max(x, 1).to_vector(), (std::vector<float>{-1}));
    EXPECT_EQ(axon::argmax(x, 1).to_vector(), (std::vector<float>{1}));
}

TEST(ReduceMax, ArgmaxTieReturnsFirstPosition) {
    const Tensor x = Tensor::from_vector({4}, {2, 7, 7, 1});
    EXPECT_EQ(axon::argmax(x, 0).item(), 1.0f);
    EXPECT_EQ(axon::max(x, 0).item(), 7.0f);
}

TEST(ReduceMax, NaNPropagatesThroughMax) {
    const Tensor x = Tensor::from_vector({2, 2}, {1, kNaN, 3, 4});
    EXPECT_TRUE(std::isnan(axon::max(x).item()));
    const Tensor rows = axon::max(x, 1);
    EXPECT_TRUE(std::isnan(rows.at({0})));
    EXPECT_EQ(rows.at({1}), 4.0f);
}

TEST(ReduceMax, ArgmaxReturnsFirstNaN) {
    EXPECT_EQ(axon::argmax(Tensor::from_vector({4}, {1, kNaN, 3, kNaN}), 0).item(), 1.0f);
    EXPECT_EQ(axon::argmax(Tensor::from_vector({2}, {kNaN, 5}), 0).item(), 0.0f);
}

// ---- precision (D13) ------------------------------------------------------

TEST(ReducePrecision, SumAccumulatesInDouble) {
    // In float, 1e8 + 1 rounds back to 1e8, so a float total would end at 0.
    const Tensor x = Tensor::from_vector({3}, {1e8f, 1.0f, -1e8f});
    EXPECT_EQ(axon::sum(x).item(), 1.0f);
    EXPECT_EQ(axon::sum(x, 0).item(), 1.0f);
    EXPECT_FLOAT_EQ(axon::mean(x).item(), 1.0f / 3.0f);
}

// ---- empty input (D14) ----------------------------------------------------

TEST(ReduceEmpty, SumOfNothingIsZero) {
    const Tensor s = axon::sum(Tensor::zeros({0}));
    EXPECT_EQ(s.rank(), 0U);
    EXPECT_EQ(s.item(), 0.0f);
}

TEST(ReduceEmpty, MeanOfNothingIsNaN) {
    EXPECT_TRUE(std::isnan(axon::mean(Tensor::zeros({0})).item()));
}

TEST(ReduceEmpty, MaxAndArgmaxOfNothingThrowShapeError) {
    const Tensor empty = Tensor::zeros({0});
    EXPECT_THROW(static_cast<void>(axon::max(empty)), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(axon::max(empty, 0)), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(axon::argmax(empty, 0)), axon::ShapeError);
    const Tensor no_columns = Tensor::zeros({2, 0});
    EXPECT_THROW(static_cast<void>(axon::max(no_columns, 1)), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(axon::argmax(no_columns, 1, true)), axon::ShapeError);
}

TEST(ReduceEmpty, SumAlongSizeZeroDimGivesZeros) {
    const Tensor no_columns = Tensor::zeros({2, 0});
    const Tensor s = axon::sum(no_columns, 1);
    EXPECT_EQ(s.shape(), (Shape{2}));
    EXPECT_EQ(s.to_vector(), (std::vector<float>{0, 0}));

    const Tensor m = axon::mean(no_columns, 1);
    EXPECT_EQ(m.shape(), (Shape{2}));
    EXPECT_TRUE(std::isnan(m.at({0})));
    EXPECT_TRUE(std::isnan(m.at({1})));
}

TEST(ReduceEmpty, ReducingANonEmptyDimOfAnEmptyTensorGivesEmpty) {
    const Tensor no_rows = Tensor::zeros({0, 3});
    const Tensor r = axon::max(no_rows, 1);
    EXPECT_EQ(r.shape(), (Shape{0}));
    EXPECT_EQ(r.numel(), 0U);
    EXPECT_EQ(axon::sum(no_rows, 0).to_vector(), (std::vector<float>{0, 0, 0}));
}

// ---- errors ---------------------------------------------------------------

TEST(ReduceErrors, DimOutOfRangeThrowsIndexError) {
    const Tensor x = sample();
    EXPECT_THROW(static_cast<void>(axon::sum(x, 2)), axon::IndexError);
    EXPECT_THROW(static_cast<void>(axon::mean(x, 2)), axon::IndexError);
    EXPECT_THROW(static_cast<void>(axon::max(x, 2)), axon::IndexError);
    EXPECT_THROW(static_cast<void>(axon::argmax(x, 2)), axon::IndexError);
}

TEST(ReduceErrors, RankZeroHasNoDimensions) {
    const Tensor scalar = Tensor::full({}, 1.0f);
    EXPECT_THROW(static_cast<void>(axon::sum(scalar, 0)), axon::IndexError);
    EXPECT_THROW(static_cast<void>(axon::mean(scalar, 0)), axon::IndexError);
    EXPECT_THROW(static_cast<void>(axon::max(scalar, 0)), axon::IndexError);
    EXPECT_THROW(static_cast<void>(axon::argmax(scalar, 0)), axon::IndexError);
}
