#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/ops.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using axon::Shape;
using axon::Tensor;

namespace {

// (2, 3) {1..6} and (3, 2) {7..12}; their product is {58, 64, 139, 154}.
Tensor left() {
    return Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
}

Tensor right() {
    return Tensor::from_vector({3, 2}, {7, 8, 9, 10, 11, 12});
}

Tensor identity(std::size_t size) {
    Tensor eye = Tensor::zeros({size, size});
    for (std::size_t i = 0; i < size; ++i) {
        eye.set({i, i}, 1.0f);
    }
    return eye;
}

} // namespace

// ---- values ---------------------------------------------------------------

TEST(Matmul, TwoByThreeTimesThreeByTwo) {
    const Tensor c = axon::matmul(left(), right());
    EXPECT_EQ(c.shape(), (Shape{2, 2}));
    EXPECT_EQ(c.to_vector(), (std::vector<float>{58, 64, 139, 154}));
}

TEST(Matmul, IdentityReturnsOriginal) {
    const Tensor a = left();
    EXPECT_EQ(axon::matmul(a, identity(3)).to_vector(), a.to_vector());
    EXPECT_EQ(axon::matmul(identity(2), a).to_vector(), a.to_vector());
}

TEST(Matmul, ColumnTimesRowAndRowTimesColumn) {
    const Tensor column = Tensor::from_vector({3, 1}, {1, 2, 3});
    const Tensor row = Tensor::from_vector({1, 4}, {1, 10, 100, 1000});
    const Tensor outer = axon::matmul(column, row);
    EXPECT_EQ(outer.shape(), (Shape{3, 4}));
    EXPECT_EQ(outer.to_vector(),
              (std::vector<float>{1, 10, 100, 1000, 2, 20, 200, 2000, 3, 30, 300, 3000}));

    const Tensor r = Tensor::from_vector({1, 5}, {1, 2, 3, 4, 5});
    const Tensor c = Tensor::from_vector({5, 1}, {1, 2, 3, 4, 5});
    const Tensor dot = axon::matmul(r, c);
    EXPECT_EQ(dot.shape(), (Shape{1, 1}));
    EXPECT_EQ(dot.to_vector(), (std::vector<float>{55}));
}

TEST(Matmul, NonContiguousInputMatchesContiguous) {
    // Transposing (3, 2) {1..6} gives a non-contiguous (2, 3) view.
    const Tensor t_left = Tensor::from_vector({3, 2}, {1, 2, 3, 4, 5, 6}).transpose(0, 1);
    ASSERT_FALSE(t_left.is_contiguous());
    EXPECT_EQ(axon::matmul(t_left, right()).to_vector(),
              axon::matmul(t_left.contiguous(), right()).to_vector());

    const Tensor t_right = Tensor::from_vector({2, 3}, {7, 8, 9, 10, 11, 12}).transpose(0, 1);
    ASSERT_FALSE(t_right.is_contiguous());
    EXPECT_EQ(axon::matmul(left(), t_right).to_vector(),
              axon::matmul(left(), t_right.contiguous()).to_vector());
}

TEST(Matmul, RowSliceInput) {
    // Rows 1 and 2 of (4, 3) {0..11} are {3, 4, 5} and {6, 7, 8}: offset 3, still contiguous.
    const Tensor big = Tensor::from_vector({4, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    const Tensor rows = big.slice(0, 1, 3);
    ASSERT_TRUE(rows.is_contiguous());
    const Tensor c = axon::matmul(rows, right());
    EXPECT_EQ(c.shape(), (Shape{2, 2}));
    EXPECT_EQ(c.to_vector(), (std::vector<float>{112, 124, 193, 214}));
}

TEST(Matmul, RandomOddSizesMatchDoubleReference) {
    constexpr std::size_t m = 17;
    constexpr std::size_t k = 13;
    constexpr std::size_t n = 9;
    axon::Generator gen{42};
    const Tensor a = Tensor::uniform({m, k}, -1.0f, 1.0f, gen);
    const Tensor b = Tensor::uniform({k, n}, -1.0f, 1.0f, gen);
    const Tensor c = axon::matmul(a, b);
    ASSERT_EQ(c.shape(), (Shape{m, n}));

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double expected = 0.0;
            for (std::size_t p = 0; p < k; ++p) {
                expected += static_cast<double>(a.at({i, p})) * static_cast<double>(b.at({p, j}));
            }
            EXPECT_NEAR(static_cast<double>(c.at({i, j})), expected, 1e-4)
                << "at (" << i << ", " << j << ")";
        }
    }
}

// ---- size-0 dimensions ----------------------------------------------------

TEST(Matmul, ZeroInnerSizeGivesZeros) {
    const Tensor c = axon::matmul(Tensor::zeros({2, 0}), Tensor::zeros({0, 3}));
    EXPECT_EQ(c.shape(), (Shape{2, 3}));
    EXPECT_EQ(c.to_vector(), std::vector<float>(6, 0.0f));
}

TEST(Matmul, ZeroOuterSizeGivesEmpty) {
    const Tensor no_rows = axon::matmul(Tensor::zeros({0, 3}), right());
    EXPECT_EQ(no_rows.shape(), (Shape{0, 2}));
    EXPECT_EQ(no_rows.numel(), 0U);

    const Tensor no_columns = axon::matmul(left(), Tensor::zeros({3, 0}));
    EXPECT_EQ(no_columns.shape(), (Shape{2, 0}));
    EXPECT_EQ(no_columns.numel(), 0U);
}

// ---- errors ---------------------------------------------------------------

TEST(Matmul, MismatchedInnerSizesThrowShapeErrorNamingBoth) {
    try {
        static_cast<void>(axon::matmul(left(), Tensor::zeros({4, 2})));
        FAIL() << "expected axon::ShapeError";
    } catch (const axon::ShapeError& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("(2, 3)"), std::string::npos) << message;
        EXPECT_NE(message.find("(4, 2)"), std::string::npos) << message;
    }
}

TEST(Matmul, WrongRankThrowsShapeError) {
    const Tensor matrix = Tensor::zeros({3, 3});
    const Tensor rank1 = Tensor::zeros({3});
    const Tensor scalar = Tensor::zeros({});
    const Tensor cube = Tensor::zeros({1, 3, 3});
    EXPECT_THROW(static_cast<void>(axon::matmul(rank1, matrix)), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(axon::matmul(matrix, rank1)), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(axon::matmul(scalar, matrix)), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(axon::matmul(matrix, scalar)), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(axon::matmul(cube, matrix)), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(axon::matmul(matrix, cube)), axon::ShapeError);
}

TEST(Matmul, ResultIsContiguousAndSharesNoStorage) {
    const Tensor a = left();
    const Tensor b = right();
    const Tensor c = axon::matmul(a, b);
    EXPECT_TRUE(c.is_contiguous());
    EXPECT_FALSE(c.shares_storage_with(a));
    EXPECT_FALSE(c.shares_storage_with(b));
}

// ---- Tensor::data() -------------------------------------------------------

TEST(TensorData, PointsAtFirstElement) {
    const Tensor t = left();
    const float* p = t.data();
    EXPECT_EQ(p[0], t.at({0, 0}));
    EXPECT_EQ(p[5], t.at({1, 2}));

    const Tensor scalar = Tensor::full({}, 4.0f);
    EXPECT_EQ(scalar.data()[0], scalar.item());
}

TEST(TensorData, RowSlicePointsAtItsFirstRow) {
    const Tensor big = Tensor::from_vector({3, 2}, {0, 1, 2, 3, 4, 5});
    const Tensor rows = big.slice(0, 1, 3);
    EXPECT_EQ(rows.data()[0], rows.at({0, 0}));
    EXPECT_EQ(rows.data()[0], 2.0f);
    EXPECT_EQ(rows.data()[3], 5.0f);
}

TEST(TensorData, ThrowsOnNonContiguous) {
    EXPECT_THROW(static_cast<void>(left().transpose(0, 1).data()), axon::Error);
    const Tensor broadcast = Tensor::from_vector({3}, {1, 2, 3}).broadcast_to({2, 3});
    EXPECT_THROW(static_cast<void>(broadcast.data()), axon::Error);
}

TEST(TensorData, EmptyTensorDoesNotThrow) {
    EXPECT_NO_THROW(static_cast<void>(Tensor::zeros({0, 3}).data()));
    const Tensor t = left();
    EXPECT_NO_THROW(static_cast<void>(t.slice(0, 2, 2).slice(1, 3, 3).data()));
}
