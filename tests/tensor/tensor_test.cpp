#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/tensor.hpp"

#include <vector>

#include <gtest/gtest.h>

using axon::Shape;
using axon::Strides;
using axon::Tensor;

// ---- creation -------------------------------------------------------------

TEST(TensorCreation, ZerosHasShapeStridesAndValues) {
    const Tensor t = Tensor::zeros({2, 3});
    EXPECT_EQ(t.shape(), (Shape{2, 3}));
    EXPECT_EQ(t.strides(), (Strides{3, 1}));
    EXPECT_EQ(t.rank(), 2U);
    EXPECT_EQ(t.numel(), 6U);
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_EQ(t.to_vector(), std::vector<float>(6, 0.0f));
}

TEST(TensorCreation, OnesAndFull) {
    EXPECT_EQ(Tensor::ones({3}).to_vector(), (std::vector<float>{1.0f, 1.0f, 1.0f}));
    EXPECT_EQ(Tensor::full({2}, 2.5f).to_vector(), (std::vector<float>{2.5f, 2.5f}));
}

TEST(TensorCreation, FromVectorUsesRowMajorOrder) {
    const Tensor t = Tensor::from_vector({2, 3}, {0, 1, 2, 3, 4, 5});
    EXPECT_EQ(t.at({0, 0}), 0.0f);
    EXPECT_EQ(t.at({0, 2}), 2.0f);
    EXPECT_EQ(t.at({1, 0}), 3.0f);
    EXPECT_EQ(t.at({1, 2}), 5.0f);
}

TEST(TensorCreation, FromVectorRejectsWrongValueCount) {
    EXPECT_THROW(static_cast<void>(Tensor::from_vector({2, 3}, {1, 2, 3})), axon::ShapeError);
}

TEST(TensorCreation, RankZeroHoldsOneValue) {
    const Tensor t = Tensor::from_vector({}, {7.0f});
    EXPECT_EQ(t.rank(), 0U);
    EXPECT_EQ(t.numel(), 1U);
    EXPECT_EQ(t.item(), 7.0f);
    EXPECT_EQ(t.at({}), 7.0f);
}

TEST(TensorCreation, ZeroSizeDimensionHoldsNothing) {
    const Tensor t = Tensor::zeros({2, 0, 3});
    EXPECT_EQ(t.numel(), 0U);
    EXPECT_TRUE(t.to_vector().empty());
    EXPECT_TRUE(t.is_contiguous());
}

TEST(TensorCreation, RandomFactoriesAreReproducible) {
    axon::Generator a{99};
    axon::Generator b{99};
    EXPECT_EQ(Tensor::uniform({4, 5}, -1.0f, 1.0f, a).to_vector(),
              Tensor::uniform({4, 5}, -1.0f, 1.0f, b).to_vector());
    EXPECT_EQ(Tensor::normal({4, 5}, 0.0f, 1.0f, a).to_vector(),
              Tensor::normal({4, 5}, 0.0f, 1.0f, b).to_vector());
}

// ---- element access -------------------------------------------------------

TEST(TensorAccess, SetThenAt) {
    Tensor t = Tensor::zeros({2, 2});
    t.set({1, 0}, 4.0f);
    EXPECT_EQ(t.at({1, 0}), 4.0f);
    EXPECT_EQ(t.to_vector(), (std::vector<float>{0.0f, 0.0f, 4.0f, 0.0f}));
}

TEST(TensorAccess, WrongNumberOfCoordinatesThrows) {
    const Tensor t = Tensor::zeros({2, 3});
    EXPECT_THROW(static_cast<void>(t.at({1})), axon::IndexError);
    EXPECT_THROW(static_cast<void>(t.at({1, 1, 1})), axon::IndexError);
}

TEST(TensorAccess, OutOfBoundsThrows) {
    Tensor t = Tensor::zeros({2, 3});
    EXPECT_THROW(static_cast<void>(t.at({2, 0})), axon::IndexError);
    EXPECT_THROW(static_cast<void>(t.at({0, 3})), axon::IndexError);
    EXPECT_THROW(t.set({5, 5}, 1.0f), axon::IndexError);
}

TEST(TensorAccess, ItemNeedsExactlyOneElement) {
    EXPECT_EQ(Tensor::full({1, 1}, 3.0f).item(), 3.0f);
    EXPECT_THROW(static_cast<void>(Tensor::zeros({2}).item()), axon::ShapeError);
}

// ---- handle semantics (D3) ------------------------------------------------

TEST(TensorHandle, CopyingSharesData) {
    const Tensor a = Tensor::zeros({3});
    Tensor b = a; // a handle copy, not a data copy
    b.set({1}, 9.0f);
    EXPECT_EQ(a.at({1}), 9.0f);
}
