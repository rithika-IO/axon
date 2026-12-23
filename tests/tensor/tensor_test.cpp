#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/tensor.hpp"

#include <string>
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

// ---- copy_from (D20) ------------------------------------------------------

TEST(TensorCopyFrom, OtherHandlesAndViewsSeeTheNewValues) {
    Tensor t = Tensor::zeros({2, 2});
    const Tensor handle = t;
    const Tensor view = t.transpose(0, 1);
    const Tensor source = Tensor::from_vector({2, 2}, {1, 2, 3, 4});
    t.copy_from(source);
    EXPECT_EQ(handle.to_vector(), (std::vector<float>{1, 2, 3, 4}));
    EXPECT_EQ(view.to_vector(), (std::vector<float>{1, 3, 2, 4}));
    EXPECT_TRUE(t.shares_storage_with(handle));  // written in place, not replaced
    EXPECT_FALSE(t.shares_storage_with(source)); // the values were copied
}

TEST(TensorCopyFrom, WritingIntoASliceLeavesOtherElementsAlone) {
    const Tensor t = Tensor::zeros({2, 3});
    Tensor column = t.slice(1, 1, 2);
    column.copy_from(Tensor::from_vector({2, 1}, {5, 6}));
    EXPECT_EQ(t.to_vector(), (std::vector<float>{0, 5, 0, 0, 6, 0}));
}

TEST(TensorCopyFrom, WritesATransposedTargetInItsOwnOrder) {
    const Tensor t = Tensor::zeros({2, 3});
    Tensor transposed = t.transpose(0, 1); // (3, 2)
    transposed.copy_from(Tensor::from_vector({3, 2}, {1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(transposed.to_vector(), (std::vector<float>{1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(t.to_vector(), (std::vector<float>{1, 3, 5, 2, 4, 6}));
}

TEST(TensorCopyFrom, ReadsAnOverlappingSourceBeforeWriting) {
    // Copying element by element would overwrite the 2 before it is read, giving {1, 3, 3, 4}.
    Tensor t = Tensor::from_vector({2, 2}, {1, 2, 3, 4});
    t.copy_from(t.transpose(0, 1));
    EXPECT_EQ(t.to_vector(), (std::vector<float>{1, 3, 2, 4}));
}

TEST(TensorCopyFrom, AcceptsABroadcastSource) {
    // Only the target must be writable; a read-only view is fine as the source.
    Tensor t = Tensor::zeros({2, 2});
    t.copy_from(Tensor::from_vector({2}, {1, 2}).broadcast_to({2, 2}));
    EXPECT_EQ(t.to_vector(), (std::vector<float>{1, 2, 1, 2}));
}

TEST(TensorCopyFrom, RankZeroAndSizeZero) {
    Tensor scalar = Tensor::zeros({});
    scalar.copy_from(Tensor::full({}, 7.0f));
    EXPECT_EQ(scalar.item(), 7.0f);

    Tensor empty = Tensor::zeros({2, 0});
    EXPECT_NO_THROW(empty.copy_from(Tensor::zeros({2, 0})));
    EXPECT_THROW(empty.copy_from(Tensor::zeros({0, 2})), axon::ShapeError);
}

TEST(TensorCopyFrom, ShapeMismatchThrowsAndChangesNothing) {
    Tensor t = Tensor::from_vector({2, 2}, {1, 2, 3, 4});
    EXPECT_THROW(t.copy_from(Tensor::zeros({4})), axon::ShapeError); // same element count
    EXPECT_THROW(t.copy_from(Tensor::zeros({2})), axon::ShapeError); // no broadcasting
    EXPECT_THROW(t.copy_from(Tensor::zeros({2, 3})), axon::ShapeError);
    EXPECT_EQ(t.to_vector(), (std::vector<float>{1, 2, 3, 4}));
}

TEST(TensorCopyFrom, BroadcastViewTargetThrowsAndChangesNothing) {
    const Tensor base = Tensor::from_vector({2}, {1, 2});
    Tensor view = base.broadcast_to({3, 2});
    EXPECT_THROW(view.copy_from(Tensor::zeros({3, 2})), axon::Error); // D11
    EXPECT_EQ(base.to_vector(), (std::vector<float>{1, 2}));
}

TEST(TensorCopyFrom, ThrowsWhileRecordingAndWorksUnderNoGradGuard) {
    Tensor p = Tensor::from_vector({2}, {1, 2});
    p.set_requires_grad(true);
    const Tensor source = Tensor::from_vector({2}, {8, 9});
    EXPECT_THROW(p.copy_from(source), axon::Error); // D17
    EXPECT_EQ(p.to_vector(), (std::vector<float>{1, 2}));
    {
        const axon::NoGradGuard no_grad;
        p.copy_from(source);
    }
    EXPECT_EQ(p.to_vector(), (std::vector<float>{8, 9}));
    EXPECT_TRUE(p.requires_grad());
    EXPECT_TRUE(p.is_leaf());
}

TEST(TensorCopyFrom, WriteErrorsNameTheCallingFunction) {
    Tensor view = Tensor::zeros({2}).broadcast_to({3, 2});
    const auto message_of = [](const auto& write) {
        try {
            write();
        } catch (const axon::Error& e) {
            return std::string(e.what());
        }
        return std::string("nothing was thrown");
    };
    const std::string from_copy = message_of([&] { view.copy_from(Tensor::zeros({3, 2})); });
    const std::string from_set = message_of([&] { view.set({0, 0}, 1.0f); });
    EXPECT_EQ(from_copy.rfind("copy_from:", 0), 0U) << from_copy;
    EXPECT_EQ(from_set.rfind("set:", 0), 0U) << from_set;
}
