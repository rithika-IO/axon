#include "axon/errors.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using axon::Shape;
using axon::Strides;
using axon::Tensor;

namespace {

// A (rows, cols) tensor holding 0, 1, 2, ... in row-major order.
Tensor iota(std::size_t rows, std::size_t cols) {
    std::vector<float> values(rows * cols);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i);
    }
    return Tensor::from_vector({rows, cols}, std::move(values));
}

} // namespace

// ---- reshape --------------------------------------------------------------

TEST(TensorReshape, ContiguousReshapeIsAViewWithContiguousStrides) {
    const Tensor t = iota(2, 3);
    const Tensor r = t.reshape({3, 2});
    EXPECT_EQ(r.shape(), (Shape{3, 2}));
    EXPECT_EQ(r.strides(), (Strides{2, 1}));
    EXPECT_TRUE(r.shares_storage_with(t));
    EXPECT_EQ(r.to_vector(), t.to_vector());
    EXPECT_EQ(r.at({2, 0}), 4.0f);
}

TEST(TensorReshape, WrongElementCountThrowsShapeError) {
    const Tensor t = iota(2, 3);
    EXPECT_THROW(static_cast<void>(t.reshape({4, 2})), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(t.reshape({})), axon::ShapeError);
}

TEST(TensorReshape, NonContiguousReshapeCopies) {
    const Tensor t = iota(2, 3);
    const Tensor r = t.transpose(0, 1).reshape({6});
    EXPECT_FALSE(r.shares_storage_with(t));
    EXPECT_EQ(r.strides(), (Strides{1}));
    EXPECT_EQ(r.to_vector(), (std::vector<float>{0, 3, 1, 4, 2, 5}));
}

TEST(TensorReshape, RankZeroToOneToOneByOne) {
    const Tensor scalar = Tensor::from_vector({}, {7.0f});

    const Tensor one = scalar.reshape({1});
    EXPECT_EQ(one.shape(), (Shape{1}));
    EXPECT_EQ(one.strides(), (Strides{1}));
    EXPECT_TRUE(one.shares_storage_with(scalar));
    EXPECT_EQ(one.at({0}), 7.0f);

    const Tensor one_by_one = one.reshape({1, 1});
    EXPECT_EQ(one_by_one.shape(), (Shape{1, 1}));
    EXPECT_EQ(one_by_one.strides(), (Strides{1, 1}));
    EXPECT_EQ(one_by_one.at({0, 0}), 7.0f);

    const Tensor back = one_by_one.reshape({});
    EXPECT_EQ(back.rank(), 0U);
    EXPECT_TRUE(back.strides().empty());
    EXPECT_EQ(back.item(), 7.0f);
}

TEST(TensorReshape, SizeZeroReshapesToAnotherSizeZeroShape) {
    const Tensor t = Tensor::zeros({2, 0, 3});
    const Tensor r = t.reshape({0, 5});
    EXPECT_EQ(r.shape(), (Shape{0, 5}));
    EXPECT_EQ(r.numel(), 0U);
    EXPECT_TRUE(r.to_vector().empty());
    EXPECT_THROW(static_cast<void>(t.reshape({1})), axon::ShapeError);
}

// ---- transpose ------------------------------------------------------------

TEST(TensorTranspose, SwapsShapeAndStrides) {
    const Tensor t = iota(2, 3);
    const Tensor tt = t.transpose(0, 1);
    EXPECT_EQ(tt.shape(), (Shape{3, 2}));
    EXPECT_EQ(tt.strides(), (Strides{1, 3}));
    EXPECT_TRUE(tt.shares_storage_with(t));
    EXPECT_FALSE(tt.is_contiguous());
}

TEST(TensorTranspose, ToVectorGivesTransposedOrder) {
    const Tensor tt = iota(2, 3).transpose(0, 1);
    EXPECT_EQ(tt.to_vector(), (std::vector<float>{0, 3, 1, 4, 2, 5}));
    EXPECT_EQ(tt.at({2, 1}), 5.0f);
}

TEST(TensorTranspose, TwiceRestoresShapeStridesAndValues) {
    const Tensor t = iota(2, 3);
    const Tensor back = t.transpose(0, 1).transpose(1, 0);
    EXPECT_EQ(back.shape(), t.shape());
    EXPECT_EQ(back.strides(), t.strides());
    EXPECT_EQ(back.to_vector(), t.to_vector());
    EXPECT_TRUE(back.shares_storage_with(t));
}

TEST(TensorTranspose, SameDimReturnsEquivalentView) {
    const Tensor t = iota(2, 3);
    const Tensor same = t.transpose(1, 1);
    EXPECT_EQ(same.shape(), t.shape());
    EXPECT_EQ(same.strides(), t.strides());
    EXPECT_EQ(same.to_vector(), t.to_vector());
    EXPECT_TRUE(same.shares_storage_with(t));
}

TEST(TensorTranspose, SizeOneDimensionStaysContiguous) {
    const Tensor t = Tensor::from_vector({3, 1}, {1, 2, 3});
    const Tensor tt = t.transpose(0, 1);
    EXPECT_EQ(tt.shape(), (Shape{1, 3}));
    EXPECT_TRUE(tt.is_contiguous());
    EXPECT_EQ(tt.to_vector(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTranspose, BadDimThrowsIndexError) {
    const Tensor t = iota(2, 3);
    EXPECT_THROW(static_cast<void>(t.transpose(0, 2)), axon::IndexError);
    EXPECT_THROW(static_cast<void>(t.transpose(2, 0)), axon::IndexError);
    const Tensor scalar = Tensor::from_vector({}, {1.0f});
    EXPECT_THROW(static_cast<void>(scalar.transpose(0, 0)), axon::IndexError);
}

// ---- slice ----------------------------------------------------------------

TEST(TensorSlice, RowSlice) {
    const Tensor t = iota(4, 3);
    const Tensor s = t.slice(0, 1, 3);
    EXPECT_EQ(s.shape(), (Shape{2, 3}));
    EXPECT_EQ(s.strides(), (Strides{3, 1}));
    EXPECT_TRUE(s.is_contiguous());
    EXPECT_TRUE(s.shares_storage_with(t));
    EXPECT_EQ(s.to_vector(), (std::vector<float>{3, 4, 5, 6, 7, 8}));
}

TEST(TensorSlice, ColumnSlice) {
    const Tensor t = iota(2, 3);
    const Tensor s = t.slice(1, 1, 3);
    EXPECT_EQ(s.shape(), (Shape{2, 2}));
    EXPECT_EQ(s.strides(), (Strides{3, 1}));
    EXPECT_FALSE(s.is_contiguous());
    EXPECT_EQ(s.to_vector(), (std::vector<float>{1, 2, 4, 5}));
}

TEST(TensorSlice, WritesAreVisibleInOriginal) {
    const Tensor t = iota(2, 3);
    Tensor s = t.slice(1, 1, 3);
    s.set({1, 0}, 40.0f);
    EXPECT_EQ(t.at({1, 1}), 40.0f);
}

TEST(TensorSlice, SliceOfSliceAccumulatesOffset) {
    const Tensor t = iota(4, 3);
    const Tensor rows_1_to_3 = t.slice(0, 1, 4);           // rows 1, 2, 3
    const Tensor rows_2_to_3 = rows_1_to_3.slice(0, 1, 3); // rows 2, 3
    const Tensor block = rows_2_to_3.slice(1, 1, 3);       // columns 1, 2
    EXPECT_EQ(block.shape(), (Shape{2, 2}));
    EXPECT_EQ(block.to_vector(), (std::vector<float>{7, 8, 10, 11}));
    EXPECT_EQ(block.at({0, 0}), 7.0f);
}

TEST(TensorSlice, EmptySliceHasNoElements) {
    const Tensor t = iota(2, 3);
    const Tensor middle = t.slice(1, 1, 1);
    EXPECT_EQ(middle.shape(), (Shape{2, 0}));
    EXPECT_EQ(middle.numel(), 0U);
    EXPECT_TRUE(middle.to_vector().empty());

    const Tensor at_end = t.slice(0, 2, 2);
    EXPECT_EQ(at_end.shape(), (Shape{0, 3}));
    EXPECT_EQ(at_end.numel(), 0U);
    EXPECT_TRUE(at_end.to_vector().empty());
}

TEST(TensorSlice, InvalidArgumentsThrowIndexError) {
    const Tensor t = iota(2, 3);
    EXPECT_THROW(static_cast<void>(t.slice(2, 0, 1)), axon::IndexError); // dim >= rank
    EXPECT_THROW(static_cast<void>(t.slice(0, 2, 1)), axon::IndexError); // start > end
    EXPECT_THROW(static_cast<void>(t.slice(0, 0, 3)), axon::IndexError); // end > size
    const Tensor scalar = Tensor::from_vector({}, {1.0f});
    EXPECT_THROW(static_cast<void>(scalar.slice(0, 0, 0)), axon::IndexError);
}

// ---- broadcast_to ---------------------------------------------------------

TEST(TensorBroadcastTo, VectorToMatrixHasZeroStride) {
    const Tensor v = Tensor::from_vector({3}, {1, 2, 3});
    const Tensor b = v.broadcast_to({2, 3});
    EXPECT_EQ(b.shape(), (Shape{2, 3}));
    EXPECT_EQ(b.strides(), (Strides{0, 1}));
    EXPECT_TRUE(b.shares_storage_with(v));
    EXPECT_FALSE(b.is_contiguous());
    EXPECT_EQ(b.to_vector(), (std::vector<float>{1, 2, 3, 1, 2, 3}));
}

TEST(TensorBroadcastTo, SizeOneColumnExpands) {
    const Tensor c = Tensor::from_vector({2, 1}, {5, 6});
    const Tensor b = c.broadcast_to({2, 3});
    EXPECT_EQ(b.strides(), (Strides{1, 0}));
    EXPECT_EQ(b.to_vector(), (std::vector<float>{5, 5, 5, 6, 6, 6}));
}

TEST(TensorBroadcastTo, RankZeroToMatrix) {
    const Tensor scalar = Tensor::from_vector({}, {4.0f});
    const Tensor b = scalar.broadcast_to({2, 2});
    EXPECT_EQ(b.shape(), (Shape{2, 2}));
    EXPECT_EQ(b.strides(), (Strides{0, 0}));
    EXPECT_EQ(b.to_vector(), std::vector<float>(4, 4.0f));
}

TEST(TensorBroadcastTo, SameShapeKeepsStrides) {
    const Tensor t = iota(2, 3);
    const Tensor b = t.broadcast_to({2, 3});
    EXPECT_EQ(b.strides(), t.strides());
    EXPECT_EQ(b.to_vector(), t.to_vector());
}

TEST(TensorBroadcastTo, IncompatibleTargetThrowsShapeError) {
    const Tensor v = Tensor::zeros({3});
    EXPECT_THROW(static_cast<void>(v.broadcast_to({2, 4})), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(iota(2, 3).broadcast_to({3})), axon::ShapeError);
    // Compatible shapes, but broadcasting them gives (2, 3), not the target.
    EXPECT_THROW(static_cast<void>(Tensor::zeros({2, 1}).broadcast_to({1, 3})),
                 axon::ShapeError);
}

TEST(TensorBroadcastTo, SetOnBroadcastViewThrows) {
    const Tensor v = Tensor::from_vector({3}, {1, 2, 3});
    Tensor b = v.broadcast_to({2, 3});
    EXPECT_THROW(b.set({0, 0}, 9.0f), axon::Error); // a valid index: only D11 can fire
    EXPECT_EQ(v.to_vector(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorBroadcastTo, ContiguousOfBroadcastIsWritable) {
    const Tensor v = Tensor::from_vector({3}, {1, 2, 3});
    const Tensor b = v.broadcast_to({2, 3});
    Tensor c = b.contiguous();
    EXPECT_FALSE(c.shares_storage_with(b));
    EXPECT_EQ(c.strides(), (Strides{3, 1}));
    c.set({1, 0}, 9.0f);
    EXPECT_EQ(c.to_vector(), (std::vector<float>{1, 2, 3, 9, 2, 3}));
    EXPECT_EQ(b.to_vector(), (std::vector<float>{1, 2, 3, 1, 2, 3}));
}

TEST(TensorBroadcastTo, CloneOfBroadcastIsWritable) {
    const Tensor b = Tensor::from_vector({}, {2.0f}).broadcast_to({2});
    Tensor c = b.clone();
    c.set({0}, 5.0f);
    EXPECT_EQ(c.to_vector(), (std::vector<float>{5, 2}));
    EXPECT_EQ(b.to_vector(), (std::vector<float>{2, 2}));
}

// ---- contiguous -----------------------------------------------------------

TEST(TensorContiguous, OnContiguousTensorSharesStorage) {
    const Tensor t = iota(2, 3);
    const Tensor c = t.contiguous();
    EXPECT_TRUE(c.shares_storage_with(t));
    EXPECT_EQ(c.strides(), t.strides());
}

TEST(TensorContiguous, OnTransposedTensorCopies) {
    const Tensor tt = iota(2, 3).transpose(0, 1);
    const Tensor c = tt.contiguous();
    EXPECT_FALSE(c.shares_storage_with(tt));
    EXPECT_TRUE(c.is_contiguous());
    EXPECT_EQ(c.shape(), (Shape{3, 2}));
    EXPECT_EQ(c.strides(), (Strides{2, 1}));
    EXPECT_EQ(c.to_vector(), tt.to_vector());
}

// ---- clone ----------------------------------------------------------------

TEST(TensorClone, NeverSharesStorage) {
    const Tensor t = iota(2, 3);
    EXPECT_FALSE(t.clone().shares_storage_with(t));
    EXPECT_FALSE(t.transpose(0, 1).clone().shares_storage_with(t));
}

TEST(TensorClone, SameShapeAndValues) {
    const Tensor tt = iota(2, 3).transpose(0, 1);
    const Tensor c = tt.clone();
    EXPECT_EQ(c.shape(), tt.shape());
    EXPECT_TRUE(c.is_contiguous());
    EXPECT_EQ(c.to_vector(), tt.to_vector());
}

TEST(TensorClone, WritingToCloneLeavesOriginal) {
    const Tensor t = iota(2, 3);
    Tensor c = t.clone();
    c.set({0, 0}, 100.0f);
    EXPECT_EQ(t.at({0, 0}), 0.0f);
    EXPECT_EQ(c.at({0, 0}), 100.0f);
}

TEST(TensorClone, RankZeroAndSizeZero) {
    const Tensor scalar = Tensor::from_vector({}, {3.0f});
    const Tensor scalar_copy = scalar.clone();
    EXPECT_EQ(scalar_copy.rank(), 0U);
    EXPECT_EQ(scalar_copy.item(), 3.0f);
    EXPECT_FALSE(scalar_copy.shares_storage_with(scalar));

    const Tensor empty = Tensor::zeros({2, 0});
    const Tensor empty_copy = empty.clone();
    EXPECT_EQ(empty_copy.shape(), (Shape{2, 0}));
    EXPECT_EQ(empty_copy.numel(), 0U);
}

// ---- shares_storage_with --------------------------------------------------

TEST(TensorSharesStorage, HandleCopyAndViewShareUnrelatedDoNot) {
    const Tensor t = iota(2, 3);
    const Tensor handle = t; // a handle copy, not a data copy
    EXPECT_TRUE(handle.shares_storage_with(t));
    EXPECT_TRUE(t.slice(0, 0, 1).shares_storage_with(t));
    EXPECT_FALSE(iota(2, 3).shares_storage_with(t));
}
