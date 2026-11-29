#include "axon/errors.hpp"
#include "axon/shape.hpp"

#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

using axon::Shape;
using axon::Strides;

// ---- numel --------------------------------------------------------------

TEST(Numel, RankZeroHoldsOneElement) {
    EXPECT_EQ(axon::numel(Shape{}), 1U);
}

TEST(Numel, MultipliesAllDimensions) {
    EXPECT_EQ(axon::numel(Shape{5}), 5U);
    EXPECT_EQ(axon::numel(Shape{2, 3, 4}), 24U);
}

TEST(Numel, AnyZeroDimensionMeansZeroElements) {
    EXPECT_EQ(axon::numel(Shape{2, 0, 3}), 0U);
    EXPECT_EQ(axon::numel(Shape{0}), 0U);
}

TEST(Numel, ThrowsOnOverflow) {
    const Shape huge{std::numeric_limits<std::size_t>::max(), 2};
    EXPECT_THROW(static_cast<void>(axon::numel(huge)), axon::ShapeError);
}

// ---- contiguous_strides -------------------------------------------------

TEST(ContiguousStrides, RowMajorOrder) {
    EXPECT_EQ(axon::contiguous_strides(Shape{2, 3, 4}), (Strides{12, 4, 1}));
    EXPECT_EQ(axon::contiguous_strides(Shape{5}), (Strides{1}));
}

TEST(ContiguousStrides, RankZeroHasNoStrides) {
    EXPECT_TRUE(axon::contiguous_strides(Shape{}).empty());
}

TEST(ContiguousStrides, ZeroSizeDimensionDoesNotProduceZeroStrides) {
    EXPECT_EQ(axon::contiguous_strides(Shape{2, 0, 3}), (Strides{3, 3, 1}));
}

// ---- shape_to_string ----------------------------------------------------

TEST(ShapeToString, FormatsLikeATuple) {
    EXPECT_EQ(axon::shape_to_string(Shape{}), "()");
    EXPECT_EQ(axon::shape_to_string(Shape{3}), "(3)");
    EXPECT_EQ(axon::shape_to_string(Shape{2, 3}), "(2, 3)");
}

// ---- broadcast_shapes ---------------------------------------------------

TEST(BroadcastShapes, IdenticalShapes) {
    EXPECT_EQ(axon::broadcast_shapes(Shape{2, 3}, Shape{2, 3}), (Shape{2, 3}));
}

TEST(BroadcastShapes, SizeOneStretches) {
    EXPECT_EQ(axon::broadcast_shapes(Shape{3, 1}, Shape{1, 4}), (Shape{3, 4}));
}

TEST(BroadcastShapes, MissingLeadingDimensionsCountAsOne) {
    EXPECT_EQ(axon::broadcast_shapes(Shape{2, 3, 4}, Shape{4}), (Shape{2, 3, 4}));
    EXPECT_EQ(axon::broadcast_shapes(Shape{}, Shape{2, 3}), (Shape{2, 3}));
}

TEST(BroadcastShapes, ZeroSizeFollowsTheSameRules) {
    EXPECT_EQ(axon::broadcast_shapes(Shape{0}, Shape{1}), (Shape{0}));
    EXPECT_THROW(static_cast<void>(axon::broadcast_shapes(Shape{0}, Shape{3})),
                 axon::ShapeError);
}

TEST(BroadcastShapes, IncompatibleShapesThrowWithBothShapesInTheMessage) {
    try {
        static_cast<void>(axon::broadcast_shapes(Shape{3, 4}, Shape{5, 4}));
        FAIL() << "expected ShapeError";
    } catch (const axon::ShapeError& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("(3, 4)"), std::string::npos) << message;
        EXPECT_NE(message.find("(5, 4)"), std::string::npos) << message;
    }
}

// ---- error hierarchy ----------------------------------------------------

TEST(Errors, ShapeErrorIsAnAxonErrorAndAStdException) {
    EXPECT_THROW(throw axon::ShapeError("x"), axon::Error);
    EXPECT_THROW(throw axon::ShapeError("x"), std::runtime_error);
}
