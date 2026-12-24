#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/loss.hpp"
#include "axon/nn.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using axon::Shape;
using axon::data::Batch;
using axon::data::ImageDataset;
using axon::data::make_batch;

namespace {

using Indices = std::vector<std::size_t>;

// Three images of 1 row and 2 columns.
ImageDataset small_dataset() {
    return {1, 2, {0, 255, 51, 102, 153, 204}, {7, 0, 9}};
}

} // namespace

TEST(MakeBatch, ScalesPixelsToZeroToOne) {
    const Batch batch = make_batch(small_dataset(), Indices{0, 1, 2});
    EXPECT_EQ(batch.images.shape(), (Shape{3, 2}));
    // 51 is a fifth of 255. Black and white must be exactly 0 and 1.
    EXPECT_EQ(batch.images.to_vector(),
              (std::vector<float>{0.0f, 1.0f, 0.2f, 0.4f, 0.6f, 0.8f}));
    EXPECT_EQ(batch.labels, (Indices{7, 0, 9}));
}

TEST(MakeBatch, RowsFollowTheOrderOfTheIndices) {
    const Batch batch = make_batch(small_dataset(), Indices{2, 0});
    EXPECT_EQ(batch.images.to_vector(), (std::vector<float>{0.6f, 0.8f, 0.0f, 1.0f}));
    EXPECT_EQ(batch.labels, (Indices{9, 7}));
}

TEST(MakeBatch, AnIndexMayRepeat) {
    const Batch batch = make_batch(small_dataset(), Indices{1, 1});
    EXPECT_EQ(batch.images.to_vector(), (std::vector<float>{0.2f, 0.4f, 0.2f, 0.4f}));
    EXPECT_EQ(batch.labels, (Indices{0, 0}));
}

TEST(MakeBatch, TakesPartOfALargerList) {
    // How a training loop uses it: one shuffled list, cut into batches.
    const Indices order{2, 0, 1};
    const Batch last = make_batch(small_dataset(), std::span{order}.subspan(2));
    EXPECT_EQ(last.images.shape(), (Shape{1, 2}));
    EXPECT_EQ(last.labels, (Indices{0}));
}

TEST(MakeBatch, IndexOutOfRangeThrowsAndIsNamed) {
    try {
        static_cast<void>(make_batch(small_dataset(), Indices{0, 3}));
        FAIL() << "expected an IndexError";
    } catch (const axon::IndexError& error) {
        EXPECT_NE(std::string{error.what()}.find("index 3"), std::string::npos) << error.what();
    }
}

TEST(MakeBatch, NoIndicesThrows) {
    EXPECT_THROW(static_cast<void>(make_batch(small_dataset(), Indices{})), axon::ShapeError);
}

TEST(MakeBatch, InconsistentDatasetThrows) {
    ImageDataset dataset = small_dataset();
    dataset.pixels.pop_back();
    EXPECT_THROW(static_cast<void>(make_batch(dataset, Indices{0})), axon::ShapeError);
}

TEST(MakeBatch, FitsLinearAndSoftmaxCrossEntropy) {
    const Batch batch = make_batch(small_dataset(), Indices{0, 1, 2});
    axon::Generator gen{1};
    const axon::nn::Linear layer{2, 10, gen};
    const axon::Tensor loss =
        axon::softmax_cross_entropy(layer.forward(batch.images), batch.labels);
    loss.backward();
    EXPECT_EQ(loss.shape(), (Shape{}));
    EXPECT_TRUE(std::isfinite(loss.item()));
    for (const axon::Tensor& parameter : layer.parameters()) {
        EXPECT_TRUE(parameter.has_grad());
    }
}
