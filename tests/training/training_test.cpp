#include "axon/autograd.hpp"
#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/loss.hpp"
#include "axon/nn.hpp"
#include "axon/tensor.hpp"
#include "axon/training.hpp"

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

using axon::accuracy;
using axon::Generator;
using axon::NoGradGuard;
using axon::Tensor;
using axon::data::ImageDataset;
using axon::nn::Linear;

namespace {

using Indices = std::vector<std::size_t>;

// Gives a (2, 2) layer the identity matrix as weights, so its two scores are the two pixels and
// it predicts the position of the brighter one. The bias already starts at 0.
void make_identity(const Linear& layer) {
    const NoGradGuard no_grad;
    layer.parameters()[0].copy_from(Tensor::from_vector({2, 2}, {1, 0, 0, 1}));
}

// Three images of 1 x 2 pixels. The brighter pixel is at 0, 1 and 0, so the identity layer gets
// the first two right and the last one wrong.
ImageDataset two_of_three_correct() {
    return {1, 2, {255, 0, 0, 255, 255, 0}, {0, 1, 1}};
}

} // namespace

// ---- accuracy -------------------------------------------------------------

TEST(Accuracy, KnownFractionForEveryBatchSize) {
    Generator gen{1};
    const Linear layer{2, 2, gen};
    make_identity(layer);
    // Batches of 1; of 2, with a smaller last one; exactly all; and more than there are.
    for (const std::size_t batch_size : Indices{1, 2, 3, 100}) {
        EXPECT_EQ(accuracy(layer, two_of_three_correct(), Indices{0, 1, 2}, batch_size), 2.0 / 3.0)
            << "batch size " << batch_size;
    }
    EXPECT_EQ(accuracy(layer, two_of_three_correct(), Indices{0, 1, 2}), 2.0 / 3.0);
}

TEST(Accuracy, CountsOnlyTheGivenIndices) {
    Generator gen{1};
    const Linear layer{2, 2, gen};
    make_identity(layer);
    EXPECT_EQ(accuracy(layer, two_of_three_correct(), Indices{0, 1}), 1.0);
    EXPECT_EQ(accuracy(layer, two_of_three_correct(), Indices{2}), 0.0);
    EXPECT_EQ(accuracy(layer, two_of_three_correct(), Indices{2, 0}), 0.5);
}

TEST(Accuracy, ChangesNothing) {
    Generator gen{1};
    const Linear layer{2, 2, gen};
    const Tensor weight = layer.parameters()[0];
    // Store a gradient first, to see that it is neither cleared nor added to.
    axon::softmax_cross_entropy(layer.forward(Tensor::ones({1, 2})), {0}).backward();
    const std::vector<float> weight_before = weight.to_vector();
    const std::vector<float> grad_before = weight.grad().to_vector();
    const std::size_t nodes_before = axon::autograd_live_nodes();

    static_cast<void>(accuracy(layer, two_of_three_correct(), Indices{0, 1, 2}, 2));
    EXPECT_EQ(weight.to_vector(), weight_before);
    EXPECT_EQ(weight.grad().to_vector(), grad_before);
    EXPECT_EQ(axon::autograd_live_nodes(), nodes_before);
    EXPECT_TRUE(axon::is_grad_enabled());
}

TEST(Accuracy, InvalidArgumentsThrow) {
    Generator gen{1};
    const Linear layer{2, 2, gen};
    const ImageDataset dataset = two_of_three_correct();
    EXPECT_THROW(static_cast<void>(accuracy(layer, dataset, Indices{})), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(accuracy(layer, dataset, Indices{0}, 0)), axon::Error);
    EXPECT_THROW(static_cast<void>(accuracy(layer, dataset, Indices{3})), axon::IndexError);
    EXPECT_TRUE(axon::is_grad_enabled()); // also after an error
}
