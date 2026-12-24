#include "axon/autograd.hpp"
#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/loss.hpp"
#include "axon/nn.hpp"
#include "axon/optim.hpp"
#include "axon/tensor.hpp"
#include "axon/training.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using axon::accuracy;
using axon::Generator;
using axon::NoGradGuard;
using axon::Sgd;
using axon::Tensor;
using axon::train_epoch;
using axon::data::ImageDataset;
using axon::nn::Linear;
using axon::nn::ReLU;
using axon::nn::Sequential;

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

// `count` random images of 2 x 2 pixels, each labelled with the position of its brightest pixel.
ImageDataset brightest_pixel_dataset(std::size_t count, Generator& gen) {
    ImageDataset dataset{2, 2, {}, {}};
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t brightest = gen.below(4);
        for (std::size_t pixel = 0; pixel < 4; ++pixel) {
            const std::size_t value = pixel == brightest ? 200 + gen.below(56) : gen.below(200);
            dataset.pixels.push_back(static_cast<std::uint8_t>(value));
        }
        dataset.labels.push_back(static_cast<std::uint8_t>(brightest));
    }
    return dataset;
}

struct TrainingResult {
    double first_loss;
    double last_loss;
    double validation_accuracy;
    std::vector<std::vector<float>> weights; // the final values of every parameter
};

// The whole procedure on synthetic data: split, build, then shuffle and train in every epoch.
TrainingResult train_brightest_pixel(std::uint32_t seed) {
    Generator gen{seed};
    const ImageDataset dataset = brightest_pixel_dataset(500, gen);
    axon::data::Split split = axon::data::split_indices(dataset.size(), 100, gen);
    Sequential model;
    model.add<Linear>(4, 16, gen).add<ReLU>().add<Linear>(16, 4, gen);
    Sgd optimizer{model.parameters(), 0.1f, 0.9f};

    TrainingResult result{};
    constexpr int epochs = 20;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        axon::data::shuffle(split.training, gen);
        result.last_loss = train_epoch(model, optimizer, dataset, split.training, 16);
        if (epoch == 0) {
            result.first_loss = result.last_loss;
        }
    }
    result.validation_accuracy = accuracy(model, dataset, split.validation);
    for (const Tensor& parameter : model.parameters()) {
        result.weights.push_back(parameter.to_vector());
    }
    return result;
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

// ---- train_epoch ----------------------------------------------------------

TEST(TrainEpoch, NetworkLearnsTheBrightestPixel) {
    const std::size_t nodes_before = axon::autograd_live_nodes();
    const TrainingResult result = train_brightest_pixel(42);
    EXPECT_LT(result.last_loss, result.first_loss);
    EXPECT_GT(result.validation_accuracy, 0.95); // on images it was not trained on
    EXPECT_EQ(axon::autograd_live_nodes(), nodes_before);
}

TEST(TrainEpoch, SameSeedGivesIdenticalWeights) {
    EXPECT_EQ(train_brightest_pixel(7).weights, train_brightest_pixel(7).weights);
}

TEST(TrainEpoch, MatchesTheStepsWrittenByHand) {
    Generator gen_a{3};
    Generator gen_b{3};
    const Linear a{2, 2, gen_a};
    const Linear b{2, 2, gen_b};
    Sgd optimizer_a{a.parameters(), 0.5f, 0.9f};
    Sgd optimizer_b{b.parameters(), 0.5f, 0.9f};
    const ImageDataset dataset = two_of_three_correct();

    train_epoch(a, optimizer_a, dataset, Indices{2, 0, 1}, 2);
    for (const Indices& indices : {Indices{2, 0}, Indices{1}}) {
        const axon::data::Batch batch = axon::data::make_batch(dataset, indices);
        optimizer_b.zero_grad();
        axon::softmax_cross_entropy(b.forward(batch.images), batch.labels).backward();
        optimizer_b.step();
    }
    EXPECT_EQ(a.parameters()[0].to_vector(), b.parameters()[0].to_vector());
    EXPECT_EQ(a.parameters()[1].to_vector(), b.parameters()[1].to_vector());
}

TEST(TrainEpoch, MeanLossCountsEveryImageEqually) {
    // The rate is so small that the weights stay practically the same during the epoch. The last
    // image has a much larger loss, so averaging the two batch losses would give about 0.81
    // instead of 0.65.
    for (const std::size_t batch_size : Indices{2, 3}) {
        Generator gen{1};
        const Linear layer{2, 2, gen};
        make_identity(layer);
        Sgd optimizer{layer.parameters(), 1e-8f};
        const double loss =
            train_epoch(layer, optimizer, two_of_three_correct(), Indices{0, 1, 2}, batch_size);
        // log(1 + exp(-1)) for the two correct images and log(1 + exp(1)) for the wrong one.
        EXPECT_NEAR(loss, (2 * 0.3132617 + 1.3132617) / 3, 1e-6) << "batch size " << batch_size;
    }
}

TEST(TrainEpoch, InfiniteLossThrowsBeforeTheUpdate) {
    Generator gen{1};
    const Linear layer{2, 2, gen};
    const Tensor weight = layer.parameters()[0];
    {
        const NoGradGuard no_grad;
        const float inf = std::numeric_limits<float>::infinity();
        layer.parameters()[0].copy_from(Tensor::from_vector({2, 2}, {inf, 0, 0, 1}));
    }
    const std::vector<float> before = weight.to_vector();
    Sgd optimizer{layer.parameters(), 0.1f};
    try {
        train_epoch(layer, optimizer, two_of_three_correct(), Indices{0}, 1);
        FAIL() << "expected an axon::Error";
    } catch (const axon::Error& error) {
        EXPECT_NE(std::string{error.what()}.find("the loss is"), std::string::npos);
    }
    EXPECT_FALSE(weight.has_grad());
    EXPECT_EQ(weight.to_vector(), before);
}

TEST(TrainEpoch, InvalidArgumentsThrow) {
    Generator gen{1};
    const Linear layer{2, 2, gen};
    Sgd optimizer{layer.parameters(), 0.1f};
    const ImageDataset dataset = two_of_three_correct();
    EXPECT_THROW(train_epoch(layer, optimizer, dataset, Indices{}, 1), axon::ShapeError);
    EXPECT_THROW(train_epoch(layer, optimizer, dataset, Indices{0}, 0), axon::Error);
    EXPECT_THROW(train_epoch(layer, optimizer, dataset, Indices{3}, 1), axon::IndexError);
}
