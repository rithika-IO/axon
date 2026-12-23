#include "axon/autograd.hpp"
#include "axon/generator.hpp"
#include "axon/loss.hpp"
#include "axon/nn.hpp"
#include "axon/ops.hpp"
#include "axon/optim.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

// End to end: layers, the loss and the optimizer train a classifier together. The same problem
// is solved without these classes in tests/autograd/learning_test.cpp, which tests the engine.

using axon::Generator;
using axon::NoGradGuard;
using axon::Sgd;
using axon::softmax_cross_entropy;
using axon::Tensor;
namespace nn = axon::nn;

namespace {

struct TrainingResult {
    float final_loss;             // after the last step
    std::vector<float> predicted; // the class with the largest logit, for each row
};

// Trains on XOR as a two-class problem, using all four rows in every step.
TrainingResult train_xor(std::uint32_t seed) {
    const Tensor x = Tensor::from_vector({4, 2}, {0, 0, 0, 1, 1, 0, 1, 1});
    const std::vector<std::size_t> labels{0, 1, 1, 0};

    Generator gen{seed};
    nn::Sequential model;
    model.add<nn::Linear>(2, 8, gen).add<nn::ReLU>().add<nn::Linear>(8, 2, gen);
    Sgd optimizer{model.parameters(), 0.1f, 0.9f};

    constexpr int steps = 200;
    for (int step = 0; step < steps; ++step) {
        optimizer.zero_grad();
        const Tensor loss = softmax_cross_entropy(model.forward(x), labels);
        loss.backward();
        optimizer.step();
    }

    const NoGradGuard no_grad; // argmax has no gradient rule (D18)
    const Tensor logits = model.forward(x);
    return {softmax_cross_entropy(logits, labels).item(), axon::argmax(logits, 1).to_vector()};
}

} // namespace

TEST(Training, ClassifierLearnsXor) {
    const std::size_t nodes_before = axon::autograd_live_nodes();
    const TrainingResult result = train_xor(42);
    EXPECT_LT(result.final_loss, 0.05f);
    EXPECT_EQ(result.predicted, (std::vector<float>{0, 1, 1, 0})); // the labels
    EXPECT_EQ(axon::autograd_live_nodes(), nodes_before);          // no graph is leaked
}

TEST(Training, SameSeedGivesTheSameFinalLoss) {
    // Exactly equal, not just close: nothing in training depends on anything but the seed.
    EXPECT_EQ(train_xor(42).final_loss, train_xor(42).final_loss);
}
