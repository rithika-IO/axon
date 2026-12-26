#include "axon/autograd.hpp"
#include "axon/generator.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

using axon::Generator;
using axon::NoGradGuard;
using axon::Tensor;

// End to end: the operations, their gradient rules and the engine together train a network.
// The model and the update step are local to this test, so it does not depend on the layers and the
// optimizer; tests/nn/training_test.cpp covers those.

namespace {

// A two-layer network: 2 inputs, 8 hidden units with relu, 1 output.
struct Model {
    Tensor w1;
    Tensor b1;
    Tensor w2;
    Tensor b2;
};

Model make_model(Generator& gen) {
    // Separate statements fix the order of the random draws: w1 first, then w2.
    Tensor w1 = Tensor::uniform({2, 8}, -1.0f, 1.0f, gen);
    Tensor w2 = Tensor::uniform({8, 1}, -1.0f, 1.0f, gen);
    Model model{w1, Tensor::zeros({8}), w2, Tensor::zeros({1})};
    for (Tensor* p : {&model.w1, &model.b1, &model.w2, &model.b2}) {
        p->set_requires_grad(true);
    }
    return model;
}

Tensor predict(const Model& model, const Tensor& x) {
    const Tensor hidden = axon::relu(axon::matmul(x, model.w1) + model.b1);
    return axon::matmul(hidden, model.w2) + model.b2;
}

Tensor mean_squared_error(const Tensor& prediction, const Tensor& target) {
    const Tensor d = prediction - target;
    return axon::mean(d * d);
}

// One step of gradient descent: replaces p with a new leaf holding p - lr * gradient. The
// guard keeps the update out of the graph; otherwise the new tensor would be a non-leaf that
// keeps the whole history of training alive. The new leaf starts without a gradient.
void descend(Tensor& p, float lr) {
    const NoGradGuard no_grad;
    p = p - lr * p.grad();
    p.set_requires_grad(true);
}

} // namespace

TEST(Learning, SmallNetworkLearnsXor) {
    const std::size_t nodes_before = axon::autograd_live_nodes();

    // XOR is not linear, so the network can only fit it by using its hidden layer.
    const Tensor x = Tensor::from_vector({4, 2}, {0, 0, 0, 1, 1, 0, 1, 1});
    const Tensor target = Tensor::from_vector({4, 1}, {0, 1, 1, 0});
    Generator gen{42};
    Model model = make_model(gen);

    constexpr int steps = 500;
    constexpr float lr = 0.1f;
    for (int step = 0; step < steps; ++step) {
        const Tensor loss = mean_squared_error(predict(model, x), target);
        loss.backward();
        for (Tensor* p : {&model.w1, &model.b1, &model.w2, &model.b2}) {
            descend(*p, lr);
        }
    }
    // Checked while the parameters are still alive: they must not keep any graph alive.
    EXPECT_EQ(axon::autograd_live_nodes(), nodes_before);

    const NoGradGuard no_grad;
    const Tensor prediction = predict(model, x);
    EXPECT_LT(mean_squared_error(prediction, target).item(), 0.01f);
    const std::vector<float> predicted = prediction.to_vector();
    const std::vector<float> expected = target.to_vector();
    ASSERT_EQ(predicted.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(predicted[i], expected[i], 0.1f) << "row " << i;
    }
}
