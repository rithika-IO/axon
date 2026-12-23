#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/nn.hpp"
#include "axon/ops.hpp"
#include "axon/optim.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using axon::Sgd;
using axon::Shape;
using axon::Tensor;

namespace {

// A leaf that requires grad.
Tensor param(Shape shape, std::vector<float> values) {
    Tensor t = Tensor::from_vector(std::move(shape), std::move(values));
    t.set_requires_grad(true);
    return t;
}

// One training step on loss = sum(2 * p), whose gradient is 2 for every element.
void step_with_gradient_two(Sgd& optimizer, const Tensor& p) {
    optimizer.zero_grad();
    axon::sum(p * 2.0f).backward();
    optimizer.step();
}

} // namespace

// ---- updates --------------------------------------------------------------

TEST(Sgd, WithoutMomentumSubtractsLrTimesTheGradient) {
    const Tensor p = param({2}, {1, -1});
    Sgd optimizer{{p}, 0.25f};
    step_with_gradient_two(optimizer, p);
    EXPECT_EQ(p.to_vector(), (std::vector<float>{0.5f, -1.5f}));
    step_with_gradient_two(optimizer, p); // no velocity builds up: the same step again
    EXPECT_EQ(p.to_vector(), (std::vector<float>{0.0f, -2.0f}));
}

TEST(Sgd, MomentumBuildsUpVelocity) {
    // v = 2, 3.8, 5.42, and each step subtracts 0.1 * v.
    const Tensor p = param({}, {1});
    Sgd optimizer{{p}, 0.1f, 0.9f};
    for (const float expected : {0.8f, 0.42f, -0.122f}) {
        step_with_gradient_two(optimizer, p);
        EXPECT_NEAR(p.item(), expected, 1e-6f);
    }
}

TEST(Sgd, EachParameterHasItsOwnVelocity) {
    const Tensor a = param({}, {1});
    const Tensor b = param({2}, {1, 1});
    Sgd optimizer{{a, b}, 0.5f, 0.5f};
    for (int i = 0; i < 2; ++i) {
        optimizer.zero_grad();
        (a * 2.0f + axon::sum(b * 4.0f)).backward();
        optimizer.step();
    }
    // a: v = 2, 3, so 1 - 0.5 * 5. b: v = 4, 6, so 1 - 0.5 * 10.
    EXPECT_EQ(a.item(), -1.5f);
    EXPECT_EQ(b.to_vector(), (std::vector<float>{-4, -4}));
}

TEST(Sgd, ALayerSeesItsUpdatedWeights) {
    axon::Generator gen{1};
    const axon::nn::Linear layer{1, 1, gen};
    const Tensor x = Tensor::ones({1, 1});
    const float before = layer.forward(x).item();

    Sgd optimizer{layer.parameters(), 0.25f};
    axon::sum(layer.forward(x)).backward(); // gradient 1 for the weight and for the bias
    optimizer.step();
    EXPECT_NEAR(layer.forward(x).item(), before - 0.5f, 1e-6f);
}

TEST(Sgd, SkipsAParameterWithoutAGradient) {
    const Tensor used = param({}, {1});
    const Tensor unused = param({2}, {3, 4});
    Sgd optimizer{{used, unused}, 0.25f, 0.5f};
    step_with_gradient_two(optimizer, used);
    EXPECT_EQ(used.item(), 0.5f);
    EXPECT_EQ(unused.to_vector(), (std::vector<float>{3, 4}));

    // Also when it is already moving: the velocity from the first step is not applied.
    optimizer.zero_grad();
    optimizer.step();
    EXPECT_EQ(used.item(), 0.5f);
}

TEST(Sgd, SizeZeroParameterAndNoParametersAreFine) {
    const Tensor empty = param({2, 0}, {});
    Sgd optimizer{{empty}, 0.1f, 0.9f};
    EXPECT_NO_THROW(step_with_gradient_two(optimizer, empty));
    EXPECT_EQ(empty.shape(), (Shape{2, 0}));

    Sgd nothing{{}, 0.1f};
    EXPECT_NO_THROW(nothing.step());
    EXPECT_NO_THROW(nothing.zero_grad());
}

// ---- state of the parameters ----------------------------------------------

TEST(Sgd, ZeroGradClearsEveryGradient) {
    const Tensor a = param({}, {1});
    const Tensor b = param({}, {2});
    Sgd optimizer{{a, b}, 0.1f};
    (a * b).backward();
    ASSERT_TRUE(a.has_grad());
    ASSERT_TRUE(b.has_grad());
    optimizer.zero_grad();
    EXPECT_FALSE(a.has_grad());
    EXPECT_FALSE(b.has_grad());
}

TEST(Sgd, StepKeepsParametersAsLeavesAndLeaksNoGraph) {
    const std::size_t nodes_before = axon::autograd_live_nodes();
    const Tensor p = param({2}, {1, 2});
    Sgd optimizer{{p}, 0.1f, 0.9f};
    for (int i = 0; i < 3; ++i) {
        step_with_gradient_two(optimizer, p);
    }
    EXPECT_TRUE(p.is_leaf());
    EXPECT_TRUE(p.requires_grad());
    EXPECT_TRUE(axon::is_grad_enabled()); // step() restored the mode
    EXPECT_EQ(axon::autograd_live_nodes(), nodes_before);
}

// ---- invalid arguments ----------------------------------------------------

TEST(Sgd, InvalidLearningRateThrows) {
    const Tensor p = param({}, {1});
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const float lr : {0.0f, -0.1f, inf, -inf, nan}) {
        EXPECT_THROW((Sgd{{p}, lr}), axon::Error) << "lr " << lr;
    }
}

TEST(Sgd, InvalidMomentumThrows) {
    const Tensor p = param({}, {1});
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const float momentum : {-0.1f, 1.0f, 1.5f, inf, nan}) {
        EXPECT_THROW((Sgd{{p}, 0.1f, momentum}), axon::Error) << "momentum " << momentum;
    }
}

TEST(Sgd, ParametersMustBeLeavesThatRequireGrad) {
    const Tensor p = param({2}, {1, 2});
    const Tensor plain = Tensor::zeros({2});
    const Tensor non_leaf = p + p;
    EXPECT_THROW((Sgd{{p, plain}, 0.1f}), axon::Error);
    EXPECT_THROW((Sgd{{p, non_leaf}, 0.1f}), axon::Error);
}
