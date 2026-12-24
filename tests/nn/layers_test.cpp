#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/nn.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

using axon::Generator;
using axon::NoGradGuard;
using axon::Shape;
using axon::Tensor;
using axon::nn::Linear;
using axon::nn::Mlp;
using axon::nn::Module;
using axon::nn::ReLU;
using axon::nn::Sequential;

// Checked by the compiler: modules cannot be copied or moved, and are deleted correctly
// through a Module pointer.
static_assert(!std::is_copy_constructible_v<Linear> && !std::is_copy_assignable_v<Linear>);
static_assert(!std::is_move_constructible_v<Linear> && !std::is_move_assignable_v<Linear>);
static_assert(std::has_virtual_destructor_v<Module>);

namespace {

// Overwrites the parameters of a Linear(2, 3) with known values, through its handles.
void set_known_weights(const Linear& layer) {
    const NoGradGuard no_grad;
    std::vector<Tensor> params = layer.parameters();
    params[0].copy_from(Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6}));
    params[1].copy_from(Tensor::from_vector({3}, {10, 20, 30}));
}

} // namespace

// ---- Linear ---------------------------------------------------------------

TEST(Linear, ComputesMatmulPlusBias) {
    Generator gen{1};
    const Linear layer{2, 3, gen};
    set_known_weights(layer);
    const Tensor y = layer.forward(Tensor::from_vector({2, 2}, {1, 1, 2, 0}));
    EXPECT_EQ(y.shape(), (Shape{2, 3}));
    // Row 0: {1 + 4, 2 + 5, 3 + 6} + bias; row 1: 2 * {1, 2, 3} + bias.
    EXPECT_EQ(y.to_vector(), (std::vector<float>{15, 27, 39, 12, 24, 36}));
}

TEST(Linear, ParametersAreWeightThenBiasAndRequireGrad) {
    Generator gen{1};
    const Linear layer{2, 3, gen};
    const std::vector<Tensor> params = layer.parameters();
    ASSERT_EQ(params.size(), 2U);
    EXPECT_EQ(params[0].shape(), (Shape{2, 3}));
    EXPECT_EQ(params[1].shape(), (Shape{3}));
    for (const Tensor& p : params) {
        EXPECT_TRUE(p.requires_grad());
        EXPECT_TRUE(p.is_leaf());
    }
    EXPECT_EQ(params[1].to_vector(), std::vector<float>(3, 0.0f)); // biases start at 0 (D21)
}

TEST(Linear, ParametersShareStorageWithTheLayer) {
    Generator gen{1};
    const Linear layer{2, 3, gen};
    const std::vector<Tensor> first = layer.parameters();
    const std::vector<Tensor> second = layer.parameters();
    EXPECT_TRUE(first[0].shares_storage_with(second[0]));
    EXPECT_TRUE(first[1].shares_storage_with(second[1]));
}

TEST(Linear, SameSeedGivesTheSameWeights) {
    Generator gen_a{7};
    Generator gen_b{7};
    Generator gen_c{8};
    const Linear a{4, 5, gen_a};
    const Linear b{4, 5, gen_b};
    const Linear c{4, 5, gen_c};
    EXPECT_EQ(a.parameters()[0].to_vector(), b.parameters()[0].to_vector());
    EXPECT_NE(a.parameters()[0].to_vector(), c.parameters()[0].to_vector());
}

TEST(Linear, WeightsFollowHeUniformInitialization) {
    Generator gen{42};
    const Linear layer{784, 128, gen};
    const std::vector<float> weights = layer.parameters()[0].to_vector();
    const double bound = std::sqrt(6.0 / 784.0);
    const double count = static_cast<double>(weights.size());

    double sum = 0.0;
    double largest = 0.0;
    for (const float w : weights) {
        sum += static_cast<double>(w);
        largest = std::fmax(largest, std::abs(static_cast<double>(w)));
    }
    const double mean = sum / count;
    double squares = 0.0;
    for (const float w : weights) {
        const double d = static_cast<double>(w) - mean;
        squares += d * d;
    }

    EXPECT_LE(largest, bound * (1.0 + 1e-6)); // the slack allows for rounding to float
    const double expected = std::sqrt(2.0 / 784.0);
    EXPECT_NEAR(std::sqrt(squares / count), expected, 0.05 * expected);
}

TEST(Linear, GradientsReachWeightAndBias) {
    Generator gen{1};
    const Linear layer{2, 3, gen};
    axon::sum(layer.forward(Tensor::from_vector({2, 2}, {1, 1, 2, 0}))).backward();
    const std::vector<Tensor> params = layer.parameters();
    // Each weight's gradient is the column sum of x for its input; each bias is used twice.
    EXPECT_EQ(params[0].grad().to_vector(), (std::vector<float>{3, 3, 3, 1, 1, 1}));
    EXPECT_EQ(params[1].grad().to_vector(), (std::vector<float>{2, 2, 2}));
}

TEST(Linear, EmptyBatchGivesAnEmptyResult) {
    Generator gen{1};
    const Linear layer{2, 3, gen};
    EXPECT_EQ(layer.forward(Tensor::zeros({0, 2})).shape(), (Shape{0, 3}));
}

TEST(Linear, WrongInputShapeThrowsShapeError) {
    Generator gen{1};
    const Linear layer{2, 3, gen};
    EXPECT_THROW(static_cast<void>(layer.forward(Tensor::zeros({4, 3}))), axon::ShapeError);
    EXPECT_THROW(static_cast<void>(layer.forward(Tensor::zeros({2}))), axon::ShapeError);
}

TEST(Linear, SizeZeroThrowsShapeError) {
    Generator gen{1};
    EXPECT_THROW((Linear{0, 3, gen}), axon::ShapeError);
    EXPECT_THROW((Linear{3, 0, gen}), axon::ShapeError);
}

// ---- ReLU -----------------------------------------------------------------

TEST(ReLU, AppliesReluAndHasNoParameters) {
    const ReLU layer;
    const Tensor y = layer.forward(Tensor::from_vector({2, 2}, {-1, 0, 2, -3}));
    EXPECT_EQ(y.shape(), (Shape{2, 2}));
    EXPECT_EQ(y.to_vector(), (std::vector<float>{0, 0, 2, 0}));
    EXPECT_TRUE(layer.parameters().empty());
}

// ---- Sequential -----------------------------------------------------------

TEST(Sequential, EmptyReturnsItsInput) {
    const Sequential net;
    const Tensor x = Tensor::from_vector({2}, {1, 2});
    const Tensor y = net.forward(x);
    EXPECT_TRUE(y.shares_storage_with(x));
    EXPECT_EQ(y.to_vector(), (std::vector<float>{1, 2}));
    EXPECT_TRUE(net.parameters().empty());
}

TEST(Sequential, RunsModulesInTheOrderTheyWereAdded) {
    Generator gen{1};
    Sequential net;
    net.add<Linear>(1, 1, gen).add<ReLU>();
    {
        const NoGradGuard no_grad;
        net.parameters()[0].copy_from(Tensor::full({1, 1}, -1.0f));
    }
    // relu(-x). Running relu first would give -relu(x), which is {-2, 0}.
    const Tensor y = net.forward(Tensor::from_vector({2, 1}, {2, -3}));
    EXPECT_EQ(y.to_vector(), (std::vector<float>{0, 3}));
}

TEST(Sequential, ConcatenatesParametersInOrder) {
    Generator gen{1};
    Sequential net;
    net.add<Linear>(2, 3, gen).add<ReLU>().add<Linear>(3, 1, gen);
    std::vector<Shape> shapes;
    for (const Tensor& p : net.parameters()) {
        shapes.push_back(p.shape());
    }
    EXPECT_EQ(shapes, (std::vector<Shape>{{2, 3}, {3}, {3, 1}, {1}}));
}

TEST(Sequential, GradientsReachEveryParameter) {
    Generator gen{1};
    Sequential net;
    net.add<Linear>(2, 3, gen).add<ReLU>().add<Linear>(3, 1, gen);
    axon::sum(net.forward(Tensor::ones({4, 2}))).backward();
    const std::vector<Tensor> params = net.parameters();
    ASSERT_EQ(params.size(), 4U);
    for (std::size_t i = 0; i < params.size(); ++i) {
        ASSERT_TRUE(params[i].has_grad()) << "parameter " << i;
        EXPECT_EQ(params[i].grad().shape(), params[i].shape()) << "parameter " << i;
    }
}

TEST(Sequential, WrongInputSizeThrowsShapeError) {
    Generator gen{1};
    Sequential net;
    net.add<Linear>(2, 3, gen).add<ReLU>();
    EXPECT_THROW(static_cast<void>(net.forward(Tensor::zeros({4, 5}))), axon::ShapeError);
}

// ---- Mlp ------------------------------------------------------------------

TEST(Mlp, MatchesTheEquivalentSequential) {
    Generator gen_a{5};
    Generator gen_b{5};
    const Mlp mlp{{3, 4, 5, 2}, gen_a};
    Sequential net;
    net.add<Linear>(3, 4, gen_b).add<ReLU>().add<Linear>(4, 5, gen_b).add<ReLU>();
    net.add<Linear>(5, 2, gen_b);
    const Tensor x = Tensor::from_vector({2, 3}, {1, -2, 3, -4, 5, -6});
    EXPECT_EQ(mlp.forward(x).to_vector(), net.forward(x).to_vector());
}

TEST(Mlp, HasNoReluAfterTheLastLayer) {
    Generator gen{1};
    const Mlp mlp{{1, 1}, gen};
    const NoGradGuard no_grad;
    mlp.parameters()[0].copy_from(Tensor::full({1, 1}, -1.0f));
    EXPECT_EQ(mlp.forward(Tensor::ones({1, 1})).item(), -1.0f); // relu would give 0
}

TEST(Mlp, ParametersAreWeightAndBiasOfEachLayerInOrder) {
    Generator gen{1};
    const Mlp mlp{{3, 4, 2}, gen};
    std::vector<Shape> shapes;
    for (const Tensor& p : mlp.parameters()) {
        shapes.push_back(p.shape());
        EXPECT_TRUE(p.requires_grad());
    }
    EXPECT_EQ(shapes, (std::vector<Shape>{{3, 4}, {4}, {4, 2}, {2}}));
    EXPECT_EQ(mlp.sizes(), (std::vector<std::size_t>{3, 4, 2}));
}

TEST(Mlp, InvalidSizesThrowShapeError) {
    Generator gen{1};
    EXPECT_THROW((Mlp{std::vector<std::size_t>{}, gen}), axon::ShapeError);
    EXPECT_THROW((Mlp{std::vector<std::size_t>{3}, gen}), axon::ShapeError);
    EXPECT_THROW((Mlp{std::vector<std::size_t>{3, 0, 2}, gen}), axon::ShapeError);
}
