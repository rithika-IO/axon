#include "axon/autograd.hpp"
#include "axon/generator.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "support/gradcheck.hpp"

using axon::Generator;
using axon::NoGradGuard;
using axon::Shape;
using axon::Tensor;
using axon::test::gradcheck;

namespace {

Tensor random_param(const Shape& shape, Generator& gen) {
    Tensor t = Tensor::uniform(shape, -1.0f, 1.0f, gen);
    t.set_requires_grad(true);
    return t;
}

// How the scalar loss is formed: loss = sum(op(...) * w), where w is a fixed random weight
// tensor with the output's shape. With a plain sum every output element would get gradient 1,
// which could hide a rule that sends a gradient to the wrong element; the weights make each
// output element count differently. mul and the whole-tensor sum both have gradient rules.

using BinaryOp = Tensor (*)(const Tensor&, const Tensor&);

struct ShapePair {
    Shape a;
    Shape b;
};

// The same-shape case, the two broadcasting cases, and rank 0 on either side.
const std::vector<ShapePair> shape_pairs = {
    {{2, 3}, {2, 3}}, {{2, 3}, {3}}, {{2, 1}, {1, 3}}, {{}, {2, 3}}, {{2, 3}, {}},
};

::testing::AssertionResult check_binary(BinaryOp op, const ShapePair& shapes,
                                        std::uint32_t seed) {
    Generator gen{seed};
    const Tensor a = random_param(shapes.a, gen);
    const Tensor b = random_param(shapes.b, gen);
    const Tensor w = Tensor::uniform(axon::broadcast_shapes(shapes.a, shapes.b), -1.0f, 1.0f, gen);
    return gradcheck(
        [op, w](const std::vector<Tensor>& xs) { return axon::sum(op(xs[0], xs[1]) * w); },
        {a, b});
}

// An operation with one input. std::function rather than a function pointer, so that a lambda
// can capture further arguments such as dim.
using UnaryOp = std::function<Tensor(const Tensor&)>;

::testing::AssertionResult check_unary(const UnaryOp& op, const Shape& shape, std::uint32_t seed) {
    Generator gen{seed};
    const Tensor x = random_param(shape, gen);
    const Shape out_shape = op(x).shape(); // the weights need the output's shape
    const Tensor w = Tensor::uniform(out_shape, -1.0f, 1.0f, gen);
    return gradcheck([op, w](const std::vector<Tensor>& xs) { return axon::sum(op(xs[0]) * w); },
                     {x});
}

std::string label(const ShapePair& shapes) {
    return axon::shape_to_string(shapes.a) + " with " + axon::shape_to_string(shapes.b);
}

} // namespace

TEST(Gradcheck, Add) {
    for (const ShapePair& shapes : shape_pairs) {
        EXPECT_TRUE(check_binary(axon::add, shapes, 1)) << label(shapes);
    }
}

TEST(Gradcheck, Sub) {
    for (const ShapePair& shapes : shape_pairs) {
        EXPECT_TRUE(check_binary(axon::sub, shapes, 2)) << label(shapes);
    }
}

TEST(Gradcheck, Mul) {
    for (const ShapePair& shapes : shape_pairs) {
        EXPECT_TRUE(check_binary(axon::mul, shapes, 3)) << label(shapes);
    }
}

TEST(Gradcheck, Neg) {
    for (const Shape& shape : {Shape{2, 3}, Shape{3}, Shape{}}) {
        Generator gen{4};
        const Tensor x = random_param(shape, gen);
        const Tensor w = Tensor::uniform(shape, -1.0f, 1.0f, gen);
        EXPECT_TRUE(gradcheck(
            [w](const std::vector<Tensor>& xs) { return axon::sum(axon::neg(xs[0]) * w); }, {x}))
            << axon::shape_to_string(shape);
    }
}

TEST(Gradcheck, SumAlongEachDim) {
    for (const std::size_t dim : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
        for (const bool keepdim : {false, true}) {
            const auto op = [dim, keepdim](const Tensor& x) { return axon::sum(x, dim, keepdim); };
            EXPECT_TRUE(check_unary(op, {2, 3, 4}, 6)) << "dim " << dim << ", keepdim " << keepdim;
        }
    }
}

TEST(Gradcheck, Mean) {
    for (const Shape& shape : {Shape{2, 3, 4}, Shape{3}, Shape{}}) {
        EXPECT_TRUE(check_unary([](const Tensor& x) { return axon::mean(x); }, shape, 7))
            << axon::shape_to_string(shape);
    }
}

TEST(Gradcheck, MeanAlongEachDim) {
    for (const std::size_t dim : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
        for (const bool keepdim : {false, true}) {
            const auto op = [dim, keepdim](const Tensor& x) { return axon::mean(x, dim, keepdim); };
            EXPECT_TRUE(check_unary(op, {2, 3, 4}, 8)) << "dim " << dim << ", keepdim " << keepdim;
        }
    }
}

TEST(Gradcheck, Relu) {
    // Fixed inputs well away from 0 instead of random ones. relu has a corner at 0: if x - h
    // and x + h fall on different sides of it, the numeric difference mixes the slopes 0 and 1
    // and is wrong, even though the analytic gradient is right.
    Tensor x = Tensor::from_vector({2, 3}, {-2.0f, 0.5f, 1.5f, -0.5f, 3.0f, -1.0f});
    x.set_requires_grad(true);
    Generator gen{9};
    const Tensor w = Tensor::uniform({2, 3}, -1.0f, 1.0f, gen);
    EXPECT_TRUE(gradcheck(
        [w](const std::vector<Tensor>& xs) { return axon::sum(axon::relu(xs[0]) * w); }, {x}));
}

TEST(Gradcheck, Matmul) {
    const std::vector<ShapePair> matmul_shapes = {
        {{2, 3}, {3, 4}}, {{1, 3}, {3, 1}}, {{3, 1}, {1, 2}}, {{2, 0}, {0, 3}}, {{0, 3}, {3, 2}},
    };
    for (const ShapePair& shapes : matmul_shapes) {
        Generator gen{10};
        const Tensor a = random_param(shapes.a, gen);
        const Tensor b = random_param(shapes.b, gen);
        const Tensor w = Tensor::uniform({shapes.a[0], shapes.b[1]}, -1.0f, 1.0f, gen);
        EXPECT_TRUE(gradcheck(
            [w](const std::vector<Tensor>& xs) {
                return axon::sum(axon::matmul(xs[0], xs[1]) * w);
            },
            {a, b}))
            << label(shapes);
    }
}

TEST(Gradcheck, MatmulWithANonContiguousLeaf) {
    Generator gen{11};
    Tensor a = Tensor::uniform({3, 2}, -1.0f, 1.0f, gen).transpose(0, 1); // (2, 3)
    a.set_requires_grad(true);
    ASSERT_FALSE(a.is_contiguous());
    const Tensor b = random_param({3, 4}, gen);
    const Tensor w = Tensor::uniform({2, 4}, -1.0f, 1.0f, gen);
    EXPECT_TRUE(gradcheck(
        [w](const std::vector<Tensor>& xs) { return axon::sum(axon::matmul(xs[0], xs[1]) * w); },
        {a, b}));
}

TEST(Gradcheck, MatmulOfATensorWithItself) {
    EXPECT_TRUE(check_unary([](const Tensor& x) { return axon::matmul(x, x); }, {3, 3}, 12));
}

TEST(Gradcheck, CompositeWithBroadcasting) {
    // Several rules chained, an input used on more than one path, and the operator forms.
    Generator gen{5};
    const Tensor x = random_param({2, 3}, gen);
    const Tensor y = random_param({3}, gen);
    const Tensor w = Tensor::uniform({2, 3}, -1.0f, 1.0f, gen);
    EXPECT_TRUE(gradcheck(
        [w](const std::vector<Tensor>& xs) {
            return axon::sum((xs[0] * xs[1] - xs[0]) * w + 2.0f * xs[1] * xs[1]);
        },
        {x, y}));
}

TEST(Gradcheck, ReportsAWrongAnalyticGradient) {
    // The copy is made under NoGradGuard, so the graph treats it as a constant: backward()
    // gives d sum(x * copy) / dx = x, while the true gradient of sum(x * x) is 2x.
    Tensor x = Tensor::from_vector({3}, {0.5f, -1.0f, 2.0f});
    x.set_requires_grad(true);
    const auto hides_a_path = [](const std::vector<Tensor>& xs) {
        const Tensor copy = [&] {
            const NoGradGuard no_grad;
            return xs[0].clone();
        }();
        return axon::sum(xs[0] * copy);
    };

    const ::testing::AssertionResult result = gradcheck(hides_a_path, {x});
    EXPECT_FALSE(static_cast<bool>(result));
    const std::string message = result.message();
    // Every element is reported, with its index, the analytic value and the numeric value
    // (about twice the analytic one, not exactly, so only its label is checked).
    for (const char* expected : {"input 0, element 0: analytic 0.5, numeric ",
                                 "input 0, element 1: analytic -1, numeric ",
                                 "input 0, element 2: analytic 2, numeric "}) {
        EXPECT_NE(message.find(expected), std::string::npos) << message;
    }
}
