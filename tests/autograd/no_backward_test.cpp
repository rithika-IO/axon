#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/ops.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using axon::NoGradGuard;
using axon::Tensor;

namespace {

// One operation without a gradient rule, applied to a (2, 3) input `x`.
struct Case {
    std::string label;   // for failure messages
    std::string op_name; // the name the D18 error must start with
    std::function<Tensor(const Tensor&)> run;
};

std::vector<Case> cases() {
    return {
        {"div", "div", [](const Tensor& x) { return axon::div(x, Tensor::ones({3})); }},
        {"div (x as divisor)", "div",
         [](const Tensor& x) { return axon::div(Tensor::ones({3}), x); }},
        {"x / 2.0f", "div", [](const Tensor& x) { return x / 2.0f; }},
        {"2.0f / x", "div", [](const Tensor& x) { return 2.0f / x; }},
        {"relu", "relu", [](const Tensor& x) { return axon::relu(x); }},
        {"exp", "exp", [](const Tensor& x) { return axon::exp(x); }},
        {"log", "log", [](const Tensor& x) { return axon::log(x); }},
        {"matmul (left)", "matmul",
         [](const Tensor& x) { return axon::matmul(x, Tensor::ones({3, 2})); }},
        {"matmul (right)", "matmul",
         [](const Tensor& x) { return axon::matmul(Tensor::ones({2, 2}), x); }},
        {"sum along a dim", "sum", [](const Tensor& x) { return axon::sum(x, 0); }},
        {"sum along a dim, keepdim", "sum", [](const Tensor& x) { return axon::sum(x, 1, true); }},
        {"mean", "mean", [](const Tensor& x) { return axon::mean(x); }},
        {"mean along a dim", "mean", [](const Tensor& x) { return axon::mean(x, 0); }},
        {"max", "max", [](const Tensor& x) { return axon::max(x); }},
        {"max along a dim", "max", [](const Tensor& x) { return axon::max(x, 1); }},
        {"argmax", "argmax", [](const Tensor& x) { return axon::argmax(x, 1); }},
        {"reshape", "reshape", [](const Tensor& x) { return x.reshape({3, 2}); }},
        {"transpose", "transpose", [](const Tensor& x) { return x.transpose(0, 1); }},
        {"slice", "slice", [](const Tensor& x) { return x.slice(0, 0, 1); }},
        {"broadcast_to", "broadcast_to", [](const Tensor& x) { return x.broadcast_to({4, 2, 3}); }},
        {"contiguous", "contiguous", [](const Tensor& x) { return x.contiguous(); }},
        {"clone", "clone", [](const Tensor& x) { return x.clone(); }},
    };
}

// Positive values, so log is defined.
Tensor input() {
    return Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
}

Tensor param() {
    Tensor x = input();
    x.set_requires_grad(true);
    return x;
}

} // namespace

TEST(AutogradNoBackward, EachOpThrowsWhileRecordingAndNamesItself) {
    const Tensor x = param();
    for (const Case& c : cases()) {
        try {
            static_cast<void>(c.run(x));
            ADD_FAILURE() << c.label << ": expected axon::Error (D18)";
        } catch (const axon::Error& e) {
            const std::string message = e.what();
            EXPECT_EQ(message.rfind(c.op_name + ":", 0), 0U) << c.label << ": " << message;
            EXPECT_NE(message.find("D18"), std::string::npos) << c.label << ": " << message;
        }
    }
}

TEST(AutogradNoBackward, EachOpWorksUnderNoGradGuard) {
    const Tensor x = param();
    const NoGradGuard no_grad;
    for (const Case& c : cases()) {
        EXPECT_NO_THROW({
            const Tensor y = c.run(x);
            EXPECT_TRUE(y.is_leaf()) << c.label; // nothing was recorded
            if (c.op_name != "contiguous") {
                EXPECT_FALSE(y.requires_grad()) << c.label;
            }
        }) << c.label;
    }
    // contiguous() of a tensor that is already contiguous returns that same tensor, so it
    // keeps its requires_grad.
    EXPECT_TRUE(x.contiguous().requires_grad());
}

TEST(AutogradNoBackward, EachOpWorksOnInputsThatDoNotRequireGrad) {
    const Tensor x = input();
    for (const Case& c : cases()) {
        EXPECT_NO_THROW(static_cast<void>(c.run(x))) << c.label;
    }
}

TEST(AutogradNoBackward, SupportedOpsStillWorkWhileRecording) {
    // Their internal broadcast views and copies run in no-grad mode, so D18 never fires for
    // them, and neither does the work inside backward() (sum_to, the gradient rules).
    const Tensor x = param();
    Tensor b = Tensor::from_vector({3}, {1, 2, 3});
    b.set_requires_grad(true);
    const Tensor loss = axon::sum(-(x * b - b) + 1.0f);
    EXPECT_NO_THROW(loss.backward());
    EXPECT_EQ(b.grad().to_vector(), (std::vector<float>{-3, -5, -7})); // -(x0 + x1) + 2
}
