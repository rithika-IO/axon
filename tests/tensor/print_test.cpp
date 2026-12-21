#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <ios>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using axon::Tensor;

namespace {

std::string to_string(const Tensor& t) {
    std::ostringstream out;
    out << t;
    return out.str();
}

// A tensor of the given shape holding 0, 1, 2, ... in row-major order.
Tensor iota(axon::Shape shape) {
    std::vector<float> values(axon::numel(shape));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i);
    }
    return Tensor::from_vector(std::move(shape), std::move(values));
}

} // namespace

// ---- layout by rank -------------------------------------------------------

TEST(Print, RankZero) {
    EXPECT_EQ(to_string(Tensor::full({}, 7.0f)), "tensor(7, shape=())");
}

TEST(Print, RankOne) {
    EXPECT_EQ(to_string(Tensor::from_vector({3}, {1, 2, 3})), "tensor([1, 2, 3], shape=(3))");
}

TEST(Print, RankTwo) {
    EXPECT_EQ(to_string(Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6})),
              "tensor([[1, 2, 3],\n"
              "        [4, 5, 6]], shape=(2, 3))");
    EXPECT_EQ(to_string(Tensor::from_vector({1, 3}, {1, 2, 3})),
              "tensor([[1, 2, 3]], shape=(1, 3))");
}

TEST(Print, RankThree) {
    EXPECT_EQ(to_string(Tensor::from_vector({2, 1, 2}, {1, 2, 3, 4})),
              "tensor([[[1, 2]],\n"
              "        [[3, 4]]], shape=(2, 1, 2))");
    EXPECT_EQ(to_string(Tensor::from_vector({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8})),
              "tensor([[[1, 2],\n"
              "         [3, 4]],\n"
              "        [[5, 6],\n"
              "         [7, 8]]], shape=(2, 2, 2))");
}

TEST(Print, SizeZeroDimension) {
    EXPECT_EQ(to_string(Tensor::zeros({0, 3})), "tensor([], shape=(0, 3))");
    EXPECT_EQ(to_string(Tensor::zeros({3, 0})), "tensor([], shape=(3, 0))");
    EXPECT_EQ(to_string(Tensor::zeros({0})), "tensor([], shape=(0))");
}

TEST(Print, TransposedTensor) {
    const Tensor t = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6}).transpose(0, 1);
    ASSERT_FALSE(t.is_contiguous());
    EXPECT_EQ(to_string(t), "tensor([[1, 4],\n"
                            "        [2, 5],\n"
                            "        [3, 6]], shape=(3, 2))");
}

// ---- large tensors --------------------------------------------------------

TEST(Print, LargeTensorIsSummarised) {
    EXPECT_EQ(to_string(iota({2, 501})), "tensor([0, 1, 2, 3, 4, 5, ...], shape=(2, 501))");
}

TEST(Print, ThousandElementsPrintInFull) {
    const std::string text = to_string(iota({1000}));
    EXPECT_EQ(text.find("..."), std::string::npos);
    const std::string ending = "998, 999], shape=(1000))";
    ASSERT_GE(text.size(), ending.size());
    EXPECT_EQ(text.substr(text.size() - ending.size()), ending);
}

// ---- stream behaviour -----------------------------------------------------

TEST(Print, UsesStreamFloatFormatting) {
    std::ostringstream out;
    out.precision(3);
    out << Tensor::from_vector({2}, {3.14159f, 0.5f});
    EXPECT_EQ(out.str(), "tensor([3.14, 0.5], shape=(2))");
}

TEST(Print, Chains) {
    std::ostringstream out;
    out << Tensor::from_vector({1}, {1}) << Tensor::full({}, 2.0f);
    EXPECT_EQ(out.str(), "tensor([1], shape=(1))tensor(2, shape=())");
}

TEST(Print, LeavesStreamFormattingUnchanged) {
    std::ostringstream out;
    out << std::fixed;
    out.precision(3);
    out.fill('*');
    const std::ios_base::fmtflags flags = out.flags();

    out << Tensor::from_vector({2, 2}, {1.5f, 2, 3, 4});

    EXPECT_EQ(out.flags(), flags);
    EXPECT_EQ(out.precision(), 3);
    EXPECT_EQ(out.fill(), '*');
}
