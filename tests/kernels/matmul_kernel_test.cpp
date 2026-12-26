#include "axon/generator.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "kernels/matmul.hpp"

using axon::Generator;
using axon::kernels::matmul_naive;
using axon::kernels::matmul_tiled;

namespace {

constexpr float garbage = 123.0f; // a kernel must overwrite whatever is in c

struct Sizes {
    std::size_t m;
    std::size_t k;
    std::size_t n;
};

// Below, at and above the group size 4 and the tile size 64.
std::vector<Sizes> all_sizes() {
    const std::vector<std::size_t> inner{1, 2, 3, 4, 5, 63, 64, 65, 67, 128, 131};
    std::vector<Sizes> all;
    for (const std::size_t m : std::vector<std::size_t>{1, 7}) {
        for (const std::size_t k : inner) {
            for (const std::size_t n : std::vector<std::size_t>{1, 3, 16, 33}) {
                all.push_back({m, k, n});
            }
        }
    }
    return all;
}

// `count` whole numbers from -4 to 4. Their products and sums are exact in float.
std::vector<float> whole_numbers(std::size_t count, Generator& gen) {
    std::vector<float> values(count);
    for (float& value : values) {
        value = static_cast<float>(gen.below(9)) - 4.0f;
    }
    return values;
}

std::vector<float> fractions(std::size_t count, Generator& gen) {
    std::vector<float> values(count);
    for (float& value : values) {
        value = gen.uniform(-1.0f, 1.0f);
    }
    return values;
}

} // namespace

TEST(MatmulTiled, EqualsNaiveOnWholeNumbers) {
    Generator gen{1};
    for (const auto& [m, k, n] : all_sizes()) {
        const std::vector<float> a = whole_numbers(m * k, gen);
        const std::vector<float> b = whole_numbers(k * n, gen);
        std::vector<float> naive(m * n, garbage);
        std::vector<float> tiled(m * n, garbage);
        matmul_naive(a.data(), b.data(), naive.data(), m, k, n);
        matmul_tiled(a.data(), b.data(), tiled.data(), m, k, n);
        EXPECT_EQ(tiled, naive) << m << " x " << k << " x " << n;
    }
}

// Not compared for equality: the compiler may round a * b + c once in one kernel and twice in the
// other.
TEST(MatmulTiled, IsCloseToNaiveOnFractions) {
    Generator gen{2};
    for (const auto& [m, k, n] : all_sizes()) {
        const std::vector<float> a = fractions(m * k, gen);
        const std::vector<float> b = fractions(k * n, gen);
        std::vector<float> naive(m * n, garbage);
        std::vector<float> tiled(m * n, garbage);
        matmul_naive(a.data(), b.data(), naive.data(), m, k, n);
        matmul_tiled(a.data(), b.data(), tiled.data(), m, k, n);
        for (std::size_t i = 0; i < m * n; ++i) {
            EXPECT_NEAR(tiled[i], naive[i], 1e-4f)
                << m << " x " << k << " x " << n << ", element " << i;
        }
    }
}

TEST(MatmulTiled, ZeroInnerSizeGivesZeros) {
    const std::vector<float> empty;
    std::vector<float> c(6, garbage);
    matmul_tiled(empty.data(), empty.data(), c.data(), 2, 0, 3);
    EXPECT_EQ(c, std::vector<float>(6, 0.0f));
}

TEST(MatmulTiled, ZeroTimesInfinityIsNaN) {
    // With k = 5, rows 0 to 3 of b form a group of four and row 4 is left over.
    const std::vector<float> a(5, 0.0f);
    for (std::size_t p = 0; p < 5; ++p) {
        std::vector<float> b(5, 1.0f);
        b[p] = std::numeric_limits<float>::infinity();
        std::vector<float> c(1, garbage);
        matmul_tiled(a.data(), b.data(), c.data(), 1, 5, 1);
        EXPECT_TRUE(std::isnan(c[0])) << "infinity in row " << p;
    }
}
