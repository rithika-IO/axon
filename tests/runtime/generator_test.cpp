#include "axon/errors.hpp"
#include "axon/generator.hpp"

#include <cmath>
#include <cstddef>

#include <gtest/gtest.h>

TEST(Generator, SameSeedGivesSameSequence) {
    axon::Generator a{42};
    axon::Generator b{42};
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(a.uniform(0.0f, 1.0f), b.uniform(0.0f, 1.0f));
        EXPECT_EQ(a.normal(0.0f, 1.0f), b.normal(0.0f, 1.0f));
    }
}

TEST(Generator, DifferentSeedsGiveDifferentValues) {
    axon::Generator a{1};
    axon::Generator b{2};
    EXPECT_NE(a.uniform(0.0f, 1.0f), b.uniform(0.0f, 1.0f));
}

TEST(Generator, KnownFirstValueOnEveryPlatform) {
    // The standard fixes mt19937's output: for seed 5489 the first draw is 3499211612.
    // 3499211612 / 2^32 rounded to float is 0.81472367. CI checks this on macOS and Linux.
    axon::Generator gen{5489};
    EXPECT_EQ(gen.uniform(0.0f, 1.0f), 0.81472367f);
}

TEST(Generator, UniformStaysInRange) {
    axon::Generator gen{7};
    for (int i = 0; i < 10'000; ++i) {
        const float x = gen.uniform(-2.0f, 3.0f);
        EXPECT_GE(x, -2.0f);
        EXPECT_LE(x, 3.0f);
    }
}

TEST(Generator, NormalHasRequestedMeanAndStddev) {
    axon::Generator gen{123};
    constexpr std::size_t count = 100'000;
    double sum = 0.0;
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double x = gen.normal(5.0f, 2.0f);
        sum += x;
        sum_sq += x * x;
    }
    const double n = static_cast<double>(count);
    const double mean = sum / n;
    const double stddev = std::sqrt(sum_sq / n - mean * mean);
    EXPECT_NEAR(mean, 5.0, 0.05);
    EXPECT_NEAR(stddev, 2.0, 0.05);
}

TEST(Generator, RejectsInvalidArguments) {
    axon::Generator gen{1};
    EXPECT_THROW(static_cast<void>(gen.uniform(1.0f, 1.0f)), axon::Error);
    EXPECT_THROW(static_cast<void>(gen.uniform(2.0f, 1.0f)), axon::Error);
    EXPECT_THROW(static_cast<void>(gen.normal(0.0f, -1.0f)), axon::Error);
    EXPECT_THROW(static_cast<void>(gen.normal(0.0f, std::nanf(""))), axon::Error);
}
