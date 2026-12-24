#include "axon/errors.hpp"
#include "axon/generator.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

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

TEST(Generator, BelowGivesKnownValuesOnEveryPlatform) {
    // Computed with a separate mt19937 in Python, not with this code (D26).
    axon::Generator small{42};
    const std::vector<std::size_t> expected_small{2, 7, 6, 4, 6, 5, 0, 4, 0, 3};
    for (const std::size_t value : expected_small) {
        EXPECT_EQ(small.below(10), value);
    }
    // For n = 2^31 + 1 almost half of all draws are rejected: 6 of the first 11 here.
    axon::Generator large{42};
    const std::vector<std::size_t> expected_large{1608637542, 787846414, 670094950, 1914837113,
                                                  669991378};
    for (const std::size_t value : expected_large) {
        EXPECT_EQ(large.below(2147483649), value);
    }
}

TEST(Generator, BelowOneIsAlwaysZero) {
    axon::Generator gen{1};
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(gen.below(1), std::size_t{0});
    }
}

TEST(Generator, BelowGivesEveryValueAboutEquallyOften) {
    axon::Generator gen{42};
    std::array<int, 6> counts{};
    for (int i = 0; i < 60'000; ++i) {
        const std::size_t value = gen.below(6);
        ASSERT_LT(value, counts.size());
        ++counts[value];
    }
    for (const int count : counts) {
        EXPECT_NEAR(count, 10'000, 500); // more than 5 standard deviations (about 91 each)
    }
}

TEST(Generator, BelowAcceptsTwoToThe32AndRejectsInvalidSizes) {
    axon::Generator gen{5489};
    EXPECT_EQ(gen.below(4294967296), std::size_t{3499211612}); // the raw first draw
    EXPECT_THROW(static_cast<void>(gen.below(0)), axon::Error);
    EXPECT_THROW(static_cast<void>(gen.below(4294967297)), axon::Error);
}

TEST(Generator, RejectsInvalidArguments) {
    axon::Generator gen{1};
    EXPECT_THROW(static_cast<void>(gen.uniform(1.0f, 1.0f)), axon::Error);
    EXPECT_THROW(static_cast<void>(gen.uniform(2.0f, 1.0f)), axon::Error);
    EXPECT_THROW(static_cast<void>(gen.normal(0.0f, -1.0f)), axon::Error);
    EXPECT_THROW(static_cast<void>(gen.normal(0.0f, std::nanf(""))), axon::Error);
}
