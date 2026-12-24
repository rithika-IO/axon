#include "axon/data.hpp"
#include "axon/generator.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

using axon::Generator;
using axon::data::shuffled_indices;

TEST(ShuffledIndices, KnownOrderOnEveryPlatform) {
    // Computed with a separate mt19937 and Fisher-Yates in Python, not with this code (D26).
    Generator gen{42};
    EXPECT_EQ(shuffled_indices(10, gen),
              (std::vector<std::size_t>{1, 3, 9, 7, 6, 0, 8, 4, 5, 2}));
}

TEST(ShuffledIndices, ContainsEveryIndexOnce) {
    Generator gen{7};
    std::vector<std::size_t> indices = shuffled_indices(1000, gen);
    EXPECT_FALSE(std::is_sorted(indices.begin(), indices.end()));
    std::sort(indices.begin(), indices.end());
    ASSERT_EQ(indices.size(), std::size_t{1000});
    for (std::size_t i = 0; i < indices.size(); ++i) {
        EXPECT_EQ(indices[i], i);
    }
}

TEST(ShuffledIndices, ZeroAndOneElement) {
    Generator gen{1};
    EXPECT_TRUE(shuffled_indices(0, gen).empty());
    EXPECT_EQ(shuffled_indices(1, gen), (std::vector<std::size_t>{0}));
}

TEST(ShuffledIndices, SameSeedGivesTheSameOrder) {
    Generator a{3};
    Generator b{3};
    const std::vector<std::size_t> first = shuffled_indices(100, a);
    EXPECT_EQ(first, shuffled_indices(100, b));
    EXPECT_NE(first, shuffled_indices(100, a)); // the next epoch gets a new order
}
