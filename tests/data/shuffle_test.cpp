#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

using axon::Generator;
using axon::data::Split;
using axon::data::split_indices;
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

TEST(Shuffle, KeepsTheSameElements) {
    // Neither 0 to n - 1 nor all different, like the training half of a split.
    std::vector<std::size_t> indices{50, 7, 7, 1000, 3, 42, 8, 99};
    const std::vector<std::size_t> before = indices;
    Generator gen{5};
    axon::data::shuffle(indices, gen);
    EXPECT_NE(indices, before);
    EXPECT_TRUE(std::is_permutation(indices.begin(), indices.end(), before.begin(), before.end()));
}

TEST(Shuffle, ZeroAndOneElement) {
    Generator gen{1};
    std::vector<std::size_t> none;
    axon::data::shuffle(none, gen);
    EXPECT_TRUE(none.empty());
    std::vector<std::size_t> one{7};
    axon::data::shuffle(one, gen);
    EXPECT_EQ(one, (std::vector<std::size_t>{7}));
}

TEST(SplitIndices, HoldsOutTheLastShuffledIndices) {
    // The known order above, cut after 7 elements.
    Generator gen{42};
    const Split split = split_indices(10, 3, gen);
    EXPECT_EQ(split.training, (std::vector<std::size_t>{1, 3, 9, 7, 6, 0, 8}));
    EXPECT_EQ(split.validation, (std::vector<std::size_t>{4, 5, 2}));
}

TEST(SplitIndices, EveryIndexIsInExactlyOnePart) {
    Generator gen{7};
    const Split split = split_indices(1000, 100, gen);
    EXPECT_EQ(split.training.size(), std::size_t{900});
    EXPECT_EQ(split.validation.size(), std::size_t{100});
    std::vector<std::size_t> all = split.training;
    all.insert(all.end(), split.validation.begin(), split.validation.end());
    std::sort(all.begin(), all.end());
    for (std::size_t i = 0; i < all.size(); ++i) {
        EXPECT_EQ(all[i], i); // a repeated index would leave another one out
    }
}

TEST(SplitIndices, SmallestPartsHaveOneIndex) {
    Generator gen{1};
    const Split split = split_indices(2, 1, gen);
    EXPECT_EQ(split.training.size(), std::size_t{1});
    EXPECT_EQ(split.validation.size(), std::size_t{1});
}

TEST(SplitIndices, SameSeedGivesTheSameSplit) {
    Generator a{3};
    Generator b{3};
    const Split first = split_indices(100, 20, a);
    const Split second = split_indices(100, 20, b);
    EXPECT_EQ(first.training, second.training);
    EXPECT_EQ(first.validation, second.validation);
}

TEST(SplitIndices, InvalidSizesThrow) {
    Generator gen{1};
    EXPECT_THROW(static_cast<void>(split_indices(10, 0, gen)), axon::Error);
    EXPECT_THROW(static_cast<void>(split_indices(10, 10, gen)), axon::Error);
    EXPECT_THROW(static_cast<void>(split_indices(10, 11, gen)), axon::Error);
    EXPECT_THROW(static_cast<void>(split_indices(0, 0, gen)), axon::Error);
}
