#include "axon/version.hpp"

#include <algorithm>
#include <string_view>

#include <gtest/gtest.h>

TEST(Version, IsNotEmpty) {
    EXPECT_FALSE(axon::version().empty());
}

TEST(Version, HasMajorMinorPatchFormat) {
    const std::string_view v = axon::version();
    EXPECT_EQ(std::count(v.begin(), v.end(), '.'), 2);
}
