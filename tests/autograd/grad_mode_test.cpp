#include "axon/autograd.hpp"

#include <stdexcept>

#include <gtest/gtest.h>

TEST(GradMode, EnabledByDefault) {
    EXPECT_TRUE(axon::is_grad_enabled());
}

TEST(GradMode, GuardDisables) {
    {
        const axon::NoGradGuard no_grad;
        EXPECT_FALSE(axon::is_grad_enabled());
    }
    EXPECT_TRUE(axon::is_grad_enabled());
}

TEST(GradMode, NestedGuardsRestore) {
    {
        const axon::NoGradGuard outer;
        {
            const axon::NoGradGuard inner;
            EXPECT_FALSE(axon::is_grad_enabled());
        }
        // The inner guard restores what it found (disabled), not the default.
        EXPECT_FALSE(axon::is_grad_enabled());
    }
    EXPECT_TRUE(axon::is_grad_enabled());
}

TEST(GradMode, RestoredWhenExceptionLeavesScope) {
    try {
        const axon::NoGradGuard no_grad;
        throw std::runtime_error("leave the scope early");
    } catch (const std::runtime_error&) {
        // The guard's destructor ran while the exception left the try block.
    }
    EXPECT_TRUE(axon::is_grad_enabled());
}
