#pragma once

#include <cstddef>
#include <cstdint>
#include <random>

namespace axon {

/// Seeded source of random numbers for weight initialization and data shuffling.
///
/// Uses std::mt19937, whose output sequence the C++ standard fixes exactly, with our own
/// uniform and normal transforms instead of std::uniform_real_distribution and
/// std::normal_distribution, whose algorithms differ between standard libraries.
class Generator {
public:
    explicit Generator(std::uint32_t seed);

    // Copying would silently duplicate the random stream, so it is disabled.
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;
    Generator(Generator&&) noexcept = default;
    Generator& operator=(Generator&&) noexcept = default;
    ~Generator() = default;

    /// A value between low and high. Throws axon::Error unless low < high.
    [[nodiscard]] float uniform(float low, float high);

    /// A value from a normal distribution. Throws axon::Error unless stddev >= 0.
    [[nodiscard]] float normal(float mean, float stddev);

    /// A whole number from 0 to n - 1, all equally likely (D26).
    /// Throws axon::Error when n is 0 or above 2^32.
    [[nodiscard]] std::size_t below(std::size_t n);

private:
    [[nodiscard]] double uniform01();
    [[nodiscard]] double standard_normal();

    std::mt19937 engine_;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

} // namespace axon
