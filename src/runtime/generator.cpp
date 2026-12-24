#include "axon/generator.hpp"

#include "axon/errors.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>

namespace axon {

Generator::Generator(std::uint32_t seed) : engine_{seed} {}

float Generator::uniform(float low, float high) {
    if (!(low < high)) {
        throw Error("Generator::uniform: low must be less than high");
    }
    return static_cast<float>(low + (high - low) * uniform01());
}

float Generator::normal(float mean, float stddev) {
    if (!(stddev >= 0.0f)) {
        throw Error("Generator::normal: stddev must be zero or positive");
    }
    return static_cast<float>(mean + stddev * standard_normal());
}

std::size_t Generator::below(std::size_t n) {
    constexpr std::uint64_t two_pow_32 = std::uint64_t{1} << 32;
    if (n == 0 || n > two_pow_32) {
        throw Error("Generator::below: n must be from 1 to 2^32, got " + std::to_string(n));
    }
    // The 2^32 possible draws rarely divide evenly by n. Keeping only those below the largest
    // multiple of n leaves the same number of draws for every remainder, so none is favoured.
    const std::uint64_t limit = two_pow_32 - two_pow_32 % n;
    std::uint64_t draw = engine_();
    while (draw >= limit) {
        draw = engine_();
    }
    return static_cast<std::size_t>(draw % n);
}

double Generator::uniform01() {
    // 32 random bits divided by 2^32: a value in [0, 1), exact in a double.
    constexpr double two_pow_32 = 4294967296.0;
    return static_cast<double>(engine_()) / two_pow_32;
}

double Generator::standard_normal() {
    // Box-Muller: two uniform values become two independent standard normal values.
    // We return one now and keep the other for the next call.
    if (has_spare_) {
        has_spare_ = false;
        return spare_;
    }
    const double u1 = 1.0 - uniform01(); // in (0, 1], so log(u1) is finite
    const double u2 = uniform01();
    const double radius = std::sqrt(-2.0 * std::log(u1));
    const double angle = 2.0 * std::numbers::pi * u2;

    spare_ = radius * std::sin(angle);
    has_spare_ = true;
    return radius * std::cos(angle);
}

} // namespace axon
