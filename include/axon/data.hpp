#pragma once

// Loading and batching training data. See docs/design/data.md.

#include "axon/generator.hpp"

#include <cstddef>
#include <vector>

namespace axon::data {

/// The numbers 0 to n - 1 in a random order, every order being equally likely (D26). The same
/// generator state gives the same order on every platform.
[[nodiscard]] std::vector<std::size_t> shuffled_indices(std::size_t n, Generator& gen);

} // namespace axon::data
