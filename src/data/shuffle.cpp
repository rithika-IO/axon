#include "axon/data.hpp"
#include "axon/generator.hpp"

#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace axon::data {

std::vector<std::size_t> shuffled_indices(std::size_t n, Generator& gen) {
    std::vector<std::size_t> indices(n);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    // Fisher-Yates: fill the positions from the back, each with a random pick from the elements
    // that have not been placed yet, which are the first i.
    for (std::size_t i = n; i > 1; --i) {
        std::swap(indices[i - 1], indices[gen.below(i)]);
    }
    return indices;
}

} // namespace axon::data
