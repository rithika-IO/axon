#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"

#include <cstddef>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace axon::data {

void shuffle(std::span<std::size_t> indices, Generator& gen) {
    // Fisher-Yates: fill the positions from the back, each with a random pick from the elements
    // that have not been placed yet, which are the first i.
    for (std::size_t i = indices.size(); i > 1; --i) {
        std::swap(indices[i - 1], indices[gen.below(i)]);
    }
}

std::vector<std::size_t> shuffled_indices(std::size_t n, Generator& gen) {
    std::vector<std::size_t> indices(n);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    shuffle(indices, gen);
    return indices;
}

Split split_indices(std::size_t n, std::size_t held_out, Generator& gen) {
    if (held_out == 0 || held_out >= n) {
        throw Error("split_indices: held_out must be above 0 and below n = " + std::to_string(n) +
                    ", got " + std::to_string(held_out));
    }
    const std::vector<std::size_t> indices = shuffled_indices(n, gen);
    const std::span all{indices};
    const auto training = all.first(n - held_out);
    const auto validation = all.last(held_out);
    return {{training.begin(), training.end()}, {validation.begin(), validation.end()}};
}

} // namespace axon::data
