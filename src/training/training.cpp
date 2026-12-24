#include "axon/autograd.hpp"
#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/nn.hpp"
#include "axon/ops.hpp"
#include "axon/tensor.hpp"
#include "axon/training.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace axon {

namespace {

void check_arguments(const std::string& function, std::span<const std::size_t> indices,
                     std::size_t batch_size) {
    if (indices.empty()) {
        throw ShapeError(function + ": needs at least one index");
    }
    if (batch_size == 0) { // the loop over the batches would never end
        throw Error(function + ": batch_size must be above 0");
    }
}

} // namespace

double accuracy(const nn::Module& model, const data::ImageDataset& dataset,
                std::span<const std::size_t> indices, std::size_t batch_size) {
    check_arguments("accuracy", indices, batch_size);
    const NoGradGuard no_grad; // argmax has no gradient rule (D18), and no graph saves memory
    std::size_t correct = 0;
    std::span<const std::size_t> remaining = indices;
    while (!remaining.empty()) {
        const std::size_t count = std::min(batch_size, remaining.size());
        const data::Batch batch = data::make_batch(dataset, remaining.first(count));
        remaining = remaining.subspan(count);

        const std::vector<float> predicted = argmax(model.forward(batch.images), 1).to_vector();
        for (std::size_t i = 0; i < count; ++i) {
            if (static_cast<std::size_t>(predicted[i]) == batch.labels[i]) {
                ++correct;
            }
        }
    }
    return static_cast<double>(correct) / static_cast<double>(indices.size());
}

} // namespace axon
