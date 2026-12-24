#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace axon::data {

Batch make_batch(const ImageDataset& dataset, std::span<const std::size_t> indices) {
    if (indices.empty()) {
        throw ShapeError("make_batch: a batch needs at least one index");
    }
    // load_mnist guarantees this, but an ImageDataset can also be filled in by hand.
    const std::size_t image_size = dataset.rows * dataset.cols;
    if (dataset.pixels.size() != dataset.size() * image_size) {
        throw ShapeError("make_batch: " + std::to_string(dataset.size()) + " images of " +
                         std::to_string(dataset.rows) + " x " + std::to_string(dataset.cols) +
                         " do not match " + std::to_string(dataset.pixels.size()) + " pixels");
    }
    for (const std::size_t index : indices) {
        if (index >= dataset.size()) {
            throw IndexError("make_batch: index " + std::to_string(index) +
                             " is out of range for " + std::to_string(dataset.size()) +
                             " images");
        }
    }

    std::vector<float> values;
    std::vector<std::size_t> labels;
    values.reserve(indices.size() * image_size);
    labels.reserve(indices.size());
    for (const std::size_t index : indices) {
        const auto image = std::span{dataset.pixels}.subspan(index * image_size, image_size);
        for (const std::uint8_t pixel : image) {
            values.push_back(static_cast<float>(pixel) / 255.0f);
        }
        labels.push_back(dataset.labels[index]);
    }
    return {Tensor::from_vector({indices.size(), image_size}, std::move(values)),
            std::move(labels)};
}

} // namespace axon::data
