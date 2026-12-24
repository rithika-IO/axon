#pragma once

// Training a classifier and measuring how good it is. See docs/design/training.md.

#include "axon/data.hpp"
#include "axon/nn.hpp"

#include <cstddef>
#include <span>

namespace axon {

/// The fraction, from 0 to 1, of the images at `indices` whose largest score is at their label.
/// Works in batches of `batch_size`, which limits the memory used but does not change the result;
/// the last batch may be smaller. Records no graph and leaves the model unchanged.
/// Throws ShapeError when `indices` is empty and axon::Error when `batch_size` is 0.
[[nodiscard]] double accuracy(const nn::Module& model, const data::ImageDataset& dataset,
                              std::span<const std::size_t> indices, std::size_t batch_size = 256);

} // namespace axon
