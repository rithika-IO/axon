#pragma once

// Training a classifier and measuring how good it is. See docs/design/training.md.

#include "axon/data.hpp"
#include "axon/nn.hpp"
#include "axon/optim.hpp"

#include <cstddef>
#include <span>

namespace axon {

/// The fraction, from 0 to 1, of the images at `indices` whose largest score is at their label.
/// Works in batches of `batch_size`, which limits the memory used but does not change the result;
/// the last batch may be smaller. Records no graph and leaves the model unchanged.
/// Throws ShapeError when `indices` is empty and axon::Error when `batch_size` is 0.
[[nodiscard]] double accuracy(const nn::Module& model, const data::ImageDataset& dataset,
                              std::span<const std::size_t> indices, std::size_t batch_size = 256);

/// Trains on the images at `order` once, in that order, with one optimizer step per batch of
/// `batch_size`; the last batch may be smaller. Shuffle `order` before each call. Returns the mean
/// loss per image, each measured just before the step that used the image.
///
/// `optimizer` must hold the parameters of `model`, i.e. Sgd{model.parameters(), ...}. With other
/// parameters the model would not change, and nothing would report it.
///
/// Throws ShapeError when `order` is empty, axon::Error when `batch_size` is 0, and axon::Error
/// when a loss is not finite, before the weights are updated from it (D31). After an error in a
/// later batch, the updates from the batches before it remain.
double train_epoch(const nn::Module& model, Sgd& optimizer, const data::ImageDataset& dataset,
                   std::span<const std::size_t> order, std::size_t batch_size);

} // namespace axon
