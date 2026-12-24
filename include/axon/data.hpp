#pragma once

// Loading and batching training data. See docs/design/data.md.

#include "axon/generator.hpp"
#include "axon/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace axon::data {

/// Puts `indices` into a random order, in place, every order being equally likely (D26). The same
/// generator state gives the same order on every platform.
void shuffle(std::span<std::size_t> indices, Generator& gen);

/// The numbers 0 to n - 1 in a random order, as shuffle() produces it.
[[nodiscard]] std::vector<std::size_t> shuffled_indices(std::size_t n, Generator& gen);

/// Indices of a dataset in two groups that have no index in common.
struct Split {
    std::vector<std::size_t> training;
    std::vector<std::size_t> validation;
};

/// Shuffles the numbers 0 to n - 1 and holds out the last `held_out` of them for validation (D28).
/// Throws axon::Error unless 0 < held_out < n, so neither group is empty.
[[nodiscard]] Split split_indices(std::size_t n, std::size_t held_out, Generator& gen);

/// Grayscale images of one size, each with a label. Everything stays as bytes (D25).
struct ImageDataset {
    std::size_t rows;                 // height of every image
    std::size_t cols;                 // width of every image
    std::vector<std::uint8_t> pixels; // size() * rows * cols values, image by image, row by row
    std::vector<std::uint8_t> labels; // one per image

    /// Number of images.
    [[nodiscard]] std::size_t size() const noexcept { return labels.size(); }
};

/// Reads an MNIST image file and its label file, both unpacked IDX files. The files are not
/// trusted (D24): throws axon::Error naming the file when one is missing, damaged or of the wrong
/// kind, when a label is above 9, or when the two files have different counts.
[[nodiscard]] ImageDataset load_mnist(const std::filesystem::path& images,
                                      const std::filesystem::path& labels);

/// Some images of a dataset, ready for training.
struct Batch {
    Tensor images;                   // (number of images, rows * cols), values in [0, 1]
    std::vector<std::size_t> labels; // one per image, as softmax_cross_entropy expects them
};

/// Copies the images at `indices`, in that order, and scales their pixels by 1/255 (D25). An
/// index may appear more than once. Throws ShapeError when `indices` is empty or the number of
/// pixels does not match the image size, and IndexError when an index is out of range.
[[nodiscard]] Batch make_batch(const ImageDataset& dataset, std::span<const std::size_t> indices);

} // namespace axon::data
