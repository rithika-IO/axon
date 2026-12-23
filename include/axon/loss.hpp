#pragma once

// Loss functions. See docs/design/training.md.

#include "axon/tensor.hpp"

#include <cstddef>
#include <vector>

namespace axon {

/// Mean softmax cross-entropy of a batch, as a rank-0 tensor (D22). `logits` holds the raw
/// scores, with shape (N, C): do not apply softmax first. labels[i] is the class of row i,
/// from 0 to C - 1. Finite for all finite logits, however large.
/// Throws ShapeError unless logits has rank 2, N > 0 and there are N labels, and IndexError if
/// a label is not below C.
[[nodiscard]] Tensor softmax_cross_entropy(const Tensor& logits,
                                           const std::vector<std::size_t>& labels);

} // namespace axon
