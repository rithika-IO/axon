#pragma once

// Private header: lives in src/, so code outside the library cannot include it.
// Kernels know only raw pointers and sizes; see "Kernels" in docs/design/tensor-core.md.

#include <cstddef>

namespace axon::kernels {

/// C = A * B for row-major contiguous A (m x k), B (k x n), C (m x n).
/// Overwrites C. Accumulates in float. Does not throw.
void matmul_naive(const float* a, const float* b, float* c, std::size_t m, std::size_t k,
                  std::size_t n) noexcept;

} // namespace axon::kernels
