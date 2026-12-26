#pragma once

// Private header: lives in src/. Only the library, the CLI and the tests may include it (D39).
// Kernels know only raw pointers and sizes; see "Kernels" in docs/design/tensor-core.md.

#include <cstddef>

namespace axon::kernels {

/// C = A * B for row-major contiguous A (m x k), B (k x n), C (m x n).
/// Overwrites C. Accumulates in float. Does not throw. The plain reference version.
void matmul_naive(const float* a, const float* b, float* c, std::size_t m, std::size_t k,
                  std::size_t n) noexcept;

/// The same product, faster (D37 in docs/design/performance.md). C must not overlap A or B.
/// Results can differ from matmul_naive in the last bits, because the compiler may round the
/// steps of the two differently.
void matmul_tiled(const float* a, const float* b, float* c, std::size_t m, std::size_t k,
                  std::size_t n) noexcept;

} // namespace axon::kernels
