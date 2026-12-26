#include "kernels/matmul.hpp"

#include <algorithm>
#include <cstddef>

namespace axon::kernels {

namespace {

// Rows of B handled together. They stay in the fast cache while every row of A uses them.
constexpr std::size_t tile_rows = 64;

} // namespace

// Every inner loop walks along rows, so it reads and writes neighbouring numbers. That uses whole
// cache lines and lets the compiler handle several columns with one instruction. Four rows of B
// per pass mean that each element of C is loaded and stored once for four products.
void matmul_tiled(const float* a, const float* b, float* c, std::size_t m, std::size_t k,
                  std::size_t n) noexcept {
    std::fill(c, c + m * n, 0.0f); // k == 0 leaves these zeros

    for (std::size_t tile = 0; tile < k; tile += tile_rows) {
        const std::size_t tile_end = std::min(tile + tile_rows, k);
        for (std::size_t i = 0; i < m; ++i) {
            const float* const a_row = a + i * k;
            float* const row = c + i * n;
            std::size_t p = tile;
            // Zeros in A are not skipped, because 0 * inf must give NaN (D12).
            for (; p + 4 <= tile_end; p += 4) {
                const float a0 = a_row[p];
                const float a1 = a_row[p + 1];
                const float a2 = a_row[p + 2];
                const float a3 = a_row[p + 3];
                const float* const b0 = b + p * n;
                const float* const b1 = b0 + n;
                const float* const b2 = b1 + n;
                const float* const b3 = b2 + n;
                for (std::size_t j = 0; j < n; ++j) {
                    row[j] = row[j] + a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j];
                }
            }
            for (; p < tile_end; ++p) { // the last 0 to 3 rows of the tile
                const float a0 = a_row[p];
                const float* const b0 = b + p * n;
                for (std::size_t j = 0; j < n; ++j) {
                    row[j] = row[j] + a0 * b0[j];
                }
            }
        }
    }
}

} // namespace axon::kernels
