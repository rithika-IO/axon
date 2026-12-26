#include "kernels/matmul.hpp"

#include <cstddef>

namespace axon::kernels {

// The plain i, j, k triple loop, easy to check by eye. matmul uses matmul_tiled; this one stays as
// the reference that the tests and `axon bench` compare it with (D37).
void matmul_naive(const float* a, const float* b, float* c, std::size_t m, std::size_t k,
                  std::size_t n) noexcept {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float acc = 0.0f;                     // float accumulation (D15)
            for (std::size_t p = 0; p < k; ++p) { // p walks the shared k dimension
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc; // k == 0 writes 0
        }
    }
}

} // namespace axon::kernels
