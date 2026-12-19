#pragma once

// Elementwise operations and reductions. Binary operations broadcast both inputs
// (NumPy rules) and every operation returns a new contiguous tensor that shares
// storage with neither input. Special values follow IEEE 754 (D12): nothing
// throws for inf or NaN. See docs/design/tensor-core.md.

#include "axon/tensor.hpp"

#include <cstddef>

namespace axon {

// ---- Binary (broadcasting) ------------------------------------------------
/// a + b, element by element.
[[nodiscard]] Tensor add(const Tensor& a, const Tensor& b);
/// a - b, element by element.
[[nodiscard]] Tensor sub(const Tensor& a, const Tensor& b);
/// a * b, element by element.
[[nodiscard]] Tensor mul(const Tensor& a, const Tensor& b);
/// a / b, element by element. Division by zero gives +/-inf or NaN (D12).
[[nodiscard]] Tensor div(const Tensor& a, const Tensor& b);

// ---- Unary ----------------------------------------------------------------
/// -a, element by element.
[[nodiscard]] Tensor neg(const Tensor& a);
/// x < 0 ? 0 : x, element by element. NaN stays NaN.
[[nodiscard]] Tensor relu(const Tensor& a);
/// e^x, element by element.
[[nodiscard]] Tensor exp(const Tensor& a);
/// Natural logarithm. log(0) gives -inf and log of a negative number gives NaN (D12).
[[nodiscard]] Tensor log(const Tensor& a);

// ---- Operators (forward to the functions above) ---------------------------
/// add(a, b).
[[nodiscard]] Tensor operator+(const Tensor& a, const Tensor& b);
/// sub(a, b).
[[nodiscard]] Tensor operator-(const Tensor& a, const Tensor& b);
/// mul(a, b).
[[nodiscard]] Tensor operator*(const Tensor& a, const Tensor& b);
/// div(a, b).
[[nodiscard]] Tensor operator/(const Tensor& a, const Tensor& b);
/// neg(a).
[[nodiscard]] Tensor operator-(const Tensor& a);

// A float operand becomes a rank-0 tensor and is broadcast.
/// a + s.
[[nodiscard]] Tensor operator+(const Tensor& a, float s);
/// a - s.
[[nodiscard]] Tensor operator-(const Tensor& a, float s);
/// a * s.
[[nodiscard]] Tensor operator*(const Tensor& a, float s);
/// a / s.
[[nodiscard]] Tensor operator/(const Tensor& a, float s);
/// s + a.
[[nodiscard]] Tensor operator+(float s, const Tensor& a);
/// s - a.
[[nodiscard]] Tensor operator-(float s, const Tensor& a);
/// s * a.
[[nodiscard]] Tensor operator*(float s, const Tensor& a);
/// s / a.
[[nodiscard]] Tensor operator/(float s, const Tensor& a);

// ---- Reductions -----------------------------------------------------------
// The one-argument forms reduce every element to a rank-0 tensor. The forms
// with `dim` reduce along that dimension only. With keepdim the reduced
// dimension stays with size 1, so the result broadcasts against the input
// (e.g. x - max(x, 1, true)); without it the dimension is removed. A dim that is
// not below rank() throws IndexError. Sums accumulate in double (D13); edge
// cases follow D14.

/// Sum of all elements, as a rank-0 tensor. No elements gives 0.
[[nodiscard]] Tensor sum(const Tensor& a);
/// Mean of all elements, as a rank-0 tensor. No elements gives NaN.
[[nodiscard]] Tensor mean(const Tensor& a);
/// Largest element, as a rank-0 tensor. NaN if any element is NaN; throws ShapeError if empty.
[[nodiscard]] Tensor max(const Tensor& a);
/// Sum along `dim`.
[[nodiscard]] Tensor sum(const Tensor& a, std::size_t dim, bool keepdim = false);
/// Mean along `dim`.
[[nodiscard]] Tensor mean(const Tensor& a, std::size_t dim, bool keepdim = false);
/// Largest value along `dim`. Throws ShapeError if that dimension has size 0.
[[nodiscard]] Tensor max(const Tensor& a, std::size_t dim, bool keepdim = false);
/// Position of the largest value along `dim` (first on ties, first NaN if any), as float.
[[nodiscard]] Tensor argmax(const Tensor& a, std::size_t dim, bool keepdim = false);

// ---- Matrix ---------------------------------------------------------------
/// Matrix product of a (m, k) and b (k, n), giving (m, n). Throws ShapeError unless both are
/// rank 2 with matching inner sizes. Accumulates in float (D15).
[[nodiscard]] Tensor matmul(const Tensor& a, const Tensor& b);

} // namespace axon
