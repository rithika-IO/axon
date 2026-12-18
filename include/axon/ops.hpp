#pragma once

// Elementwise operations. Binary operations broadcast both inputs (NumPy rules)
// and every operation returns a new contiguous tensor that shares storage with
// neither input. Special values follow IEEE 754 (D12): nothing throws for inf or
// NaN. See docs/design/tensor-core.md.

#include "axon/tensor.hpp"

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

} // namespace axon
