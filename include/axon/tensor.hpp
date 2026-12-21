#pragma once

#include "axon/shape.hpp"

#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <memory>
#include <vector>

namespace axon {

class Generator;

namespace detail {
struct TensorImpl;
} // namespace detail

/// An n-dimensional array of floats.
///
/// A Tensor is a handle: copying it is cheap and the copy shares the same data.
/// Use clone() for an independent copy. See docs/design/tensor-core.md.
class Tensor {
  public:
    // ---- Creation -------------------------------------------------------
    [[nodiscard]] static Tensor zeros(Shape shape);
    [[nodiscard]] static Tensor ones(Shape shape);
    [[nodiscard]] static Tensor full(Shape shape, float value);
    /// `values` must hold numel(shape) numbers in row-major order.
    [[nodiscard]] static Tensor from_vector(Shape shape, std::vector<float> values);
    [[nodiscard]] static Tensor uniform(Shape shape, float low, float high, Generator& gen);
    [[nodiscard]] static Tensor normal(Shape shape, float mean, float stddev, Generator& gen);

    // ---- Metadata -------------------------------------------------------
    [[nodiscard]] const Shape& shape() const noexcept;
    [[nodiscard]] const Strides& strides() const noexcept;
    [[nodiscard]] std::size_t rank() const noexcept;
    [[nodiscard]] std::size_t numel() const noexcept;
    [[nodiscard]] bool is_contiguous() const noexcept;
    /// True if both tensors read and write the same Storage (e.g. one is a view of the other).
    [[nodiscard]] bool shares_storage_with(const Tensor& other) const noexcept;

    // ---- Element access (always bounds-checked) ------------------------
    [[nodiscard]] float at(std::initializer_list<std::size_t> index) const;
    /// Throws axon::Error on a broadcast view (D11).
    void set(std::initializer_list<std::size_t> index, float value);
    /// The value of a tensor holding exactly one element.
    [[nodiscard]] float item() const;
    /// Address of the first element. Throws axon::Error unless the tensor is contiguous.
    /// Owns nothing: valid only while this tensor, or a view sharing its storage, is alive.
    [[nodiscard]] const float* data() const;

    // ---- Views (share storage) ------------------------------------------
    /// Same elements in a new shape. A view if contiguous, otherwise a copy (D8).
    [[nodiscard]] Tensor reshape(Shape new_shape) const;
    /// Swaps dimensions dim0 and dim1.
    [[nodiscard]] Tensor transpose(std::size_t dim0, std::size_t dim1) const;
    /// Keeps positions [start, end) of dimension `dim`.
    [[nodiscard]] Tensor slice(std::size_t dim, std::size_t start, std::size_t end) const;
    /// Expands to `target` following NumPy broadcasting; the result is read-only (D11).
    [[nodiscard]] Tensor broadcast_to(const Shape& target) const;

    // ---- Copies ---------------------------------------------------------
    /// All elements in row-major order, as a new vector.
    [[nodiscard]] std::vector<float> to_vector() const;
    /// This tensor if it is already contiguous, otherwise a contiguous copy.
    [[nodiscard]] Tensor contiguous() const;
    /// A contiguous copy with its own storage.
    [[nodiscard]] Tensor clone() const;

  private:
    explicit Tensor(std::shared_ptr<detail::TensorImpl> impl);

    [[nodiscard]] std::size_t storage_index(std::initializer_list<std::size_t> index) const;

    std::shared_ptr<detail::TensorImpl> impl_;
};

/// Writes t as tensor([...], shape=(...)): nested brackets per dimension, values in the
/// stream's own float format, a summary of the first 6 values if numel() > 1000.
std::ostream& operator<<(std::ostream& out, const Tensor& t);

} // namespace axon
