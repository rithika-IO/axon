#pragma once

#include "axon/shape.hpp"

#include <cstddef>
#include <initializer_list>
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
/// Use clone() (step 2.3) for an independent copy. See docs/design/tensor-core.md.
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

    // ---- Element access (always bounds-checked) ------------------------
    [[nodiscard]] float at(std::initializer_list<std::size_t> index) const;
    void set(std::initializer_list<std::size_t> index, float value);
    /// The value of a tensor holding exactly one element.
    [[nodiscard]] float item() const;

    // ---- Copies ---------------------------------------------------------
    /// All elements in row-major order, as a new vector.
    [[nodiscard]] std::vector<float> to_vector() const;

  private:
    explicit Tensor(std::shared_ptr<detail::TensorImpl> impl);

    [[nodiscard]] std::size_t storage_index(std::initializer_list<std::size_t> index) const;

    std::shared_ptr<detail::TensorImpl> impl_;
};

} // namespace axon
