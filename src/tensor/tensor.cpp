#include "axon/tensor.hpp"

#include "axon/errors.hpp"
#include "axon/generator.hpp"

#include <string>
#include <utility>

#include "tensor/tensor_impl.hpp"

namespace axon {

namespace {

std::shared_ptr<detail::TensorImpl> make_contiguous_impl(Shape shape, std::vector<float> data) {
    auto impl = std::make_shared<detail::TensorImpl>();
    impl->strides = contiguous_strides(shape); // must happen before shape is moved
    impl->shape = std::move(shape);
    impl->storage = std::make_shared<detail::Storage>(detail::Storage{std::move(data)});
    return impl;
}

} // namespace

Tensor::Tensor(std::shared_ptr<detail::TensorImpl> impl) : impl_{std::move(impl)} {}

// ---- Creation -----------------------------------------------------------

Tensor Tensor::full(Shape shape, float value) {
    const std::size_t count = axon::numel(shape);
    return Tensor{make_contiguous_impl(std::move(shape), std::vector<float>(count, value))};
}

Tensor Tensor::zeros(Shape shape) {
    return full(std::move(shape), 0.0f);
}

Tensor Tensor::ones(Shape shape) {
    return full(std::move(shape), 1.0f);
}

Tensor Tensor::from_vector(Shape shape, std::vector<float> values) {
    const std::size_t expected = axon::numel(shape);
    if (values.size() != expected) {
        throw ShapeError("from_vector: shape " + shape_to_string(shape) + " needs " +
                         std::to_string(expected) + " values, got " +
                         std::to_string(values.size()));
    }
    return Tensor{make_contiguous_impl(std::move(shape), std::move(values))};
}

Tensor Tensor::uniform(Shape shape, float low, float high, Generator& gen) {
    std::vector<float> data(axon::numel(shape));
    for (float& x : data) {
        x = gen.uniform(low, high);
    }
    return Tensor{make_contiguous_impl(std::move(shape), std::move(data))};
}

Tensor Tensor::normal(Shape shape, float mean, float stddev, Generator& gen) {
    std::vector<float> data(axon::numel(shape));
    for (float& x : data) {
        x = gen.normal(mean, stddev);
    }
    return Tensor{make_contiguous_impl(std::move(shape), std::move(data))};
}

// ---- Metadata -----------------------------------------------------------

const Shape& Tensor::shape() const noexcept {
    return impl_->shape;
}

const Strides& Tensor::strides() const noexcept {
    return impl_->strides;
}

std::size_t Tensor::rank() const noexcept {
    return impl_->shape.size();
}

std::size_t Tensor::numel() const noexcept {
    return axon::numel(impl_->shape); // cannot throw: the shape was checked at creation
}

bool Tensor::is_contiguous() const noexcept {
    if (numel() == 0) {
        return true;
    }
    // Walk from the last dimension outwards. Each dimension must step exactly
    // over everything inside it. Size-1 dimensions are skipped: with only one
    // position, their stride is never used.
    std::size_t expected = 1;
    for (std::size_t d = rank(); d > 0; --d) {
        const std::size_t dim = d - 1;
        if (impl_->shape[dim] == 1) {
            continue;
        }
        if (impl_->strides[dim] != expected) {
            return false;
        }
        expected *= impl_->shape[dim];
    }
    return true;
}

// ---- Element access -----------------------------------------------------

std::size_t Tensor::storage_index(std::initializer_list<std::size_t> index) const {
    const Shape& shape = impl_->shape;
    if (index.size() != shape.size()) {
        throw IndexError("index has " + std::to_string(index.size()) +
                         " coordinates, but the tensor has shape " + shape_to_string(shape));
    }

    std::size_t position = impl_->offset;
    std::size_t dim = 0;
    for (const std::size_t i : index) {
        if (i >= shape[dim]) {
            throw IndexError("index " + std::to_string(i) + " is out of bounds for dimension " +
                             std::to_string(dim) + " of shape " + shape_to_string(shape));
        }
        position += i * impl_->strides[dim];
        ++dim;
    }
    return position;
}

float Tensor::at(std::initializer_list<std::size_t> index) const {
    return impl_->storage->data[storage_index(index)];
}

void Tensor::set(std::initializer_list<std::size_t> index, float value) {
    impl_->storage->data[storage_index(index)] = value;
}

float Tensor::item() const {
    if (numel() != 1) {
        throw ShapeError("item: needs exactly one element, but the tensor has shape " +
                         shape_to_string(impl_->shape));
    }
    return impl_->storage->data[impl_->offset];
}

// ---- Copies -------------------------------------------------------------

std::vector<float> Tensor::to_vector() const {
    const std::size_t count = numel();
    std::vector<float> out;
    out.reserve(count);
    if (count == 0) {
        return out;
    }

    const Shape& shape = impl_->shape;
    const Strides& strides = impl_->strides;
    const std::vector<float>& data = impl_->storage->data;

    // Visit every element in row-major order, like an odometer: the last
    // dimension turns fastest, and when it passes its end it resets to 0 and
    // carries one step into the dimension before it.
    std::vector<std::size_t> index(shape.size(), 0);
    std::size_t position = impl_->offset;
    for (std::size_t n = 0; n < count; ++n) {
        out.push_back(data[position]);
        for (std::size_t d = shape.size(); d > 0; --d) {
            const std::size_t dim = d - 1;
            ++index[dim];
            position += strides[dim];
            if (index[dim] < shape[dim]) {
                break;
            }
            position -= index[dim] * strides[dim]; // undo the whole run of this dimension
            index[dim] = 0;
        }
    }
    return out;
}

} // namespace axon
