#include "axon/tensor.hpp"

#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"

#include <string>
#include <utility>

#include "autograd/engine.hpp"
#include "tensor/strided.hpp"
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

// A new TensorImpl that looks at an existing Storage: the basis of every view.
std::shared_ptr<detail::TensorImpl> make_view_impl(std::shared_ptr<detail::Storage> storage,
                                                   Shape shape, Strides strides,
                                                   std::size_t offset) {
    auto impl = std::make_shared<detail::TensorImpl>();
    impl->storage = std::move(storage);
    impl->shape = std::move(shape);
    impl->strides = std::move(strides);
    impl->offset = offset;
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

bool Tensor::shares_storage_with(const Tensor& other) const noexcept {
    return impl_->storage == other.impl_->storage;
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

void Tensor::check_writable(const char* op) const {
    // D17: a node may have saved this tensor's values for its gradient rule, so a write
    // while recording could make gradients wrong without any error.
    if (impl_->requires_grad && is_grad_enabled()) {
        throw Error(std::string(op) + ": tensor with shape " + shape_to_string(impl_->shape) +
                    " requires grad and grad mode is enabled; write under axon::NoGradGuard "
                    "(D17)");
    }
    // D11: a stride-0 dimension of size > 1 shows one stored number at several
    // positions, so writing one position would silently change the others.
    for (std::size_t dim = 0; dim < rank(); ++dim) {
        if (impl_->strides[dim] == 0 && impl_->shape[dim] > 1) {
            throw Error(std::string(op) + ": tensor with shape " + shape_to_string(impl_->shape) +
                        " and strides " + shape_to_string(impl_->strides) +
                        " is a broadcast view and is read-only; call contiguous() or clone() "
                        "first");
        }
    }
}

void Tensor::set(std::initializer_list<std::size_t> index, float value) {
    check_writable("set");
    impl_->storage->data[storage_index(index)] = value;
}

void Tensor::copy_from(const Tensor& source) {
    // Every check comes before the first write, so a failed call changes nothing.
    check_writable("copy_from");
    if (source.shape() != shape()) {
        throw ShapeError("copy_from: cannot copy shape " + shape_to_string(source.shape()) +
                         " into shape " + shape_to_string(shape()));
    }
    // Read all of `source` before writing: it may share this storage (e.g. be this tensor's
    // own transpose), and then a write could replace a value that is still to be read.
    const std::vector<float> values = source.to_vector();
    std::vector<float>& data = impl_->storage->data;
    std::size_t next = 0;
    detail::for_each_position(impl_->shape, impl_->strides, impl_->offset,
                              [&](std::size_t position) { data[position] = values[next++]; });
}

float Tensor::item() const {
    if (numel() != 1) {
        throw ShapeError("item: needs exactly one element, but the tensor has shape " +
                         shape_to_string(impl_->shape));
    }
    return impl_->storage->data[impl_->offset];
}

const float* Tensor::data() const {
    if (!is_contiguous()) {
        throw Error("data: tensor with shape " + shape_to_string(impl_->shape) + " and strides " +
                    shape_to_string(impl_->strides) +
                    " is not contiguous; call contiguous() first");
    }
    if (numel() == 0) {
        // Nothing may be read. An empty slice can have an offset past the end of
        // the storage, and computing that address would be undefined behaviour.
        return impl_->storage->data.data();
    }
    return impl_->storage->data.data() + impl_->offset;
}

// ---- Views --------------------------------------------------------------

Tensor Tensor::reshape(Shape new_shape) const {
    detail::reject_if_recording("reshape", {*this});
    const std::size_t new_count = axon::numel(new_shape);
    if (new_count != numel()) {
        throw ShapeError("reshape: cannot reshape shape " + shape_to_string(impl_->shape) +
                         " with " + std::to_string(numel()) + " elements to shape " +
                         shape_to_string(new_shape) + " with " + std::to_string(new_count) +
                         " elements");
    }
    if (!is_contiguous()) {
        // D8: a view of non-contiguous data would read elements in the wrong order.
        return contiguous().reshape(std::move(new_shape));
    }
    Strides new_strides = axon::contiguous_strides(new_shape); // before new_shape is moved
    return Tensor{make_view_impl(impl_->storage, std::move(new_shape), std::move(new_strides),
                                 impl_->offset)};
}

Tensor Tensor::transpose(std::size_t dim0, std::size_t dim1) const {
    detail::reject_if_recording("transpose", {*this});
    if (dim0 >= rank() || dim1 >= rank()) {
        throw IndexError("transpose: dimensions " + std::to_string(dim0) + " and " +
                         std::to_string(dim1) + " are not both valid for shape " +
                         shape_to_string(impl_->shape));
    }
    Shape new_shape = impl_->shape;
    Strides new_strides = impl_->strides;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);
    return Tensor{make_view_impl(impl_->storage, std::move(new_shape), std::move(new_strides),
                                 impl_->offset)};
}

Tensor Tensor::slice(std::size_t dim, std::size_t start, std::size_t end) const {
    detail::reject_if_recording("slice", {*this});
    if (dim >= rank()) {
        throw IndexError("slice: dimension " + std::to_string(dim) +
                         " is out of range for shape " + shape_to_string(impl_->shape));
    }
    if (start > end || end > impl_->shape[dim]) {
        throw IndexError("slice: range [" + std::to_string(start) + ", " + std::to_string(end) +
                         ") is invalid for dimension " + std::to_string(dim) + " of shape " +
                         shape_to_string(impl_->shape));
    }
    Shape new_shape = impl_->shape;
    new_shape[dim] = end - start;
    const std::size_t new_offset = impl_->offset + start * impl_->strides[dim];
    return Tensor{make_view_impl(impl_->storage, std::move(new_shape), impl_->strides,
                                 new_offset)};
}

Tensor Tensor::broadcast_to(const Shape& target) const {
    detail::reject_if_recording("broadcast_to", {*this});
    const Shape& source = impl_->shape;

    // Valid only if broadcasting the two shapes gives exactly `target`.
    // broadcast_shapes throws for incompatible shapes; we turn both failures
    // into one message.
    bool valid = false;
    try {
        valid = axon::broadcast_shapes(source, target) == target;
    } catch (const ShapeError&) {
        valid = false;
    }
    if (!valid) {
        throw ShapeError("broadcast_to: cannot broadcast shape " + shape_to_string(source) +
                         " to shape " + shape_to_string(target));
    }

    // Align from the right. Missing leading dimensions keep stride 0; a size-1
    // dimension that grows also gets stride 0; equal sizes keep their stride.
    Strides new_strides(target.size(), 0);
    const std::size_t lead = target.size() - source.size(); // valid => source is not longer
    for (std::size_t i = 0; i < source.size(); ++i) {
        if (source[i] == target[lead + i]) {
            new_strides[lead + i] = impl_->strides[i];
        }
    }
    return Tensor{make_view_impl(impl_->storage, target, std::move(new_strides), impl_->offset)};
}

// ---- Copies -------------------------------------------------------------

std::vector<float> Tensor::to_vector() const {
    if (is_contiguous()) { // one block, so there is no need to work out every position
        const float* const first = data();
        return {first, first + numel()};
    }
    std::vector<float> out;
    out.reserve(numel());
    const std::vector<float>& data = impl_->storage->data;
    detail::for_each_position(impl_->shape, impl_->strides, impl_->offset,
                              [&](std::size_t position) { out.push_back(data[position]); });
    return out;
}

Tensor Tensor::contiguous() const {
    detail::reject_if_recording("contiguous", {*this});
    if (is_contiguous()) {
        return *this;
    }
    return from_vector(impl_->shape, to_vector());
}

Tensor Tensor::clone() const {
    detail::reject_if_recording("clone", {*this});
    return from_vector(impl_->shape, to_vector());
}

// ---- Autograd -----------------------------------------------------------

void Tensor::set_requires_grad(bool value) {
    if (!is_leaf()) {
        throw Error("set_requires_grad: tensor with shape " + shape_to_string(impl_->shape) +
                    " was produced by a recorded operation, so it is not a leaf; only leaves "
                    "can be marked");
    }
    impl_->requires_grad = value;
}

bool Tensor::requires_grad() const noexcept {
    return impl_->requires_grad;
}

bool Tensor::is_leaf() const noexcept {
    return impl_->grad_fn == nullptr;
}

bool Tensor::has_grad() const noexcept {
    return impl_->grad.has_value();
}

Tensor Tensor::grad() const {
    if (!impl_->grad.has_value()) {
        throw Error("grad: tensor with shape " + shape_to_string(impl_->shape) +
                    " has no gradient; only leaves that require grad get one, from backward()");
    }
    return *impl_->grad;
}

void Tensor::zero_grad() noexcept {
    impl_->grad.reset();
}

void Tensor::backward() const {
    if (numel() != 1) {
        throw ShapeError("backward: needs a loss with exactly one element, but the tensor has "
                         "shape " +
                         shape_to_string(impl_->shape));
    }
    if (!impl_->requires_grad) {
        throw Error("backward: tensor with shape " + shape_to_string(impl_->shape) +
                    " does not require grad; call set_requires_grad(true) on its leaves before "
                    "computing it");
    }
    detail::run_backward(impl_);
}

} // namespace axon
