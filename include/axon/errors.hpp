#pragma once

#include <stdexcept>

namespace axon {

/// Base class for every error the engine throws.
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// An operation received tensors whose shapes do not fit together.
class ShapeError : public Error {
public:
    using Error::Error;
};

/// An index was outside a tensor's bounds.
class IndexError : public Error {
public:
    using Error::Error;
};

} // namespace axon
