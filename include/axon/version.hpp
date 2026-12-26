#pragma once

#include <string_view>

namespace axon {

/// Returns the library version, e.g. "1.0.0".
/// The value comes from project(VERSION ...) in CMakeLists.txt.
[[nodiscard]] std::string_view version() noexcept;

} // namespace axon
