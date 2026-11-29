#include "axon/version.hpp"

#ifndef AXON_VERSION_STRING
#error "AXON_VERSION_STRING must be defined by the build system"
#endif

namespace axon {

std::string_view version() noexcept {
    return AXON_VERSION_STRING;
}

} // namespace axon
