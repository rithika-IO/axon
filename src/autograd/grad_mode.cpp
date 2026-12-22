#include "axon/autograd.hpp"

namespace axon {

namespace {

// thread_local: every thread has its own copy, so a guard on one thread never
// changes what operations on another thread record.
thread_local bool grad_enabled = true;

} // namespace

bool is_grad_enabled() noexcept {
    return grad_enabled;
}

NoGradGuard::NoGradGuard() noexcept : previous_{grad_enabled} {
    grad_enabled = false;
}

NoGradGuard::~NoGradGuard() {
    grad_enabled = previous_;
}

} // namespace axon
