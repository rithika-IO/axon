#pragma once

// Grad mode: whether operations record a computation graph. See docs/design/autograd.md.

namespace axon {

/// True while operations record the graph for backward(). Enabled by default, per thread.
[[nodiscard]] bool is_grad_enabled() noexcept;

/// Disables grad mode for as long as it exists, then restores the previous mode:
///
///     {
///         axon::NoGradGuard no_grad;
///         ... // nothing here is recorded
///     }       // the previous mode is back, also if an exception left the scope
class NoGradGuard {
public:
    NoGradGuard() noexcept;
    ~NoGradGuard();

    // A copy or a move would restore the mode twice, so both are disabled.
    NoGradGuard(const NoGradGuard&) = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;
    NoGradGuard(NoGradGuard&&) = delete;
    NoGradGuard& operator=(NoGradGuard&&) = delete;

private:
    bool previous_;
};

} // namespace axon
