// Uses axon from another project: d sum(w * w) / dw = 2w, so w = {3, 4} has the gradient {6, 8}.

#include "axon/ops.hpp"
#include "axon/tensor.hpp"
#include "axon/version.hpp"

#include <iostream>
#include <vector>

int main() {
    axon::Tensor w = axon::Tensor::from_vector({2}, {3, 4});
    w.set_requires_grad(true);
    axon::sum(w * w).backward();

    std::cout << "axon " << axon::version() << '\n' << "gradient: " << w.grad() << '\n';
    return w.grad().to_vector() == std::vector<float>{6, 8} ? 0 : 1;
}
