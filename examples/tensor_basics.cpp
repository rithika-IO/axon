// A short tour of the axon tensor library: creating tensors, views, broadcasting,
// matrix multiplication and reductions. Build, then run:
//     ./build/debug/axon_example_tensor_basics

#include "axon/generator.hpp"
#include "axon/ops.hpp"
#include "axon/tensor.hpp"

#include <iostream>

namespace {

// Prints the label on its own line so that multi-line tensors stay lined up.
void show(const char* label, const axon::Tensor& t) {
    std::cout << label << ":\n" << t << "\n\n";
}

} // namespace

int main() {
    using axon::Tensor;

    // A 2 x 3 matrix from explicit values, given in row-major order.
    const Tensor a = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
    show("a", a);

    // reshape and transpose are views: they share a's data instead of copying it.
    show("a.reshape({3, 2})", a.reshape({3, 2}));
    show("a.transpose(0, 1)", a.transpose(0, 1));

    // Broadcasting: the (3) bias is added to every row of the (2, 3) matrix.
    const Tensor bias = Tensor::from_vector({3}, {10, 20, 30});
    show("a + bias", a + bias);

    // Random weights. A fixed seed gives the same numbers on every run.
    axon::Generator gen{42};
    const Tensor w = Tensor::uniform({3, 2}, -1.0f, 1.0f, gen);
    show("w (uniform in [-1, 1), seed 42)", w);

    // Matrix product: (2, 3) times (3, 2) gives (2, 2).
    const Tensor y = axon::matmul(a, w);
    show("y = matmul(a, w)", y);

    // Reductions along dimension 1, i.e. across each row.
    show("sum(a, 1)", axon::sum(a, 1));
    show("argmax(y, 1)", axon::argmax(y, 1));

    return 0;
}
