# axon

[![CI](https://github.com/rithika-IO/axon/actions/workflows/ci.yml/badge.svg)](https://github.com/rithika-IO/axon/actions/workflows/ci.yml)

A deep learning engine written from scratch in C++, covering both halves of the problem:

- **Training**: tensors, reverse-mode automatic differentiation, layers, losses and optimizers.
- **Inference**: a separate, allocation-free execution path made fast with cache-aware kernels,
  SIMD, multithreading and int8 quantization, with every optimization benchmarked.

The engine uses only the C++20 standard library. The first target is training a multilayer
perceptron on MNIST to about 97% test accuracy.

> **Status:** Phases 2 to 5 (tensor library, autograd, training on MNIST, and the CLI with model
> files) are complete. Next milestone: performance.

## Progress

| Area                | Status  | What it covers                                                   |
| ------------------- | ------- | ---------------------------------------------------------------- |
| Tensor core         | Done    | Views, broadcasting, elementwise ops, reductions, matmul         |
| Autograd            | Done    | Reverse-mode gradients for the operations an MLP uses, verified by numerical checks |
| Training on MNIST   | Done    | Linear, ReLU, Sequential, cross-entropy and SGD; an MLP to ~97%  |
| CLI and model files | Done    | `axon train`, `axon eval`, `axon predict`; versioned model files |
| Performance         | Planned | Benchmarked matmul, measured with `axon bench`                   |

## Roadmap

Planned after v1.0:

- Adam optimizer
- NEON SIMD kernels
- Multithreading
- int8 quantization
- Convolution layers
- Gradients for div, exp, log, max and the view operations

## Building

Requirements: CMake 3.25+, Ninja, and a C++20 compiler (Apple Clang 15+, Clang 17+ or GCC 13+).

```bash
cmake --preset debug          # configure (downloads GoogleTest on first run)
cmake --build --preset debug  # build
ctest --preset debug          # run the tests
./build/debug/axon --version
```

Other presets: `asan` (AddressSanitizer + UBSan) and `release` (optimized).

## Example

A trimmed version of [examples/tensor_basics.cpp](examples/tensor_basics.cpp):

```cpp
#include "axon/generator.hpp"
#include "axon/ops.hpp"
#include "axon/tensor.hpp"

#include <iostream>

int main() {
    using axon::Tensor;

    const Tensor a = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor bias = Tensor::from_vector({3}, {10, 20, 30});
    std::cout << a + bias << '\n'; // bias is broadcast across both rows

    axon::Generator gen{42}; // fixed seed: same numbers on every run
    const Tensor w = Tensor::uniform({3, 2}, -1.0f, 1.0f, gen);
    const Tensor y = axon::matmul(a, w); // (2, 3) x (3, 2) gives (2, 2)
    std::cout << y << '\n' << axon::argmax(y, 1) << '\n';
}
```

Build with the `debug` preset as above, then run the full example:

```bash
./build/debug/axon_example_tensor_basics
```

Part of its output:

```text
a + bias:
tensor([[11, 22, 33],
        [14, 25, 36]], shape=(2, 3))

y = matmul(a, w):
tensor([[2.9439, 1.00497],
        [6.28739, 2.56298]], shape=(2, 2))
```

## Data

Download MNIST (about 12 MB) into `data/mnist/`. The script verifies the SHA-256 of every file:

```bash
scripts/fetch_mnist.sh
```

Then print a summary of the test set and draw its first images as text:

```bash
./build/debug/axon_example_mnist_preview
```

The file format and the loader are described in [docs/design/data.md](docs/design/data.md).

## Training

[examples/mnist_train.cpp](examples/mnist_train.cpp) trains a network with one hidden layer on
MNIST. Download the data as above, then build with the `release` preset, because a debug build is
several times slower:

```bash
cmake --preset release && cmake --build --preset release
./build/release/axon_example_mnist_train
```

Output of one run, built with Apple Clang 17 on an Apple silicon Mac:

```text
55000 training, 5000 validation and 10000 test images
network: 784 - 128 - 10

epoch  mean loss  validation accuracy  seconds
    1     0.2550               95.76%     13.0
    2     0.1099               96.44%     13.1
    3     0.0757               96.90%     13.3
    4     0.0576               97.20%     13.3
    5     0.0460               97.12%     13.0

test accuracy: 97.51%
```

Settings: 128 hidden units with ReLU, softmax cross-entropy loss, SGD with learning rate 0.05 and
momentum 0.9, batches of 64 images, 5 epochs, seed 42. Other compilers or processors may give
slightly different numbers.

The 5,000 validation images are held out of training so that settings can be compared without
looking at the test set, which is evaluated only once, after the last epoch. The training loop is
described in [docs/design/training.md](docs/design/training.md).

## Command line

The `axon` tool trains a network, saves it and uses it again. With the data and the `release` build
from above, train a network and save it:

```bash
./build/release/axon train --out build/model.axon
```

```text
55000 training and 5000 validation images
network: 784 - 128 - 10

epoch  mean loss  validation accuracy  seconds
    1     0.2550               95.76%     13.6
    2     0.1099               96.44%     13.6
    3     0.0757               96.90%     13.4
    4     0.0576               97.20%     13.5
    5     0.0460               97.12%     13.1

saved build/model.axon
```

Measure its accuracy on the test images:

```bash
./build/release/axon eval --model build/model.axon
```

```text
test accuracy: 97.51% of 10000 images
```

Draw one test image and predict its digit:

```bash
./build/release/axon predict --model build/model.axon --index 8
```

```text
                                    ......  ++--..
                              ::++%%@@@@@@%%@@@@@@
                        ..++@@@@@@@@@@@@@@@@@@@@@@
                        ::@@@@@@@@@@@@@@%%********
                  ++::  ::@@%%@@**==::
                %%@@--    ..  ..
              **@@++
            ++@@@@
          --@@%%..
          ++@@**
          @@@@@@==..
          @@@@@@@@@@++--==--....--..
          ++@@@@@@@@@@@@@@@@@@@@@@@@**
            ::%%%%@@@@@@@@@@@@@@@@@@@@==
                  ::::##@@@@@@@@@@@@@@**
                      ==@@@@++..**@@@@**
                      ..@@@@@@##@@@@@@++
                        **@@@@@@@@@@**
                          ##@@@@%%++
                            --++





prediction: 5
true label: 5

digit  probability
    5       0.6233
    6       0.2332
    2       0.0706
```

`axon --help` lists every option with its default. The file format, its checks and the exit codes
are described in [docs/design/model-file.md](docs/design/model-file.md).

## License

MIT. See [LICENSE](LICENSE).
