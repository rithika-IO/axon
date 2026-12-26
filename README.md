# axon

[![CI](https://github.com/rithika-IO/axon/actions/workflows/ci.yml/badge.svg)](https://github.com/rithika-IO/axon/actions/workflows/ci.yml)

axon is a small deep learning engine written from scratch in C++20: it trains neural networks, saves
them and uses them to make predictions.

- **97.51% test accuracy** on MNIST, with one hidden layer of 128 units
- **1.2 seconds per epoch** on an Apple M3 Pro
- **Matrix multiplication up to 27.7x faster** than the simple triple loop
- **No dependencies** except GoogleTest, which only the tests use

## Features

- Tensors with views, NumPy-style broadcasting, reductions and matrix multiplication
- Reverse-mode automatic differentiation
- Layers (`Linear`, `ReLU`, `Sequential`, `Mlp`), softmax cross-entropy, and SGD with momentum
- An MNIST loader and training runs that repeat exactly on the same machine and build
- Model files with a version number and a checksum
- A command line tool: `axon train`, `axon eval`, `axon predict` and `axon bench`

## Quick start

You need CMake 3.25 or newer, Ninja, curl and a C++20 compiler. GCC 13 and 15, Clang 18 and Apple
Clang 17 are tested.

```bash
git clone https://github.com/rithika-IO/axon.git
cd axon
scripts/fetch_mnist.sh
cmake --preset release
cmake --build --preset release
./build/release/axon train --out build/model.axon
./build/release/axon eval --model build/model.axon
./build/release/axon predict --model build/model.axon --index 8
```

The script downloads MNIST (about 12 MB) into `data/mnist/` and verifies the SHA-256 of every file.

## How it works

Each part builds on the ones below it:

```text
Command line      train, eval, predict, bench
      |
Training          epochs, batches, accuracy, SGD, model files
      |
Layers and loss   Linear, ReLU, Mlp, softmax cross-entropy
      |
Autograd          records operations and computes their gradients
      |
Tensors           shapes, views, broadcasting, operations
      |
Kernels           the loops that multiply matrices
```

The design documents explain every decision and its reason:

- [Tensors](docs/design/tensor-core.md)
- [Autograd](docs/design/autograd.md), and [who owns the graph](docs/design/adr-001-graph-ownership.md)
- [Training: layers, loss and optimizer](docs/design/training.md)
- [Data: the MNIST files and batches](docs/design/data.md)
- [Model files and the command line](docs/design/model-file.md)
- [Performance](docs/design/performance.md)

## Use axon in your project

In your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.25)
project(my_app LANGUAGES CXX)

include(FetchContent)
FetchContent_Declare(axon
        GIT_REPOSITORY https://github.com/rithika-IO/axon.git
        GIT_TAG        v1.0.0)
FetchContent_MakeAvailable(axon)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE axon::core)
```

In your `main.cpp`:

```cpp
#include "axon/ops.hpp"
#include "axon/tensor.hpp"

#include <iostream>

int main() {
    axon::Tensor w = axon::Tensor::from_vector({2}, {3, 4});
    w.set_requires_grad(true);
    axon::sum(w * w).backward();
    std::cout << w.grad() << '\n'; // the gradient is 2w: 6 and 8
}
```

The tests and examples of axon are not built in your project. [examples/](examples) has longer
programs.

## Training

[examples/mnist_train.cpp](examples/mnist_train.cpp) trains the network with the library and then
measures it on the test images:

```bash
./build/release/axon_example_mnist_train
```

Output of one run on an Apple M3 Pro, built with Apple Clang 17:

```text
55000 training, 5000 validation and 10000 test images
network: 784 - 128 - 10

epoch  mean loss  validation accuracy  seconds
    1     0.2550               95.76%      1.2
    2     0.1099               96.44%      1.2
    3     0.0757               96.90%      1.2
    4     0.0576               97.20%      1.2
    5     0.0460               97.12%      1.2

test accuracy: 97.51%
```

Settings: SGD with learning rate 0.05 and momentum 0.9, batches of 64 images, 5 epochs, seed 42.
Other compilers or processors may give slightly different numbers. The 5,000 validation images are
held out of training, so that settings can be compared without looking at the test images.

## Command line

`axon train` trains the same network, prints the same table without the test accuracy, and saves the
model. The other two commands use the saved file:

```bash
./build/release/axon eval --model build/model.axon
```

```text
test accuracy: 97.51% of 10000 images
```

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

`axon --help` lists every option with its default.

## Performance

`matmul` works row by row on small tiles of the matrix. That suits the processor's cache and lets the
compiler use SIMD instructions; none are written by hand. Compare it with the simple triple loop:

```bash
./build/release/axon bench
```

Output of one run on an Apple M3 Pro, built with Apple Clang 17:

```text
       m x k x n  naive GFLOP/s  tiled GFLOP/s  speedup
  64 x 784 x 128           2.13          58.87    27.7x
  784 x 64 x 128           4.78          61.02    12.8x
   64 x 128 x 10           3.57          19.28     5.4x
 512 x 512 x 512           2.37          55.12    23.2x
```

The first three lines are the matrix products of one training step. With this kernel, faster copies
and no gradients that nobody needs, an epoch went from about 13 seconds to 1.2 seconds, with the
same losses and accuracy.

## Testing

```bash
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

- 337 tests cover every part, including damaged files and wrong command line options.
- Every gradient rule is compared with a numerical estimate of the gradient.
- The `asan` preset runs the tests with AddressSanitizer and UndefinedBehaviorSanitizer.
- CI builds and tests the `asan` and `release` presets on Linux and macOS, with compiler warnings as
  errors, and then builds [a separate project](tests/consumer/CMakeLists.txt) that uses axon.

## Limits

- Runs on the CPU only, on one thread.
- Numbers are 32-bit floats (float32) only.
- Gradients exist only for the operations a multilayer perceptron uses. Other operations throw an
  error when a gradient would be needed.
- Model files can only store `Mlp` networks.

## Roadmap

- Adam optimizer
- NEON SIMD kernels
- Multithreading
- int8 quantization
- Convolution layers
- Gradients for div, exp, log, max and the view operations

Released changes are listed in the [changelog](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).
