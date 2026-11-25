# axon

[![CI](https://github.com/rithika-IO/axon/actions/workflows/ci.yml/badge.svg)](https://github.com/rithika-IO/axon/actions/workflows/ci.yml)

A deep learning engine written from scratch in C++, covering both halves of the problem:

- **Training**: tensors, reverse-mode automatic differentiation, layers, losses and optimizers.
- **Inference**: a separate, allocation-free execution path made fast with cache-aware kernels,
  SIMD, multithreading and int8 quantization, with every optimization benchmarked.

The engine uses only the C++20 standard library. The first target is training a multilayer
perceptron on MNIST to about 97% test accuracy.

> **Status:** early development (Phase 1, project setup). Nothing is usable yet.

## Planned features

| Area        | What it will do                                                      |
| ----------- | -------------------------------------------------------------------- |
| Tensor      | N-dimensional arrays with views, strides and broadcasting            |
| Autograd    | Gradients for every operation, verified by numerical gradient checks |
| Training    | Linear, ReLU, Sequential, cross-entropy, SGD and Adam                |
| Model files | A versioned binary format with full validation of untrusted input    |
| CLI         | `axon train`, `axon eval`, `axon predict`, `axon bench`              |
| Inference   | Tiled, NEON and multithreaded kernels, plus int8 quantization        |

## Building

Requirements: CMake 3.25+, Ninja, and a C++20 compiler (Apple Clang 15+, Clang 17+ or GCC 13+).

```bash
cmake --preset debug          # configure (downloads GoogleTest on first run)
cmake --build --preset debug  # build
ctest --preset debug          # run the tests
./build/debug/axon --version
```

Other presets: `asan` (AddressSanitizer + UBSan) and `release` (optimized).

## License

MIT. See [LICENSE](LICENSE).
