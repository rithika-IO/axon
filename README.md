# axon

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

Build instructions will be added once the CMake project is in place.

## License

MIT. See [LICENSE](LICENSE).
