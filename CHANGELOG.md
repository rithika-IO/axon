# Changelog

All notable changes to axon are listed here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-26

The first release: train a multilayer perceptron, save it and use it again, with the C++20
standard library only.

### Added

- **Tensors:** views (reshape, transpose, slice, broadcast), elementwise operations with NumPy
  broadcasting, sum, mean, max, argmax and matrix multiplication.
- **Autograd:** reverse-mode gradients with `backward()`, and `NoGradGuard` to switch recording off.
- **Layers and loss:** `Linear`, `ReLU`, `Sequential`, `Mlp` and softmax cross-entropy.
- **Optimizer:** SGD with momentum.
- **Training:** `train_epoch` and `accuracy`, repeatable from one seed.
- **MNIST:** a download script that verifies checksums, a loader that validates the files, and
  shuffled mini-batches.
- **Model files:** `save_model` and `load_model`, with a version number and a checksum.
- **Command line:** `axon train`, `axon eval` and `axon predict`.
- **Benchmark:** `axon bench` compares the fast matrix multiplication with the simple triple loop.

### Known limits

- Runs on the CPU only, on one thread.
- Numbers are 32-bit floats (float32) only.
- Gradients exist only for the operations a multilayer perceptron uses: `add`, `sub`, `mul`, `neg`,
  `relu`, `matmul`, `sum`, `mean` and `softmax_cross_entropy`. Other operations throw an error when
  a gradient would be needed.
- Model files can only store `Mlp` networks.

[1.0.0]: https://github.com/rithika-IO/axon/releases/tag/v1.0.0
