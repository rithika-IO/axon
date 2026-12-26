# axon

A from-scratch deep learning engine in C++20 (training and inference), standard library only.
Solo learning project: explain every change and the C++ concepts behind it.

## Hard rules

- Never change git state. Do not run git add, commit, push, pull, fetch, merge, rebase, reset,
  restore, checkout, switch, branch, stash, tag, rm, mv or clean, and do not use gh.
  Read-only git (status, diff, log, show) is fine. The owner creates branches, commits and
  pushes by hand.
- Do not add dependencies. The engine uses the C++20 standard library only. GoogleTest (tests
  only) is the one exception and is already set up.
- Do not change a decision in docs/design/tensor-core.md on your own. If a task seems to need
  one changed, stop and explain the trade-off first.
- Stay in scope: change only what the task needs. No unrelated refactors, renames or
  reformatting.
- Plan first: present a plan (files, public API, tests) and wait for approval before editing.

## Build and test

    cmake --preset debug && cmake --build --preset debug && ctest --preset debug
    cmake --preset asan  && cmake --build --preset asan  && ctest --preset asan
    # CI treats warnings as errors, so check that too:
    cmake -S . -B build/werror -G Ninja -DCMAKE_BUILD_TYPE=Debug -DAXON_WARNINGS_AS_ERRORS=ON
    cmake --build build/werror && ctest --test-dir build/werror

All three must pass before a task is reported as done.

## Layout

- include/axon/  public headers (the library's API)
- src/           implementation; src/ is a PRIVATE include dir, e.g. "tensor/tensor_impl.hpp";
                 only the library, the CLI and the tests use it (D39)
- src/kernels/   matmul kernels: raw pointers and sizes only (private)
- src/tensor/    shape utilities, Tensor, TensorImpl and Storage (private)
- src/runtime/   Generator (seeded random numbers)
- src/nn/        layers (Module, Linear, ReLU, Sequential, Mlp) and the classification loss
- src/optim/     optimizers (Sgd)
- src/data/      MNIST loader, index shuffling and batches
- src/training/  training loop and accuracy
- src/io/        model files (save_model, load_model)
- tests/         GoogleTest, one file per area, mirroring src/ (tests/tensor/, tests/runtime/,
                 tests/nn/, tests/optim/, tests/data/, tests/training/,
                 tests/io/, tests/cli/, tests/kernels/)
- apps/cli/      the `axon` executable; all but main.cpp is the library axon_cli_core
- scripts/       helper scripts (fetch_mnist.sh downloads the dataset into data/mnist/)
- docs/design/   design records; tensor-core.md lists the numbered decisions (D1, D2, ...)

## CMake

- New .cpp files go in the existing add_library(axon_core ...) block in the root
  CMakeLists.txt. New test files go in the existing add_executable(axon_tests ...) block in
  tests/CMakeLists.txt. Never create a second target with the same name.
- Global settings stay above the targets.

## C++ conventions

- C++20, namespace axon; internals in axon::detail or an anonymous namespace.
- std::size_t for sizes, indices, strides and dims (D1). Reverse loops use
  `for (std::size_t i = n; i > 0; --i)` with `i - 1` inside.
- Every header includes what it uses and starts with #pragma once.
- [[nodiscard]] on functions whose result must be used; tests discard results with
  static_cast<void>(...).
- Errors: throw axon::ShapeError, axon::IndexError or axon::Error, with messages that name
  the shapes involved (D9).
- Validate float arguments in the NaN-safe form `if (!(low < high))`.
- Inside Tensor member functions, call free functions with their namespace (axon::numel),
  because the member names hide them.
- Use static_cast, never C-style casts. Warnings in use: -Wall -Wextra -Wpedantic -Wshadow
  -Wconversion -Wold-style-cast -Wnon-virtual-dtor.
- Format with the repository's .clang-format (if clang-format is not on PATH, match the
  existing style). Every file ends with a newline.

## Tests

- Every behaviour gets a test, including errors and edge cases: rank 0, size-0 dimensions and
  size-1 dimensions.
- Test names describe the behaviour: Suite.WhatItDoes.
- Wrap braced expected values in parentheses inside EXPECT_EQ: EXPECT_EQ(x, (Shape{2, 3})).

## When you finish a task

Report:
1. each file changed and why;
2. the important C++ concepts used, explained for a C++ beginner;
3. test results for all three builds;
4. anything uncertain or left out;
5. a suggested commit split with Conventional Commit messages (the owner commits).
