# Tensor core design

Status: accepted, implemented (Phase 2 complete). This records the decisions behind the `Tensor` type.

## Memory model

    Tensor      handle held by users; copying it shares the TensorImpl
      │ shared_ptr
    TensorImpl  shape, strides, offset, and grad and grad_fn for autograd
      │ shared_ptr
    Storage     the floats, one std::vector<float>

| Action              | Result                                     | Data copied? |
| ------------------- | ------------------------------------------ | ------------ |
| `Tensor b = a;`     | same TensorImpl                            | No           |
| a view (transpose…) | new TensorImpl, same Storage               | No           |
| `a.clone()`         | new TensorImpl and new Storage             | Yes          |

Two levels exist because autograd attaches gradients to a tensor (TensorImpl),
not to raw data (Storage): a view shares data but is a separate graph node.
Autograd (`grad`, `grad_fn`, `backward`) is described in [autograd.md](autograd.md).
Layers, the loss and the optimizer are described in [training.md](training.md).

## Views

A view is a new TensorImpl that shares the same Storage, with its own shape,
strides and offset. Writing through a view changes what the original sees.

- `reshape`: same offset, contiguous strides for the new shape. It is a view
  only when the tensor is contiguous; otherwise it copies first, as
  `contiguous().reshape(...)` (D8). It is the only view operation that can copy.
- `transpose`: swaps two entries of shape and strides.
- `slice`: keeps positions `[start, end)` of one dimension by moving the offset.
- `broadcast_to`: expands size-1 or missing dimensions with stride 0 (read-only, D11).

`contiguous()` copies only when the tensor is not already contiguous;
`clone()` always copies.

## Operations

Elementwise operations live in `axon/ops.hpp` as free functions, with
operators that forward to them (D6).

- Binary ops broadcast both inputs (NumPy rules, see below). A scalar operand
  becomes a rank-0 tensor first.
- Every op returns a new contiguous tensor that shares storage with neither
  input, even when the shapes already match.
- The only in-place writes are `set()` and `copy_from()` (D20 in [training.md](training.md)).
- Special values follow IEEE 754 (D12).

Reductions (`sum`, `mean`, `max`, `argmax`) combine elements either over the
whole tensor, giving a rank-0 result, or along one dimension. With `keepdim`
the reduced dimension stays with size 1, so the result broadcasts against the
input (as in `x - max(x, 1, true)`); without it the dimension is removed. Along
a dimension, "no elements" in D14 means the reduced dimension has size 0.
Results are new contiguous tensors; accumulation and edge cases follow D13 and D14.

## Kernels

Kernels are the low-level loops that do the arithmetic. They live in
`src/kernels/`, take only raw pointers and sizes, know nothing about Tensor,
and never throw. The operation layer (e.g. `matmul` in `src/tensor/`)
validates shapes, makes inputs contiguous, allocates the result and then
calls the kernel. `matmul` uses the tiled kernel; the naive one is the reference
for tests and `axon bench` (D37 in [performance.md](performance.md)).

## Decisions

| ID  | Decision | Reason |
| --- | -------- | ------ |
| D1  | `std::size_t` for sizes, indices, strides and dims; no negative indices | Matches the standard library; avoids casts under `-Wconversion`. Size-0 tests guard against unsigned wrap-around. |
| D2  | `Shape` = `std::vector<std::size_t>` | Simple, any rank; the alias allows changing it later. |
| D3  | Tensor → TensorImpl → Storage, with Pimpl | See memory model; internals stay private. |
| D4  | No default constructor | Class invariant: every Tensor is valid. |
| D5  | `at()` reads, `set()` writes, both always bounds-checked | Element access is not a hot path; one write path lets autograd forbid in-place writes during recording. |
| D6  | Operations are free functions; operators forward to them | Symmetric inputs, small class, one hook per op for autograd. |
| D7  | `axon::Generator`: `std::mt19937` plus our own uniform and normal transforms | The standard distributions give different numbers on libc++ (macOS) and libstdc++ (Linux). Ours read the same raw stream everywhere: same machine and seed always give identical results, and platforms agree except for rare last-bit differences from `log`/`sin`/`cos` and fused multiply-add. ||
| D8  | `reshape` is a view when contiguous, otherwise copies | A view of non-contiguous data would read elements in the wrong order. |
| D9  | `axon::Error` base; `ShapeError`, `IndexError` derive from it | One catch for all engine errors; messages include the shapes involved. |
| D10 | Rank-0 tensors and size-0 dimensions are supported | Losses are rank 0; edge cases are cheaper to design in than retrofit. |
| D11 | Broadcast views are read-only. `set()` throws `axon::Error` when the tensor has stride 0 in any dimension whose size is greater than 1 | One stored number then appears at several positions. `contiguous()` and `clone()` of such a view are writable. |
| D12 | Arithmetic follows IEEE 754: division by zero gives +/-inf, `log(0)` gives -inf, `log` of a negative number gives NaN, and NaN propagates. No exceptions are thrown for these values | Matches every numerics library; checking each element would slow every operation; Phase 4's stable loss avoids producing them. |
| D13 | Reductions accumulate in double and convert the result to float | float keeps about 7 significant digits, so a running float total loses small values (for example 1e8 + 1 - 1e8 gives 0 in float and 1 in double); double accumulation is cheap. |
| D14 | Reduction edge cases: sum of no elements is 0; mean of no elements is NaN (0/0, per D12); max and argmax of no elements throw ShapeError; argmax ties return the first position; NaN propagates through max, and argmax returns the position of the first NaN; argmax positions are stored as float, exact below 2^24 | Each case gets one fixed answer, so callers and tests never depend on accidental behaviour. |
| D15 | `matmul` takes two rank-2 tensors (m, k) and (k, n) and returns (m, n); other ranks and mismatched inner sizes throw ShapeError. The kernel accumulates in float (unlike D13). k = 0 gives zeros. `Tensor::data()` requires a contiguous tensor | Float accumulation because it is the hot loop and every fast kernel works in float; tests compare with a tolerance. |

## Rules that follow

- Elements are stored in row-major (C) order: the last dimension is contiguous.
- Broadcasting follows NumPy: compare dimensions from the right; sizes must
  match or one of them must be 1; missing dimensions count as 1.
- A broadcast dimension is represented by a stride of 0 (no data is duplicated).
