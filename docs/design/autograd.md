# Autograd design

Status: accepted, implemented (Phase 3 complete). This records how axon computes gradients with
reverse-mode automatic differentiation. Decisions continue the numbering of
[tensor-core.md](tensor-core.md); the ownership model is argued in
[ADR-001](adr-001-graph-ownership.md).

## The computation graph

While grad mode is enabled, every operation whose inputs require gradients records how its
output was made. The record is a `Node` (the output's `grad_fn`), which keeps its inputs alive.
For `y = -x; loss = sum(y + x)`, every arrow below is a `shared_ptr` that owns its target:

    loss ──grad_fn──▶ SumNode ──inputs──▶ s
    s    ──grad_fn──▶ AddNode ──inputs──▶ y, x
    y    ──grad_fn──▶ NegNode ──inputs──▶ x
    x    (leaf: no grad_fn)

- An output `TensorImpl` owns a `std::shared_ptr<Node>` (`grad_fn`).
- A `Node` owns a `std::shared_ptr<TensorImpl>` for each of its inputs.
- Nothing points from a node back to its output, so the graph has no cycles. It is freed by
  reference counting: when the last tensor that uses it is destroyed, its nodes and the
  intermediate tensors they hold are destroyed too. Leaves stay alive as long as the user holds
  them, because nothing in the graph is needed to keep a leaf.

Gradients live on the `TensorImpl`, not on the `Storage`: a view shares data with its base but
is a separate graph node (see the memory model in tensor-core.md).

## Leaves and non-leaves

- A **leaf** is a tensor with no `grad_fn`: anything created directly (`zeros`, `from_vector`,
  `uniform`, ...) and any result produced while nothing was recorded.
- A **non-leaf** is the output of a recorded operation. It always requires grad.
- `set_requires_grad(true)` marks a leaf as a parameter. It is refused on non-leaves, whose
  `requires_grad` follows from their inputs.
- After `backward()`, a leaf that requires grad holds its gradient in `.grad` (D16).

## Recording

An operation records a node only when grad mode is enabled **and** at least one input
requires grad. Otherwise its output is a plain leaf and no node is allocated.

`NoGradGuard` disables grad mode for a scope and restores the previous mode when the scope
ends, also when an exception leaves it. The mode is per thread.

Operations do their internal work (broadcast views, copies) with grad mode disabled. Only the
final output gets a node, and that node's inputs are the original inputs of the operation, so
helper views never appear in the graph.

Operations with gradient rules so far: `add`, `sub`, `mul`, `neg` (and every operator form,
including the scalar forms, which forward to them), `relu`, `matmul`, `sum` and `mean` (both the
whole-tensor form and the form along a dimension), and `softmax_cross_entropy` (D22 in
[training.md](training.md)). Every other operation refuses to run while recording (D18).

## Backward

`loss.backward()` needs a one-element tensor that requires grad. It:

1. Builds a topological order of every `TensorImpl` reachable from the loss through
   `grad_fn`, following only inputs that require grad. The traversal is iterative (an explicit
   stack, not recursion), so long chains cannot overflow the call stack.
2. Seeds the loss's gradient with ones.
3. Walks the order from the loss towards the leaves. Each non-leaf passes its gradient to its
   node's `backward()`, which returns one gradient per input, each with that input's shape. It may
   leave out the gradient of an input that does not require grad (D38).
   Gradients that reach the same tensor along several paths are summed before that tensor is
   processed. Leaves that require grad add the result into `.grad`.

All of this runs in no-grad mode (D16), so computing gradients builds no new graph. The graph
itself is kept, so `backward()` can be called again on the same loss.

## Broadcasting and `sum_to`

When an input was broadcast, each of its elements was used at several output positions, so its
gradient is the sum over those positions. `sum_to(grad, shape)` reduces a gradient back to an
input's shape: it sums away leading dimensions the input did not have, then sums (with
`keepdim`) every dimension where the input has size 1. For example, in `(2, 3) + (3)` the
`(3)` input receives the column sums of the `(2, 3)` gradient.

## Gradient rules

Below, `G` is the gradient of the operation's output. It always has the output's shape, and each
rule returns a gradient with the input's shape. These are the less obvious rules an MLP needs:

- **`sum(a)`**: every element adds to the result exactly once, so each one gets `G` (a single
  number).
- **`sum(a, dim)`**: each output element is the sum of one group of inputs along `dim`, so every
  member of that group gets the output element's gradient. `G` is reshaped to the `keepdim`
  shape (the input's shape with size 1 at `dim`), then broadcast to the input's shape. The
  reshape makes the rule the same whether or not the operation itself used `keepdim`.
- **`mean(a)` and `mean(a, dim)`**: the matching sum rule, divided by the number of elements
  averaged: `numel(a)` for the whole tensor, the size of `dim` along a dimension.
- **`relu(a)`**: an element gets its output's gradient where `a > 0` and 0 where `a <= 0` (D19).
  The rule selects one of the two values instead of multiplying by a 0/1 mask, because
  `0 * inf` is NaN.
- **`matmul(A, B)`**: `A` gets `G * B^T` and `B` gets `A^T * G`, where `*` is the matrix product
  and `^T` the transpose. The shapes confirm it. With `A` of shape `(m, k)` and `B` of shape
  `(k, n)`, the output and therefore `G` are `(m, n)`:

      G * B^T :  (m, n) x (n, k) = (m, k), the shape of A
      A^T * G :  (k, m) x (m, n) = (k, n), the shape of B

## Known limits

- There is no version counter. Changing an input under `NoGradGuard` after it was used in a
  recorded operation makes later gradients use the new values, silently. D17 only forbids
  writes while recording.
- Freeing a graph is recursive (each node's destructor releases its inputs, whose nodes are
  then destroyed). Graphs thousands of operations deep are fine; extremely deep chains could
  exhaust the stack.
- One graph must not be used from several threads at once.
- Only `matmul` skips the gradient of an input that does not require grad (D38 in
  [performance.md](performance.md)). The other rules still compute it and the engine discards
  it, because it costs little.

## Decisions

| ID  | Decision | Reason |
| --- | -------- | ------ |
| D16 | Gradients are stored only on leaves. `backward()` runs in no-grad mode, so it builds no graph and higher-order gradients are not supported. Repeated `backward()` calls accumulate into `.grad` until `zero_grad()` | Leaves are the parameters an optimizer updates; storing intermediate gradients would waste memory. Accumulation is what lets gradients from several losses or mini-batches be added. |
| D17 | `set()` throws `axon::Error` when the tensor requires grad and grad mode is enabled; writes to such tensors must happen under `NoGradGuard` | A write while recording could change a value a node has saved for its backward rule, giving wrong gradients without any error. Optimizer updates run under the guard. |
| D18 | An operation without a backward rule throws `axon::Error` when grad mode is enabled and any input requires grad | No silent wrong gradients: an unsupported operation fails loudly instead of cutting the graph. It still works under `NoGradGuard` and on tensors that do not require grad. |
| D19 | The gradient of relu at exactly 0 is 0 | The derivative is undefined there; 0 is a valid subgradient and matches PyTorch. |
