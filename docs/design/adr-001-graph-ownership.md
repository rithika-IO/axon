# ADR-001: Ownership of the autograd graph

Status: accepted (Phase 3)

## Context

Reverse-mode autograd needs a record of how each tensor was computed, so that `backward()`
can walk from the loss back to the parameters. Someone has to own that record, and it has to be
freed when it is no longer needed: a training loop builds a new graph every step, so a leak or a
dangling pointer would show up quickly. Tensors are already `shared_ptr` handles to a
`TensorImpl` (D3), and users copy them freely.

## Decision

Ownership points only backwards, from outputs to inputs:

- each output `TensorImpl` owns its `grad_fn` through `std::shared_ptr<Node>`;
- each `Node` owns its inputs through `std::shared_ptr<TensorImpl>`;
- nothing points from a node to its output.

The graph is therefore acyclic, and reference counting frees it: when the last handle to the
loss (and to any intermediate tensor) is gone, the nodes and intermediates are destroyed.

## Consequences

- No manual cleanup and no separate graph object: keeping a tensor keeps exactly the part of
  the graph needed to differentiate it.
- A node can read its inputs' values in its backward rule, because it keeps them alive.
- `backward()` can be called more than once; the graph stays until the loss goes away.
- Freeing happens through nested destructor calls, so its depth grows with the length of the
  longest chain. This is fine for the graphs of an MLP; very deep chains could exhaust the stack
  and would need an iterative destructor.
- Reference counting costs an atomic increment and decrement per copy of a handle. This is small
  next to the arithmetic of each operation.

## Alternatives considered

- **Raw pointers into an arena.** Nodes live in one arena that is cleared after each step.
  Allocation is fast and freeing is one call, but every tensor that outlives the step would
  hold dangling pointers, and correctness would depend on the user clearing at the right time.
- **`weak_ptr` back-references** (a node also points to its output). This would let a node find
  its output, but nothing needs that, and every access has to lock and check the `weak_ptr`.
  It adds cost and complexity without a use.
- **Tape-based recording.** Operations append entries to a global tape that `backward()` replays
  in reverse. The order is free and there is no graph search, but the tape must be reset by hand,
  it cannot tell which entries a given loss depends on, and several independent graphs (or
  threads) interfere with each other.
