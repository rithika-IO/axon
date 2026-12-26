# Performance design

Status: accepted, implemented (Phase 6). This records how axon multiplies matrices fast, which
gradients it skips, and how `axon bench` measures speed. Decisions continue the numbering of
[model-file.md](model-file.md).

## The matmul kernel

Almost all the time of a training step is spent in `matmul`. Two kernels in `src/kernels/` compute
`C = A * B` for `A` of shape `(m, k)` and `B` of shape `(k, n)`; `matmul` uses the tiled one (D37).

**`matmul_naive`** computes one element of `C` at a time: a row of `A` times a column of `B`. Walking
down a column jumps `n` floats at every step. Memory arrives in cache lines of neighbouring bytes,
so for a wide `B` each step loads a whole line and uses one number of it.

**`matmul_tiled`** does the same multiplications in another order:

- **Row by row.** For each `i` and `p`, it adds `A[i][p]` times row `p` of `B` to row `i` of `C`. The
  innermost loop walks along rows, so it uses every number of a cache line. It also has no running
  total that every step depends on, so the compiler can handle several columns with one SIMD
  instruction, without special compiler flags.
- **Four rows of `B` at a time.** Each element of `C` is then loaded and stored once for four
  products instead of once for each. A second loop handles the last 0 to 3 rows.
- **Tiles of 64 rows of `B`.** Every row of `A` uses the current tile before the next one starts, so
  the tile is still in the cache when it is needed again. For 128 columns a tile has
  64 * 128 * 4 bytes = 32 KiB.

Zeros in `A` are not skipped: `0 * inf` must give NaN (D12). The compiler may round `a * b + c` once
or twice, and may choose differently in the two kernels, so their results can differ in the last
bits. Tests compare them exactly only on small whole numbers, where nothing is rounded.

## Copies

`Tensor::to_vector()` copies a contiguous tensor as one block. It works out the position of every
element only for other tensors, such as a transpose.

## Skipped gradients

The gradient of `A * B` needs two more matrix products, one for each input. In the first layer `A`
is the data, which does not require grad, so its product would be thrown away. A gradient rule now
returns `InputGrads`, a vector of `std::optional<Tensor>`, and may leave such an entry empty (D38).
Only `matmul` uses this: the other rules cost little. The engine reads the entries it needs with
`value()`, which throws if a rule left one out by mistake.

## Measuring

`axon bench` runs both kernels on the three matrix products of one training step of 784 - 128 - 10
with batches of 64, and on two square matrices:

| Product          | Where it appears                                     |
| ---------------- | ---------------------------------------------------- |
| 64 x 784 x 128   | the first layer                                      |
| 784 x 64 x 128   | the gradient of the first layer's weight             |
| 64 x 128 x 10    | the second layer                                     |
| N x N x N        | `--size`, 512 by default: matrices larger than a tile |

The speed is in GFLOP/s, billions of floating-point operations per second. A product takes
`2 * m * k * n` of them, one multiplication and one addition each. The inputs are random numbers
from a fixed seed. The kernels take turns, and the shortest of `--repeats` runs counts (D40). A
measured time of 0 counts as 1 ns, so a coarse clock cannot make the speed infinite.

Use the `release` build: a debug build measures code that the compiler did not optimise.

## Decisions

| ID  | Decision | Reason |
| --- | -------- | ------ |
| D37 | `matmul` uses a tiled, row-by-row kernel; the naive one stays as the reference for tests and bench | The order of the loops suits the cache and SIMD while the code stays plain C++. The naive kernel is easy to check by eye. |
| D38 | A gradient rule may leave the entry of an input that does not require grad empty | The engine would discard that gradient, and for `matmul` it costs a whole matrix product. |
| D39 | The CLI and the tests may include private headers from `src/` | They need to call the kernels directly, and this keeps the kernels out of the public API. |
| D40 | `axon bench` reports the shortest of several runs | Other programs can only make a run slower, so the shortest run is the closest to the real cost. |
