# Training design

Status: accepted (Phase 4). This records how axon builds and trains networks: layers, the
classification loss and the optimizer. Decisions continue the numbering of
[autograd.md](autograd.md) and [tensor-core.md](tensor-core.md).
Fetching, loading and batching the training data is described in [data.md](data.md).

## Layers

Layers live in `axon/nn.hpp`, in namespace `axon::nn`.

- **`Module`** is the base class of every layer. `forward(x)` computes the output, and
  `parameters()` returns the tensors to train (none by default). A module cannot be copied or
  moved: a copy would share its parameters with the original, which is rarely what is meant.
- **`Linear(inputs, outputs, generator)`** computes `matmul(x, weight) + bias` for a batch `x`
  of shape `(N, inputs)`. `weight` is `(inputs, outputs)` and `bias` is `(outputs)`, which is
  broadcast over the batch. Its parameters are `{weight, bias}`, in that order, initialized as
  described in D21.
- **`ReLU`** applies `relu` and has no parameters.
- **`Sequential`** owns a list of modules and runs them in order, each one on the output of the
  one before. Its parameters are those of its modules, in the same order. An empty `Sequential`
  returns its input.

## The loss

`softmax_cross_entropy(logits, labels)` in `axon/loss.hpp` takes the raw scores (logits) of
shape `(N, C)` and one class number per row, and returns the mean loss as a rank-0 tensor. For a
row `z` with maximum `m`:

    loss = log(sum of exp(z - m)) - (z[label] - m)

Subtracting `m` does not change the result, but the largest exponent becomes `exp(0) = 1`, so
nothing overflows (D22). Networks therefore end in a `Linear` layer, not in a softmax.

## A training step

    optimizer.zero_grad();                                      // 1
    const Tensor logits = model.forward(x);                     // 2
    const Tensor loss = softmax_cross_entropy(logits, labels);  // 3
    loss.backward();                                            // 4
    optimizer.step();                                           // 5

1. **zero_grad** forgets the old gradients. Without it, `backward()` adds to them (D16).
2. **forward** computes the scores and records the graph.
3. **loss** turns the scores into one number.
4. **backward** stores a gradient on every parameter.
5. **step** updates every parameter from its gradient (D23).

Do not call `backward()` again on an old loss after `step()`: its graph would read the updated
weights and give wrong gradients without an error (see "Known limits" in autograd.md). Compute a
new loss instead.

## Sharing parameters

A `Tensor` is a handle, so copying one copies no numbers. `parameters()` returns copies of the
layer's handles, and the optimizer stores them. Both sides then refer to the same `TensorImpl`:

    Linear::weight ──┐
                     ├──▶ TensorImpl (shape, grad) ──▶ Storage (the weights)
    Sgd parameter  ──┘

This is why the gradient that `backward()` stores is visible to the optimizer, and why the
optimizer's update is visible to the layer. It works only while both keep the same handle, so an
update must write into the existing storage (D20).

## Training and evaluation

The training loop lives in `axon/training.hpp` (D30):

- **`train_epoch(model, optimizer, dataset, order, batch_size)`** makes one pass over the images
  in `order`, one training step per batch, and returns the mean loss per image. The last batch may
  be smaller. The caller shuffles `order` before each epoch.
- **`accuracy(model, dataset, indices, batch_size)`** returns the fraction of those images whose
  largest score is at their label. It records no graph and changes nothing in the model.

The images are used in three separate groups:

| Group      | Images                                  | Used for                                |
| ---------- | --------------------------------------- | --------------------------------------- |
| training   | 55,000 of the 60,000 training images    | updating the weights                    |
| validation | the other 5,000 (D28)                   | measuring each epoch, choosing settings |
| test       | the 10,000 images of the test files     | one measurement at the very end (D29)   |

One seeded `Generator` drives everything random, in this order: the split, the initial weights and
the shuffle before each epoch. A run therefore repeats exactly with the same build on the same
machine. Other compilers or processors may give slightly different results, because floating-point
code can be compiled differently.

## Decisions

| ID  | Decision | Reason |
| --- | -------- | ------ |
| D20 | Parameters are updated in place with `Tensor::copy_from`, which follows the same rules as `set()` (D11, D17) | Rebinding a handle (`p = p - ...`) would change only the optimizer's handle and leave the layer with the old weights. |
| D21 | `Linear` weights use He uniform initialization, `U(-b, b)` with `b = sqrt(6 / inputs)`; biases start at 0 | It gives the weights a variance of `b^2 / 3 = 2 / inputs`, which keeps the size of the signal about the same from layer to layer when relu zeroes about half of the values. Random weights already make the units differ, so biases can start at 0. |
| D22 | Softmax and cross-entropy are one fused operation taking raw logits, computed in double with each row's maximum subtracted first. Its gradient is `(probabilities - one_hot(labels)) / batch size`. An empty batch is a ShapeError | Computed separately, `exp` can overflow and `log` can receive 0. Fused, the loss stays finite for every finite input and the gradient is simple. The mean over an empty batch would be NaN. |
| D23 | SGD uses `v = momentum * v + grad`, then `p = p - lr * v`. Parameters without a stored gradient are skipped | With momentum 0 this is plain gradient descent. A parameter without a gradient did not take part in the loss, so there is nothing to learn for it. |
| D28 | 5,000 randomly chosen training images are held out for validation | Settings such as the learning rate are chosen by comparing results. Comparing on the test set would fit the settings to it, and its accuracy would no longer show how the network does on new images. |
| D29 | The test set is evaluated once, after the last epoch | Looking at it after every epoch invites picking the best epoch, which would make the reported result too optimistic. |
| D30 | The training loop is library code (`axon/training.hpp`) | It can be tested on small synthetic data, and the CLI can reuse it. |
| D31 | `train_epoch` throws when a loss is not finite, before the weights are updated from it | One update from a NaN or infinite loss can turn the weights into NaN, and every later loss with them. Stopping at once shows where it went wrong. |
