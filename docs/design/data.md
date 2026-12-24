# Data design

Status: accepted (Phase 4). This records how axon fetches MNIST, loads it and turns it into
batches. Decisions continue the numbering of [training.md](training.md).

## The files

MNIST has 60,000 training images and 10,000 test images of handwritten digits, each 28 x 28
pixels with one byte per pixel. `scripts/fetch_mnist.sh` stores four unpacked files in
`data/mnist/` (D27):

| File                      | Content                   |
| ------------------------- | ------------------------- |
| `train-images-idx3-ubyte` | 60,000 training images    |
| `train-labels-idx1-ubyte` | their labels, 0 to 9      |
| `t10k-images-idx3-ubyte`  | 10,000 test images        |
| `t10k-labels-idx1-ubyte`  | their labels, 0 to 9      |

## The IDX format

A file is a header followed directly by the data, one unsigned byte per value. Every header
number is a 32-bit unsigned integer in big-endian order, most significant byte first:

| Bytes    | Image file             | Label file             |
| -------- | ---------------------- | ---------------------- |
| 0 to 3   | magic number 2051      | magic number 2049      |
| 4 to 7   | number of images       | number of labels       |
| 8 to 11  | rows per image         | data starts here       |
| 12 to 15 | columns per image      |                        |
| 16 on    | pixels, row by row     |                        |

The magic number says which kind of file it is, so swapped paths are noticed. Most processors are
little-endian, so copying four bytes into an integer would give a wrong value there. The loader
builds each number from its bytes with shifts, which is correct on every machine.

## Loading

`load_mnist(images, labels)` in `axon/data.hpp`, namespace `axon::data`, returns an
`ImageDataset`: the image size, all pixels and all labels, as bytes (D25). For each file it checks,
in this order and before allocating memory for the data (D24):

1. it is a regular file, long enough for its header;
2. the magic number is the expected one;
3. no size in the header is 0;
4. multiplying the sizes does not overflow;
5. the file has exactly the size the header implies.

After reading, it checks that both files have the same count and that every label is at most 9.

## Batches

`split_indices(n, held_out, generator)` first divides the images at random into a training and a
validation group (D28 in [training.md](training.md)). An epoch is then one pass over the training
images in a new random order:

1. `shuffle(indices, generator)` puts the training indices into a new random order (D26).
2. Each step takes the next few indices, and `make_batch(dataset, indices)` copies those images
   into a float tensor of shape `(batch, rows * cols)`, with their labels in the same order.

Only the indices are shuffled; the images themselves never move.

## Decisions

| ID  | Decision | Reason |
| --- | -------- | ------ |
| D24 | Dataset files are untrusted. Everything the header claims is checked, including that the file has exactly the size it implies, before any memory is allocated for it. Every failure throws `axon::Error` naming the file | A damaged header could otherwise ask for a huge allocation or cause a read past the end of the data. |
| D25 | Pixels are kept as bytes and converted to float per batch, scaled by 1/255 to [0, 1] | The training images take 47 MB as bytes and 188 MB as floats. |
| D26 | Shuffling is our own Fisher-Yates over `Generator::below`, which uses rejection sampling | The algorithm of `std::shuffle` is not fixed by the standard, so the same seed could give another order on another platform (same reason as D7). Taking a random number modulo n would make small results slightly more likely; rejection sampling has no such bias. |
| D27 | `scripts/fetch_mnist.sh` downloads the files and verifies their SHA-256 before accepting them. The dataset is never committed | A checksum detects a damaged or replaced file whichever mirror it came from. Git keeps every version of a file forever, so large data does not belong there. |
