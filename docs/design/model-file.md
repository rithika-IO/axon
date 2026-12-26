# Model file and command line design

Status: accepted (Phase 5). This records how axon stores a trained network and what the `axon`
tool does. Decisions continue the numbering of [data.md](data.md) and [training.md](training.md).

## The network

A file can only describe networks of a known form. `nn::Mlp(sizes, generator)` is that form:
`Linear` layers with `ReLU` between them and none after the last. The sizes {784, 128, 10} mean 784
inputs, one hidden layer of 128 units and 10 outputs, and they are all a file needs to rebuild the
network (D32).

## Byte layout

Every number is a 32-bit value in little-endian order, least significant byte first (D33). With `n`
layer sizes and `p` parameter values:

| Offset       | Bytes | Content                                                          |
| ------------ | ----- | ---------------------------------------------------------------- |
| 0            | 4     | the characters `AXON`                                            |
| 4            | 4     | format version, 1                                                |
| 8            | 4     | `n`, the number of layer sizes                                   |
| 12           | 4n    | the layer sizes, from the inputs to the outputs                  |
| 12 + 4n      | 4p    | the parameters as IEEE 754 floats                                |
| 12 + 4n + 4p | 4     | CRC-32 of all bytes before it (polynomial 0xEDB88320, as in zlib) |

The parameters are in the order of `parameters()`: the weight and then the bias of each layer, each
in row-major order. A layer with `i` inputs and `o` outputs has `i * o + o` values, so
784 - 128 - 10 has 101,770 values and its file 407,108 bytes.

## Loading

`load_model(path)` in `axon/model_file.hpp` does not trust the file (D34). It checks, in this order:

1. it is a regular file;
2. it is at least 16 bytes long, the size of the fields that are always present;
3. it starts with `AXON`, before the rest is read;
4. the version is 1;
5. there are at least 2 layer sizes, and the file is long enough to hold them all;
6. no layer size is 0;
7. the length is exactly what the sizes imply;
8. the checksum matches;
9. every parameter is finite.

No memory is allocated from a number in the file before step 7. Until then only the real length of
the file counts, so a header that claims 4294967295 x 4294967295 weights fails cleanly. Step 7
subtracts the values of one layer after the other from those that are left in the file, so no total
can overflow.

## Saving

`save_model(model, path)` refuses parameters that are not finite, writes `PATH.tmp`, checks that
everything was written, and renames the file to `PATH` (D35). If a step fails, it removes `PATH.tmp`
and throws. This protects against a full disk or an error in the program. It does not protect
against a power cut, because the C++ standard library cannot force data onto the disk.

## Commands

| Command                           | What it does                                                    |
| --------------------------------- | --------------------------------------------------------------- |
| `axon train --out FILE`           | trains on the MNIST training images and saves the network       |
| `axon eval --model FILE`          | prints the accuracy on the test images                          |
| `axon predict --model FILE --index N` | draws one test image and prints the three most likely digits |
| `axon bench`                      | measures the speed of `matmul`, see [performance.md](performance.md) |
| `axon --help`, `axon --version`   | prints the options with their defaults, or the version          |

| Option         | Commands      | Default      | Allowed values               |
| -------------- | ------------- | ------------ | ---------------------------- |
| `--out`        | train         | required     | a file in an existing folder |
| `--model`      | eval, predict | required     | a model file                 |
| `--index`      | predict       | required     | position of a test image, from 0 |
| `--data`       | train, eval, predict | `data/mnist` | folder with the MNIST files  |
| `--epochs`     | train         | 5            | 1 to 4294967295              |
| `--hidden`     | train         | 128          | 1 to 4294967295              |
| `--batch`      | train         | 64           | 1 to 4294967295              |
| `--lr`         | train         | 0.05         | finite and above 0           |
| `--momentum`   | train         | 0.9          | from 0 to below 1            |
| `--validation` | train         | 5000         | 1 to 4294967295              |
| `--seed`       | train         | 42           | 0 to 4294967295              |
| `--size`       | bench         | 512          | 1 to 4096                    |
| `--repeats`    | bench         | 10           | 1 to 1000                    |

`train` uses its random numbers in the same order as `examples/mnist_train.cpp`: the split, the
weights, then one shuffle per epoch. It checks that the folder of `--out` exists before it loads
anything, because finding out after the training would waste it. It does not measure the test
accuracy; that is what `eval` is for (D29).

| Exit code | Meaning                                                                             |
| --------- | ----------------------------------------------------------------------------------- |
| 0         | success                                                                             |
| 1         | something failed while running, e.g. a missing file or a model that does not fit the data |
| 2         | wrong usage: the reason and the usage go to the error stream, and nothing to the output |

## Decisions

| ID  | Decision | Reason |
| --- | -------- | ------ |
| D32 | `nn::Mlp` knows its layer sizes, so a file can describe the network | A `Sequential` can hold any module, and a list of modules cannot be rebuilt from its parameters alone. |
| D33 | The format is little-endian with a version number, written with shifts | Shifts give the same bytes on every machine. The version lets a later axon change the format and still recognise old files. |
| D34 | Model files are untrusted, as in D24. A CRC-32 detects accidental damage, not an attacker | A damaged file must give a clear error, not a crash or a network that is silently wrong. Anyone can compute a matching CRC for a changed file, so it proves nothing about who wrote it. |
| D35 | Saving writes `PATH.tmp` and renames it | A failed save leaves an old model intact, and a half-written file never appears under the final name. |
| D36 | The CLI is a function taking arguments and streams | Tests can call it and look at its output and exit code without starting a process. |
