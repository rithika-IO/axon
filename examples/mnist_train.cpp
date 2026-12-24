// Trains a small network on MNIST and measures how many test images it gets right. Download the
// data, then build with the release preset: a debug build gives the same kind of result, but is
// several times slower.
//     scripts/fetch_mnist.sh
//     cmake --preset release && cmake --build --preset release
//     ./build/release/axon_example_mnist_train [folder]      (default folder: data/mnist)

#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/nn.hpp"
#include "axon/optim.hpp"
#include "axon/training.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

namespace data = axon::data;
namespace nn = axon::nn;

constexpr std::size_t classes = 10;
constexpr std::size_t hidden_units = 128;
constexpr std::size_t batch_size = 64;
constexpr int epochs = 5;
constexpr float learning_rate = 0.05f;
constexpr float momentum = 0.9f;
constexpr std::size_t validation_images = 5000;
constexpr std::uint32_t seed = 42;

void train(const std::filesystem::path& folder) {
    // Load both sets before training, so that a missing file is reported at once.
    const data::ImageDataset dataset = data::load_mnist(folder / "train-images-idx3-ubyte",
                                                        folder / "train-labels-idx1-ubyte");
    const data::ImageDataset test_set = data::load_mnist(folder / "t10k-images-idx3-ubyte",
                                                         folder / "t10k-labels-idx1-ubyte");

    // One generator drives the split, the weights and every shuffle, so a run can be repeated.
    axon::Generator gen{seed};
    data::Split split = data::split_indices(dataset.size(), validation_images, gen);
    const std::size_t inputs = dataset.rows * dataset.cols;
    nn::Sequential model;
    model.add<nn::Linear>(inputs, hidden_units, gen)
        .add<nn::ReLU>()
        .add<nn::Linear>(hidden_units, classes, gen);
    axon::Sgd optimizer{model.parameters(), learning_rate, momentum};

    std::cout << split.training.size() << " training, " << split.validation.size()
              << " validation and " << test_set.size() << " test images\n"
              << "network: " << inputs << " - " << hidden_units << " - " << classes << "\n\n"
              << "epoch  mean loss  validation accuracy  seconds" << std::endl;
    std::cout << std::fixed; // print a set number of digits after the decimal point
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        const auto start = std::chrono::steady_clock::now();
        data::shuffle(split.training, gen);
        const double loss =
            axon::train_epoch(model, optimizer, dataset, split.training, batch_size);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

        const double validation = axon::accuracy(model, dataset, split.validation);
        std::cout << std::setw(5) << epoch << std::setprecision(4) << std::setw(11) << loss
                  << std::setprecision(2) << std::setw(20) << 100.0 * validation << '%'
                  << std::setprecision(1) << std::setw(9) << elapsed.count() << std::endl;
    }

    // Only now, and only once (D29).
    std::vector<std::size_t> all_test_images(test_set.size());
    std::iota(all_test_images.begin(), all_test_images.end(), std::size_t{0});
    const double test_accuracy = axon::accuracy(model, test_set, all_test_images);
    std::cout << "\ntest accuracy: " << std::setprecision(2) << 100.0 * test_accuracy << "%\n";
}

} // namespace

int main(int argc, char* argv[]) {
    const std::filesystem::path folder = argc > 1 ? argv[1] : "data/mnist";
    try {
        train(folder);
    } catch (const axon::Error& error) {
        std::cerr << "error: " << error.what() << '\n'
                  << "hint: run scripts/fetch_mnist.sh to download the dataset into data/mnist\n";
        return 1;
    }
    return 0;
}
