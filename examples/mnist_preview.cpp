// Loads the MNIST test set and shows what is in it: the number of images, how often each digit
// appears, and the first few images drawn as text. Download the data, build, then run:
//     scripts/fetch_mnist.sh
//     ./build/debug/axon_example_mnist_preview [folder]      (default folder: data/mnist)

#include "axon/data.hpp"
#include "axon/errors.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string_view>

namespace {

using axon::data::ImageDataset;

void print_summary(const ImageDataset& dataset) {
    std::cout << dataset.size() << " images of " << dataset.rows << " x " << dataset.cols
              << " pixels\n\n";
    std::array<std::size_t, 10> counts{}; // load_mnist guarantees labels from 0 to 9
    for (const std::uint8_t label : dataset.labels) {
        ++counts[label];
    }
    std::cout << "digit  images\n";
    for (std::size_t digit = 0; digit < counts.size(); ++digit) {
        std::cout << "    " << digit << "  " << counts[digit] << '\n';
    }
}

void draw_image(const ImageDataset& dataset, std::size_t index) {
    constexpr std::string_view shades = " .:-=+*#%@"; // from light to dark
    // A std::uint8_t would be printed as a character, so convert the label to a number.
    std::cout << "\nimage " << index << ", label " << static_cast<int>(dataset.labels[index])
              << ":\n";
    const std::size_t start = index * dataset.rows * dataset.cols;
    for (std::size_t row = 0; row < dataset.rows; ++row) {
        for (std::size_t col = 0; col < dataset.cols; ++col) {
            const std::size_t pixel = dataset.pixels[start + row * dataset.cols + col];
            const char shade = shades[pixel * shades.size() / 256];
            std::cout << shade << shade; // characters are about twice as tall as they are wide
        }
        std::cout << '\n';
    }
}

} // namespace

int main(int argc, char* argv[]) {
    const std::filesystem::path folder = argc > 1 ? argv[1] : "data/mnist";
    try {
        const ImageDataset test_set = axon::data::load_mnist(folder / "t10k-images-idx3-ubyte",
                                                             folder / "t10k-labels-idx1-ubyte");
        print_summary(test_set);
        for (std::size_t i = 0; i < std::min(test_set.size(), std::size_t{3}); ++i) {
            draw_image(test_set, i);
        }
    } catch (const axon::Error& error) {
        std::cerr << "error: " << error.what() << '\n'
                  << "hint: run scripts/fetch_mnist.sh to download the dataset into data/mnist\n";
        return 1;
    }
    return 0;
}
