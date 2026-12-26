#include "cli.hpp"

#include "axon/autograd.hpp"
#include "axon/data.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/model_file.hpp"
#include "axon/nn.hpp"
#include "axon/optim.hpp"
#include "axon/tensor.hpp"
#include "axon/training.hpp"
#include "axon/version.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "kernels/matmul.hpp"

namespace axon::cli {

namespace {

constexpr std::size_t classes = 10; // MNIST has the digits 0 to 9
constexpr std::uint64_t max_u32 = std::numeric_limits<std::uint32_t>::max();

// The arguments are wrong, as opposed to something failing while running.
class UsageError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

using Values = std::map<std::string, std::string>; // option name -> value

struct Option {
    std::string name;
    std::string value_name;
    std::string default_value; // empty when the option is required
    std::string description;
};

struct Command {
    std::string name;
    std::string description;
    std::vector<Option> options;
    void (*run)(const Values& values, std::ostream& out);
};

// ---- reading options ------------------------------------------------------

[[noreturn]] void invalid_value(const Values& values, const std::string& name,
                                const std::string& expected) {
    throw UsageError(name + " must be " + expected + ", got '" + values.at(name) + "'");
}

std::uint64_t integer(const Values& values, const std::string& name, std::uint64_t low,
                      std::uint64_t high) {
    const std::string& text = values.at(name);
    const char* const end = text.data() + text.size();
    std::uint64_t value = 0;
    const auto [stop, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || stop != end || value < low || value > high) {
        invalid_value(values, name,
                      "a whole number from " + std::to_string(low) + " to " + std::to_string(high));
    }
    return value;
}

// A number from `low` to below `high`, or above `low` when `low_allowed` is false.
float number(const Values& values, const std::string& name, float low, bool low_allowed, float high,
             const std::string& expected) {
    const std::string& text = values.at(name);
    std::size_t used = 0;
    float value = std::numeric_limits<float>::quiet_NaN();
    try {
        value = std::stof(text, &used);
    } catch (const std::logic_error&) { // no number at all, or outside the range of float
        invalid_value(values, name, expected);
    }
    const bool in_range = (low_allowed ? value >= low : value > low) && value < high; // not for NaN
    const bool starts_with_space = std::isspace(static_cast<unsigned char>(text.front())) != 0;
    if (used != text.size() || starts_with_space || !in_range) { // stof skips leading spaces
        invalid_value(values, name, expected);
    }
    return value;
}

Values parse_options(const Command& command, const std::vector<std::string>& args) {
    Values values;
    for (std::size_t i = 1; i < args.size(); i += 2) { // args[0] is the command
        const std::string& name = args[i];
        const bool known = std::any_of(command.options.begin(), command.options.end(),
                                       [&name](const Option& o) { return o.name == name; });
        if (!known) {
            throw UsageError("unknown option '" + name + "' for " + command.name);
        }
        if (values.contains(name)) {
            throw UsageError(name + " is given more than once");
        }
        if (i + 1 == args.size() || args[i + 1].empty() || args[i + 1].starts_with("--")) {
            throw UsageError(name + " needs a value");
        }
        values[name] = args[i + 1];
    }
    for (const Option& option : command.options) {
        if (option.default_value.empty() && !values.contains(option.name)) {
            throw UsageError(command.name + " needs " + option.name);
        }
        values.try_emplace(option.name, option.default_value); // keeps a value that was given
    }
    return values;
}

// ---- data and models ------------------------------------------------------

// `prefix` is "train" or "t10k", as in the names of the MNIST files.
data::ImageDataset load_images(const std::filesystem::path& folder, const std::string& prefix) {
    return data::load_mnist(folder / (prefix + "-images-idx3-ubyte"),
                            folder / (prefix + "-labels-idx1-ubyte"));
}

void check_fits(const nn::Mlp& model, const data::ImageDataset& dataset) {
    const std::size_t pixels = dataset.rows * dataset.cols;
    if (model.sizes().front() != pixels) {
        throw ShapeError("the model has " + std::to_string(model.sizes().front()) +
                         " inputs, but the images have " + std::to_string(pixels) + " pixels");
    }
    if (model.sizes().back() != classes) {
        throw ShapeError("the model has " + std::to_string(model.sizes().back()) +
                         " outputs, but there are " + std::to_string(classes) + " digits");
    }
}

std::string fixed(double value, int decimals) {
    std::ostringstream text; // its own stream, so the settings of the caller's stay as they are
    text << std::fixed << std::setprecision(decimals) << value;
    return text.str();
}

// ---- train ----------------------------------------------------------------

struct TrainOptions {
    std::filesystem::path out;
    std::filesystem::path data;
    std::size_t epochs;
    std::size_t hidden;
    std::size_t batch;
    float lr;
    float momentum;
    std::size_t validation;
    std::uint32_t seed;
};

TrainOptions train_options(const Values& values) {
    const float infinity = std::numeric_limits<float>::infinity();
    return {.out = values.at("--out"),
            .data = values.at("--data"),
            .epochs = integer(values, "--epochs", 1, max_u32),
            .hidden = integer(values, "--hidden", 1, max_u32),
            .batch = integer(values, "--batch", 1, max_u32),
            .lr = number(values, "--lr", 0.0f, false, infinity, "a finite number above 0"),
            .momentum =
                number(values, "--momentum", 0.0f, true, 1.0f, "a number from 0 to below 1"),
            .validation = integer(values, "--validation", 1, max_u32),
            .seed = static_cast<std::uint32_t>(integer(values, "--seed", 0, max_u32))};
}

// Finding out only after the training that the model cannot be saved would waste the training.
void check_output_path(const std::filesystem::path& path) {
    const std::filesystem::path folder = path.has_parent_path() ? path.parent_path() : ".";
    std::error_code ignored; // an error also means "not a folder"
    if (!std::filesystem::is_directory(folder, ignored)) {
        throw Error("--out: the folder " + folder.string() + " does not exist");
    }
    if (std::filesystem::is_directory(path, ignored)) {
        throw Error("--out: " + path.string() + " is a folder, not a file");
    }
}

void run_epochs(const nn::Mlp& model, const data::ImageDataset& dataset, data::Split& split,
                const TrainOptions& options, Generator& gen, std::ostream& out) {
    Sgd optimizer{model.parameters(), options.lr, options.momentum};
    out << "epoch  mean loss  validation accuracy  seconds" << std::endl;
    for (std::size_t epoch = 1; epoch <= options.epochs; ++epoch) {
        const auto start = std::chrono::steady_clock::now();
        data::shuffle(split.training, gen);
        const double loss = train_epoch(model, optimizer, dataset, split.training, options.batch);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        const double validation = accuracy(model, dataset, split.validation);
        out << std::setw(5) << epoch << std::setw(11) << fixed(loss, 4) << std::setw(20)
            << fixed(100.0 * validation, 2) << '%' << std::setw(9) << fixed(elapsed.count(), 1)
            << std::endl; // flushes, so every line appears at once
    }
}

void run_train(const Values& values, std::ostream& out) {
    const TrainOptions options = train_options(values);
    check_output_path(options.out);
    const data::ImageDataset dataset = load_images(options.data, "train");

    // The same order of random numbers as in examples/mnist_train.cpp.
    Generator gen{options.seed};
    data::Split split = data::split_indices(dataset.size(), options.validation, gen);
    const std::size_t inputs = dataset.rows * dataset.cols;
    const nn::Mlp model{{inputs, options.hidden, classes}, gen};
    out << split.training.size() << " training and " << split.validation.size()
        << " validation images\n"
        << "network: " << inputs << " - " << options.hidden << " - " << classes << "\n\n";
    run_epochs(model, dataset, split, options, gen, out);
    save_model(model, options.out);
    out << "\nsaved " << options.out.string() << '\n';
}

// ---- eval -----------------------------------------------------------------

void run_eval(const Values& values, std::ostream& out) {
    const std::unique_ptr<nn::Mlp> model = load_model(values.at("--model"));
    const data::ImageDataset test_set = load_images(values.at("--data"), "t10k");
    check_fits(*model, test_set);
    std::vector<std::size_t> all(test_set.size());
    std::iota(all.begin(), all.end(), std::size_t{0});
    out << "test accuracy: " << fixed(100.0 * accuracy(*model, test_set, all), 2) << "% of "
        << test_set.size() << " images\n";
}

// ---- predict --------------------------------------------------------------

void draw_image(const data::ImageDataset& dataset, std::size_t index, std::ostream& out) {
    constexpr std::string_view shades = " .:-=+*#%@"; // from light to dark
    const std::size_t start = index * dataset.rows * dataset.cols;
    for (std::size_t row = 0; row < dataset.rows; ++row) {
        for (std::size_t col = 0; col < dataset.cols; ++col) {
            const std::size_t pixel = dataset.pixels[start + row * dataset.cols + col];
            // Twice, because characters are about twice as tall as they are wide.
            out << std::string(2, shades[pixel * shades.size() / 256]);
        }
        out << '\n';
    }
}

// Softmax in double. Subtracting the maximum first makes the largest exponent 0, so nothing
// overflows (D22).
std::vector<double> softmax(const std::vector<float>& scores) {
    const double largest = *std::max_element(scores.begin(), scores.end());
    std::vector<double> probabilities;
    for (const float score : scores) {
        if (!std::isfinite(score)) { // finite weights can still give an infinite score
            throw Error("the model gives a score that is not finite");
        }
        probabilities.push_back(std::exp(static_cast<double>(score) - largest));
    }
    const double sum = std::accumulate(probabilities.begin(), probabilities.end(), 0.0);
    for (double& probability : probabilities) {
        probability /= sum;
    }
    return probabilities;
}

// The digits from the most to the least likely; equally likely ones stay in counting order.
std::vector<std::size_t> ranking(const std::vector<double>& probabilities) {
    std::vector<std::size_t> digits(probabilities.size());
    std::iota(digits.begin(), digits.end(), std::size_t{0});
    std::stable_sort(digits.begin(), digits.end(), [&](std::size_t a, std::size_t b) {
        return probabilities[a] > probabilities[b];
    });
    return digits;
}

void run_predict(const Values& values, std::ostream& out) {
    const std::size_t index =
        integer(values, "--index", 0, std::numeric_limits<std::size_t>::max());
    const std::unique_ptr<nn::Mlp> model = load_model(values.at("--model"));
    const data::ImageDataset test_set = load_images(values.at("--data"), "t10k");
    check_fits(*model, test_set);

    const NoGradGuard no_grad;
    const data::Batch batch = data::make_batch(test_set, std::vector<std::size_t>{index});
    const std::vector<double> probabilities = softmax(model->forward(batch.images).to_vector());
    const std::vector<std::size_t> digits = ranking(probabilities);
    draw_image(test_set, index, out);
    out << "\nprediction: " << digits[0] << "\ntrue label: " << batch.labels[0]
        << "\n\ndigit  probability\n";
    for (std::size_t i = 0; i < 3; ++i) {
        out << std::setw(5) << digits[i] << std::setw(13) << fixed(probabilities[digits[i]], 4)
            << '\n';
    }
}

// ---- bench ----------------------------------------------------------------

struct ProductSize { // of a product (m, k) x (k, n)
    std::size_t m;
    std::size_t k;
    std::size_t n;
};

struct KernelTimes { // in seconds
    double naive;
    double tiled;
};

using Kernel = decltype(&kernels::matmul_naive);

std::vector<float> random_values(std::size_t count, Generator& gen) {
    std::vector<float> values(count);
    for (float& value : values) {
        value = gen.uniform(-1.0f, 1.0f);
    }
    return values;
}

double run_once(Kernel kernel, const std::vector<float>& a, const std::vector<float>& b,
                std::vector<float>& c, const ProductSize& size) {
    const auto start = std::chrono::steady_clock::now();
    kernel(a.data(), b.data(), c.data(), size.m, size.k, size.n);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    return std::max(elapsed.count(), 1e-9); // the clock may be too coarse to see a tiny product
}

// The shortest time of each kernel, because other programs can only make a run slower (D40). The
// kernels take turns, so that a slow moment does not hit only one of them.
KernelTimes shortest_times(const ProductSize& size, std::size_t repeats, Generator& gen) {
    const std::vector<float> a = random_values(size.m * size.k, gen);
    const std::vector<float> b = random_values(size.k * size.n, gen);
    std::vector<float> c(size.m * size.n);
    const double infinity = std::numeric_limits<double>::infinity();
    KernelTimes best{infinity, infinity};
    for (std::size_t i = 0; i < repeats; ++i) {
        best.naive = std::min(best.naive, run_once(kernels::matmul_naive, a, b, c, size));
        best.tiled = std::min(best.tiled, run_once(kernels::matmul_tiled, a, b, c, size));
    }
    return best;
}

void run_bench(const Values& values, std::ostream& out) {
    const std::size_t cube = integer(values, "--size", 1, 4096);
    const std::size_t repeats = integer(values, "--repeats", 1, 1000);
    // The first three are the products of one training step of 784 - 128 - 10 with batches of 64:
    // the first layer, the gradient of its weight, and the second layer.
    const std::vector<ProductSize> sizes{
        {64, 784, 128}, {784, 64, 128}, {64, 128, 10}, {cube, cube, cube}};
    Generator gen{42};
    out << "       m x k x n  naive GFLOP/s  tiled GFLOP/s  speedup" << std::endl;
    for (const ProductSize& size : sizes) {
        const KernelTimes times = shortest_times(size, repeats, gen);
        // One multiplication and one addition for each of the m * k * n products.
        const double gflop = 2.0 * static_cast<double>(size.m * size.k * size.n) / 1e9;
        const std::string name = std::to_string(size.m) + " x " + std::to_string(size.k) + " x " +
                                 std::to_string(size.n);
        out << std::setw(16) << name << std::setw(15) << fixed(gflop / times.naive, 2)
            << std::setw(15) << fixed(gflop / times.tiled, 2) << std::setw(8)
            << fixed(times.naive / times.tiled, 1) << 'x' << std::endl; // flushes each line
    }
}

// ---- commands and usage ---------------------------------------------------

// The one place that lists the options. Parsing, defaults and --help all use it.
const std::vector<Command>& commands() {
    static const Option data_option{"--data", "FOLDER", "data/mnist",
                                    "the MNIST files, see scripts/fetch_mnist.sh"};
    static const Option model_option{"--model", "FILE", "", "a model saved by train"};
    static const std::vector<Command> all{
        {"train",
         "train a network on the MNIST training images and save it",
         {{"--out", "FILE", "", "where to save the model"},
          data_option,
          {"--epochs", "N", "5", "passes over the training images"},
          {"--hidden", "N", "128", "units in the hidden layer"},
          {"--batch", "N", "64", "images per training step"},
          {"--lr", "X", "0.05", "learning rate"},
          {"--momentum", "X", "0.9", "momentum, from 0 to below 1"},
          {"--validation", "N", "5000", "training images held out for validation"},
          {"--seed", "N", "42", "start of the random numbers"}},
         run_train},
        {"eval", "measure the accuracy on the test images", {model_option, data_option}, run_eval},
        {"predict",
         "draw one test image and predict its digit",
         {model_option, {"--index", "N", "", "which test image, from 0"}, data_option},
         run_predict},
        {"bench",
         "measure the speed of the matrix multiplication",
         {{"--size", "N", "512", "also multiply two N x N matrices, up to 4096"},
          {"--repeats", "N", "10", "runs of each product; the shortest counts"}},
         run_bench}};
    return all;
}

void print_usage(std::ostream& out) {
    out << "usage: axon COMMAND [OPTIONS]\n"
        << "       axon --help | --version\n";
    for (const Command& command : commands()) {
        out << '\n' << command.name << ": " << command.description << '\n';
        for (const Option& option : command.options) {
            std::string left = option.name + ' ' + option.value_name;
            left.resize(18, ' '); // lines up the descriptions
            const std::string note =
                option.default_value.empty() ? "required" : "default " + option.default_value;
            out << "  " << left << option.description << " (" << note << ")\n";
        }
    }
}

void dispatch(const std::vector<std::string>& args, std::ostream& out) {
    if (args.empty()) {
        throw UsageError("no command given");
    }
    if (args[0] == "--help" || args[0] == "--version") {
        if (args.size() > 1) {
            throw UsageError(args[0] + " takes no arguments");
        }
        if (args[0] == "--help") {
            print_usage(out);
        } else {
            out << "axon " << version() << '\n';
        }
        return;
    }
    for (const Command& command : commands()) {
        if (command.name == args[0]) {
            command.run(parse_options(command, args), out);
            return;
        }
    }
    throw UsageError("unknown command '" + args[0] + "'");
}

} // namespace

int run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
    try {
        dispatch(args, out);
        return 0;
    } catch (const UsageError& error) {
        err << "error: " << error.what() << "\n\n";
        print_usage(err);
        return 2;
    } catch (const std::exception& error) {
        err << "error: " << error.what() << '\n';
        return 1;
    }
}

} // namespace axon::cli
