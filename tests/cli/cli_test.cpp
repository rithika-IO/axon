#include "cli.hpp"

#include "axon/autograd.hpp"
#include "axon/generator.hpp"
#include "axon/model_file.hpp"
#include "axon/nn.hpp"
#include "axon/tensor.hpp"
#include "support/idx_files.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using axon::Generator;
using axon::nn::Mlp;
using axon::testing::Bytes;
using axon::testing::idx;
using axon::testing::image_magic;
using axon::testing::label_magic;
using axon::testing::TempFolder;
using axon::testing::write_bytes;

namespace {

using Args = std::vector<std::string>;

struct Result {
    int exit_code;
    std::string out;
    std::string err;
};

Result run(const Args& args) {
    std::ostringstream out;
    std::ostringstream err;
    const int exit_code = axon::cli::run(args, out, err);
    return {exit_code, out.str(), err.str()};
}

bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

// Writes `count` images of 2 x 5 pixels with the labels 0, 1, ... 9, 0, ... The pixel at the
// position of the label is white and the others are dark, so the problem is easy to learn.
void write_images(const std::filesystem::path& folder, const std::string& prefix,
                  std::uint32_t count, Generator& gen) {
    Bytes pixels;
    Bytes labels;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t label = i % 10;
        for (std::uint32_t pixel = 0; pixel < 10; ++pixel) {
            const std::size_t value = pixel == label ? 255 : gen.below(100);
            pixels.push_back(static_cast<std::uint8_t>(value));
        }
        labels.push_back(static_cast<std::uint8_t>(label));
    }
    write_bytes(folder / (prefix + "-images-idx3-ubyte"), idx(image_magic, {count, 2, 5}, pixels));
    write_bytes(folder / (prefix + "-labels-idx1-ubyte"), idx(label_magic, {count}, labels));
}

class Cli : public ::testing::Test {
protected:
    Cli() {
        Generator gen{1};
        write_images(folder_.path(), "train", 600, gen);
        write_images(folder_.path(), "t10k", 50, gen);
    }

    [[nodiscard]] Args train_args() const {
        return {"train", "--out",   model_, "--data",       data_, "--epochs", "5", "--hidden",
                "16",    "--batch", "16",   "--validation", "100"};
    }

    TempFolder folder_;
    std::string data_ = folder_.path().string();
    std::string model_ = (folder_.path() / "model.axon").string();
};

} // namespace

// ---- the three commands ---------------------------------------------------

TEST_F(Cli, TrainsEvaluatesAndPredicts) {
    const Result train = run(train_args());
    ASSERT_EQ(train.exit_code, 0) << train.err;
    EXPECT_TRUE(contains(train.out, "500 training and 100 validation images")) << train.out;
    EXPECT_TRUE(contains(train.out, "network: 10 - 16 - 10")) << train.out;
    EXPECT_TRUE(contains(train.out, "\n    5 ")) << train.out; // the line of the last epoch
    EXPECT_TRUE(contains(train.out, "saved " + model_)) << train.out;
    EXPECT_FALSE(contains(train.out, "test accuracy")) << train.out; // that is for eval (D29)
    EXPECT_FALSE(contains(train.out, "test images")) << train.out;
    EXPECT_EQ(train.err, "");

    const Result eval = run({"eval", "--model", model_, "--data", data_});
    ASSERT_EQ(eval.exit_code, 0) << eval.err;
    EXPECT_EQ(eval.out, "test accuracy: 100.00% of 50 images\n");

    const Result predict = run({"predict", "--model", model_, "--index", "13", "--data", data_});
    ASSERT_EQ(predict.exit_code, 0) << predict.err;
    EXPECT_TRUE(contains(predict.out, "@@")) << predict.out; // the white pixel
    EXPECT_TRUE(contains(predict.out, "prediction: 3\ntrue label: 3\n")) << predict.out;
    EXPECT_TRUE(contains(predict.out, "digit  probability\n    3 ")) << predict.out;
}

TEST_F(Cli, PredictShowsTheThreeMostLikelyDigits) {
    // All weights are 0, so the biases are the scores: 1000 for 4, 1000 - ln(3) for 2, else 0.
    // The probabilities are then 0.75 and 0.25, although exp(1000) would overflow.
    Generator gen{1};
    const Mlp model{{10, 10}, gen};
    {
        const axon::NoGradGuard no_grad;
        model.parameters()[0].copy_from(axon::Tensor::zeros({10, 10}));
        model.parameters()[1].copy_from(
            axon::Tensor::from_vector({10}, {0, 0, 998.901388f, 0, 1000, 0, 0, 0, 0, 0}));
    }
    axon::save_model(model, model_);
    const Result result = run({"predict", "--model", model_, "--index", "0", "--data", data_});
    ASSERT_EQ(result.exit_code, 0) << result.err;
    EXPECT_TRUE(contains(result.out, "prediction: 4\ntrue label: 0\n")) << result.out;
    const std::string table = "    4       0.7500\n    2       0.2500\n    0       0.0000\n";
    EXPECT_TRUE(contains(result.out, table)) << result.out;
}

TEST_F(Cli, BenchMeasuresBothKernels) {
    const Result result = run({"bench", "--size", "8", "--repeats", "1"});
    ASSERT_EQ(result.exit_code, 0) << result.err;
    EXPECT_EQ(result.err, "");
    for (const char* const text : {"naive GFLOP/s", "tiled GFLOP/s", "64 x 784 x 128",
                                   "784 x 64 x 128", "64 x 128 x 10", "8 x 8 x 8"}) {
        EXPECT_TRUE(contains(result.out, text)) << text;
    }
    EXPECT_FALSE(contains(result.out, "inf")) << result.out;
    EXPECT_FALSE(contains(result.out, "nan")) << result.out;
}

TEST_F(Cli, HelpListsEveryOptionWithItsDefault) {
    const Result result = run({"--help"});
    EXPECT_EQ(result.exit_code, 0);
    EXPECT_EQ(result.err, "");
    for (const char* const text :
         {"train:", "eval:", "predict:", "bench:", "--size N", "default 512)", "--repeats N",
          "default 10)", "--out FILE", "--model FILE", "--index N", "(required)",
          "--data FOLDER", "default data/mnist", "--epochs N", "default 5)", "--hidden N",
          "default 128)", "--batch N", "default 64)", "--lr X", "default 0.05)", "--momentum X",
          "default 0.9)", "--validation N", "default 5000)", "--seed N", "default 42)"}) {
        EXPECT_TRUE(contains(result.out, text)) << text;
    }
}

TEST_F(Cli, VersionIsPrinted) {
    const Result result = run({"--version"});
    EXPECT_EQ(result.exit_code, 0);
    EXPECT_TRUE(result.out.starts_with("axon ")) << result.out;
    EXPECT_EQ(result.err, "");
}

// ---- wrong usage: exit code 2 ---------------------------------------------

TEST_F(Cli, WrongUsageReturnsTwo) {
    const std::vector<Args> wrong{
        {},
        {"fly"},
        {"--help", "train"},
        {"--version", "1"},
        {"train"}, // a required option is missing
        {"eval"},
        {"predict", "--model", model_},
        {"predict", "--index", "0"},
        {"eval", "--model"}, // the value is missing
        {"eval", "--model", ""},
        {"eval", "--model", "--data", data_},
        {"eval", "--model", model_, "--speed", "9"}, // unknown option
        {"eval", "--model", model_, "--epochs", "5"}, // an option of another command
        {"eval", "--model", model_, "extra"},
        {"eval", "--model", model_, "--model", model_}, // repeated
    };
    for (const Args& args : wrong) {
        const Result result = run(args);
        const std::string shown = ::testing::PrintToString(args);
        EXPECT_EQ(result.exit_code, 2) << shown;
        EXPECT_EQ(result.out, "") << shown;
        EXPECT_TRUE(result.err.starts_with("error: ")) << shown;
        EXPECT_TRUE(contains(result.err, "usage: axon")) << shown;
    }
}

TEST_F(Cli, InvalidNumbersReturnTwo) {
    const std::vector<Args> wrong{
        {"--epochs", "0"}, {"--epochs", "-1"}, {"--epochs", "5x"}, {"--epochs", " 5"},
        {"--epochs", "2.5"}, {"--epochs", "99999999999999999999"},
        {"--hidden", "0"}, {"--hidden", "4294967296"},
        {"--batch", "0"},
        {"--validation", "0"},
        {"--seed", "4294967296"}, {"--seed", "x"},
        {"--lr", "0"}, {"--lr", "-0.1"}, {"--lr", "nan"}, {"--lr", "inf"}, {"--lr", "1e99"},
        {"--lr", "0.1x"}, {"--lr", " 0.1"}, {"--lr", "fast"},
        {"--momentum", "1"}, {"--momentum", "-0.1"}, {"--momentum", "nan"},
    };
    for (const Args& option : wrong) {
        const Result result =
            run({"train", "--out", model_, "--data", data_, option[0], option[1]});
        const std::string shown = ::testing::PrintToString(option);
        EXPECT_EQ(result.exit_code, 2) << shown;
        EXPECT_EQ(result.out, "") << shown;
        EXPECT_TRUE(contains(result.err, option[0] + " must be")) << result.err;
    }
    for (const std::string index : {"-1", "1.0", "one"}) {
        EXPECT_EQ(run({"predict", "--model", model_, "--index", index}).exit_code, 2) << index;
    }
    const std::vector<Args> wrong_bench{
        {"--size", "0"}, {"--size", "4097"}, {"--size", "8x"},
        {"--repeats", "0"}, {"--repeats", "1001"}, {"--repeats", "-1"},
    };
    for (const Args& option : wrong_bench) {
        const Result result = run({"bench", option[0], option[1]});
        const std::string shown = ::testing::PrintToString(option);
        EXPECT_EQ(result.exit_code, 2) << shown;
        EXPECT_EQ(result.out, "") << shown;
        EXPECT_TRUE(contains(result.err, option[0] + " must be")) << result.err;
    }
}

// ---- failing while running: exit code 1 -----------------------------------

TEST_F(Cli, MissingFilesReturnOne) {
    const Result no_model = run({"eval", "--model", model_, "--data", data_});
    EXPECT_EQ(no_model.exit_code, 1);
    EXPECT_EQ(no_model.out, "");
    EXPECT_TRUE(contains(no_model.err, model_)) << no_model.err;
    EXPECT_FALSE(contains(no_model.err, "usage")) << no_model.err; // the usage was right

    const Result no_data = run({"train", "--out", model_, "--data", data_ + "/missing"});
    EXPECT_EQ(no_data.exit_code, 1);
    EXPECT_TRUE(contains(no_data.err, "train-images-idx3-ubyte")) << no_data.err;
}

TEST_F(Cli, UnusableOutputPathReturnsOneBeforeAnythingElse) {
    // The data folder does not exist either: the error shows that --out is checked first.
    const std::string missing = data_ + "/missing";
    const Result no_folder = run({"train", "--out", missing + "/m.axon", "--data", missing});
    EXPECT_EQ(no_folder.exit_code, 1);
    EXPECT_EQ(no_folder.out, "");
    EXPECT_TRUE(contains(no_folder.err, "--out: the folder " + missing)) << no_folder.err;

    const Result folder = run({"train", "--out", data_, "--data", missing});
    EXPECT_EQ(folder.exit_code, 1);
    EXPECT_EQ(folder.out, "");
    EXPECT_TRUE(contains(folder.err, "is a folder")) << folder.err;
}

TEST_F(Cli, ValidationSetAsLargeAsTheDatasetReturnsOne) {
    const Result result =
        run({"train", "--out", model_, "--data", data_, "--validation", "600"});
    EXPECT_EQ(result.exit_code, 1);
    EXPECT_FALSE(std::filesystem::exists(model_));
}

TEST_F(Cli, IndexOutOfRangeReturnsOne) {
    Generator gen{1};
    axon::save_model(Mlp{{10, 10}, gen}, model_);
    const Result result = run({"predict", "--model", model_, "--index", "50", "--data", data_});
    EXPECT_EQ(result.exit_code, 1);
    EXPECT_EQ(result.out, "");
    EXPECT_TRUE(contains(result.err, "index 50")) << result.err;
}

TEST_F(Cli, ModelOfTheWrongSizeReturnsOne) {
    Generator gen{1};
    axon::save_model(Mlp{{3, 10}, gen}, model_);
    const Result inputs = run({"eval", "--model", model_, "--data", data_});
    EXPECT_EQ(inputs.exit_code, 1);
    EXPECT_TRUE(contains(inputs.err, "3 inputs, but the images have 10 pixels")) << inputs.err;

    axon::save_model(Mlp{{10, 4}, gen}, model_);
    const Result outputs = run({"predict", "--model", model_, "--index", "0", "--data", data_});
    EXPECT_EQ(outputs.exit_code, 1);
    EXPECT_TRUE(contains(outputs.err, "4 outputs, but there are 10 digits")) << outputs.err;
}

TEST_F(Cli, ScoresThatAreNotFiniteReturnOne) {
    Generator gen{1};
    const Mlp model{{10, 10, 10}, gen};
    {
        const axon::NoGradGuard no_grad;
        for (axon::Tensor& parameter : model.parameters()) {
            parameter.copy_from(axon::Tensor::full(parameter.shape(), 3e38f)); // finite
        }
    }
    axon::save_model(model, model_);
    const Result result = run({"predict", "--model", model_, "--index", "0", "--data", data_});
    EXPECT_EQ(result.exit_code, 1);
    EXPECT_TRUE(contains(result.err, "not finite")) << result.err;
}
