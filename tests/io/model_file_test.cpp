#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/model_file.hpp"
#include "axon/nn.hpp"
#include "axon/tensor.hpp"
#include "support/idx_files.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using axon::Generator;
using axon::load_model;
using axon::NoGradGuard;
using axon::save_model;
using axon::Tensor;
using axon::nn::Mlp;
using axon::testing::Bytes;
using axon::testing::TempFolder;
using axon::testing::write_bytes;

namespace {

// Sizes {2, 1}, weights 1 and -2, bias 0.5. Computed separately in Python (D33), so never change
// these bytes to make a test pass.
const Bytes known_file{0x41, 0x58, 0x4f, 0x4e, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
                       0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f,
                       0x00, 0x00, 0x00, 0xc0, 0x00, 0x00, 0x00, 0x3f, 0x8e, 0x67, 0xa3, 0x23};

class ModelFile : public ::testing::Test {
protected:
    // Gives a {2, 1} network the weights `first` and -2 and the bias 0.5.
    static void set_values(const Mlp& model, float first) {
        const NoGradGuard no_grad;
        model.parameters()[0].copy_from(Tensor::from_vector({2, 1}, {first, -2}));
        model.parameters()[1].copy_from(Tensor::from_vector({1}, {0.5f}));
    }

    static Bytes read_bytes(const std::filesystem::path& path) {
        std::ifstream in{path, std::ios::binary};
        return Bytes(std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{});
    }

    [[nodiscard]] std::size_t files_in_folder() const {
        const std::filesystem::directory_iterator files{folder_.path()};
        return static_cast<std::size_t>(std::distance(begin(files), end(files)));
    }

    // Loading a file with these bytes must throw an axon::Error that names the file and contains
    // `problem`.
    void expect_rejected(const Bytes& bytes, const std::string& problem) const {
        write_bytes(path_, bytes);
        try {
            static_cast<void>(load_model(path_));
            ADD_FAILURE() << "expected an error containing: " << problem;
        } catch (const axon::Error& error) {
            const std::string message = error.what();
            EXPECT_NE(message.find(path_.string()), std::string::npos) << message;
            EXPECT_NE(message.find(problem), std::string::npos) << message;
        }
    }

    // `known_file` with the four bytes at `offset` replaced by `value`, in little-endian order.
    static Bytes with_u32(std::size_t offset, std::uint32_t value) {
        Bytes bytes = known_file;
        for (std::size_t i = 0; i < 4; ++i) {
            bytes.at(offset + i) = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFF);
        }
        return bytes;
    }

    TempFolder folder_;
    std::filesystem::path path_ = folder_.path() / "model.axon";
    Generator gen_{1};
};

} // namespace

// ---- the format -----------------------------------------------------------

TEST_F(ModelFile, SavesExactlyTheKnownBytes) {
    const Mlp model{{2, 1}, gen_};
    set_values(model, 1);
    save_model(model, path_);
    EXPECT_EQ(read_bytes(path_), known_file);
}

TEST_F(ModelFile, LoadsTheKnownBytes) {
    write_bytes(path_, known_file);
    const std::unique_ptr<Mlp> model = load_model(path_);
    EXPECT_EQ(model->sizes(), (std::vector<std::size_t>{2, 1}));
    EXPECT_EQ(model->parameters()[0].to_vector(), (std::vector<float>{1, -2}));
    EXPECT_EQ(model->parameters()[1].to_vector(), (std::vector<float>{0.5f}));
}

TEST_F(ModelFile, RoundTripGivesIdenticalOutputs) {
    const Mlp model{{5, 7, 6, 3}, gen_};
    save_model(model, path_);
    const std::unique_ptr<Mlp> loaded = load_model(path_);
    const Tensor x = Tensor::uniform({4, 5}, -1.0f, 1.0f, gen_);
    EXPECT_EQ(loaded->sizes(), model.sizes());
    EXPECT_EQ(loaded->forward(x).to_vector(), model.forward(x).to_vector());
}

TEST_F(ModelFile, LoadedParametersCanBeTrained) {
    write_bytes(path_, known_file);
    const std::unique_ptr<Mlp> model = load_model(path_);
    for (const Tensor& parameter : model->parameters()) {
        EXPECT_TRUE(parameter.requires_grad());
        EXPECT_TRUE(parameter.is_leaf());
    }
    EXPECT_TRUE(axon::is_grad_enabled());
}

// ---- saving ---------------------------------------------------------------

TEST_F(ModelFile, SavingAgainReplacesTheFile) {
    const Mlp model{{2, 1}, gen_};
    set_values(model, 7);
    save_model(model, path_);
    set_values(model, 1);
    save_model(model, path_);
    EXPECT_EQ(read_bytes(path_), known_file);
    EXPECT_EQ(files_in_folder(), std::size_t{1}); // no .tmp file is left
}

TEST_F(ModelFile, SavingValuesThatAreNotFiniteKeepsTheOldFile) {
    write_bytes(path_, known_file);
    const Mlp model{{2, 1}, gen_};
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const float bad : {inf, -inf, nan}) {
        set_values(model, bad);
        EXPECT_THROW(save_model(model, path_), axon::Error) << bad;
    }
    EXPECT_EQ(read_bytes(path_), known_file);
    EXPECT_EQ(files_in_folder(), std::size_t{1});
}

TEST_F(ModelFile, SavingIntoAMissingFolderThrows) {
    const Mlp model{{2, 1}, gen_};
    EXPECT_THROW(save_model(model, folder_.path() / "missing" / "model.axon"), axon::Error);
    EXPECT_EQ(files_in_folder(), std::size_t{0});
}

TEST_F(ModelFile, AFailedRenameLeavesNoTemporaryFile) {
    std::filesystem::create_directory(path_); // a file cannot replace a folder
    const Mlp model{{2, 1}, gen_};
    EXPECT_THROW(save_model(model, path_), axon::Error);
    EXPECT_EQ(files_in_folder(), std::size_t{1}); // only the folder itself
}

TEST_F(ModelFile, AFailedWriteKeepsTheOldFile) {
    write_bytes(path_, known_file);
    std::filesystem::path temporary = path_;
    temporary += ".tmp";
    std::filesystem::create_directory(temporary); // so the temporary file cannot be created
    const Mlp model{{2, 1}, gen_};
    EXPECT_THROW(save_model(model, path_), axon::Error);
    EXPECT_EQ(read_bytes(path_), known_file);
    EXPECT_TRUE(std::filesystem::is_directory(temporary)); // not ours, so it is not removed
}

// ---- damaged files --------------------------------------------------------

TEST_F(ModelFile, MissingFileAndFolderThrow) {
    EXPECT_THROW(static_cast<void>(load_model(path_)), axon::Error);
    EXPECT_THROW(static_cast<void>(load_model(folder_.path())), axon::Error);
}

TEST_F(ModelFile, EveryShorterFileIsRejected) {
    for (std::size_t length = 0; length < known_file.size(); ++length) {
        const auto end = known_file.begin() + static_cast<std::ptrdiff_t>(length);
        write_bytes(path_, Bytes(known_file.begin(), end));
        EXPECT_THROW(static_cast<void>(load_model(path_)), axon::Error) << length << " bytes";
    }
}

TEST_F(ModelFile, OneExtraByteIsRejected) {
    Bytes bytes = known_file;
    bytes.push_back(0);
    expect_rejected(bytes, "does not match its layer sizes (2, 1)");
}

TEST_F(ModelFile, EveryFlippedBitIsRejected) {
    for (std::size_t bit = 0; bit < 8 * known_file.size(); ++bit) {
        Bytes bytes = known_file;
        bytes[bit / 8] = static_cast<std::uint8_t>(bytes[bit / 8] ^ (1U << (bit % 8)));
        write_bytes(path_, bytes);
        EXPECT_THROW(static_cast<void>(load_model(path_)), axon::Error) << "bit " << bit;
    }
}

TEST_F(ModelFile, EachCheckHasItsOwnMessage) {
    expect_rejected(Bytes(15), "too short for a model file: 15 bytes");
    expect_rejected(with_u32(0, 0), "does not start with AXON");
    expect_rejected(with_u32(4, 2), "unsupported version 2");
    expect_rejected(with_u32(8, 1), "needs at least 2 layer sizes, has 1");
    expect_rejected(with_u32(8, 6), "too short for its 6 layer sizes");
    expect_rejected(with_u32(16, 0), "layer size 1 is 0");
    expect_rejected(with_u32(12, 3), "does not match its layer sizes (3, 1)");
    expect_rejected(with_u32(20, 0), "wrong checksum");
}

TEST_F(ModelFile, HugeSizesAreRejectedWithoutAllocating) {
    constexpr std::uint32_t huge = 0xFFFFFFFF;
    expect_rejected(with_u32(8, huge), "too short for its 4294967295 layer sizes");
    Bytes bytes = with_u32(12, huge);
    for (std::size_t i = 16; i < 20; ++i) {
        bytes[i] = 0xFF;
    }
    expect_rejected(bytes, "does not match its layer sizes (4294967295, 4294967295)");
}

TEST_F(ModelFile, ValuesThatAreNotFiniteAreRejected) {
    // The known file with infinity and NaN as the first weight. The checksums, also from Python,
    // are right, so only the check for finite values can reject these files.
    Bytes infinite = with_u32(20, 0x7f800000);
    Bytes not_a_number = with_u32(20, 0x7fc00000);
    const Bytes infinite_checksum{0x89, 0x64, 0x31, 0xfd};
    const Bytes not_a_number_checksum{0x29, 0x63, 0x8b, 0x63};
    for (std::size_t i = 0; i < 4; ++i) {
        infinite[32 + i] = infinite_checksum[i];
        not_a_number[32 + i] = not_a_number_checksum[i];
    }
    expect_rejected(infinite, "parameter value 0 is not finite");
    expect_rejected(not_a_number, "parameter value 0 is not finite");
}
