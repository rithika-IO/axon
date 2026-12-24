#include "axon/data.hpp"
#include "axon/errors.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

using axon::data::ImageDataset;
using axon::data::load_mnist;

namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t image_magic = 2051;
constexpr std::uint32_t label_magic = 2049;
constexpr std::uint32_t huge = 0xFFFFFFFF;

// An IDX file: the magic number and the sizes in big-endian order, then the data.
Bytes idx(std::uint32_t magic, const std::vector<std::uint32_t>& sizes, const Bytes& data) {
    Bytes bytes;
    const auto append = [&bytes](std::uint32_t value) {
        for (const int shift : {24, 16, 8, 0}) {
            bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFF));
        }
    };
    append(magic);
    for (const std::uint32_t size : sizes) {
        append(size);
    }
    bytes.insert(bytes.end(), data.begin(), data.end());
    return bytes;
}

// Every test gets its own folder, because ctest may run tests at the same time. The folder is
// inside the build directory (set in tests/CMakeLists.txt), not in the shared /tmp, where other
// users of the machine could create files too.
class LoadMnist : public ::testing::Test {
protected:
    LoadMnist() {
        std::random_device random;
        do {
            folder_ = std::filesystem::path{AXON_TEST_TEMP_DIR} /
                      ("axon_mnist_test_" + std::to_string(random()));
        } while (!std::filesystem::create_directory(folder_)); // false if it already exists
        images_ = folder_ / "images";
        labels_ = folder_ / "labels";
        // Two images of 2 rows and 3 columns. Tests overwrite the file they want to break.
        write(images_, idx(image_magic, {2, 2, 3},
                           {0, 1, 2, 3, 4, 5, 250, 251, 252, 253, 254, 255}));
        write(labels_, idx(label_magic, {2}, {7, 0}));
    }

    ~LoadMnist() override {
        std::error_code ignored; // a destructor must not throw
        std::filesystem::remove_all(folder_, ignored);
    }

    static void write(const std::filesystem::path& path, const Bytes& bytes) {
        std::ofstream out{path, std::ios::binary};
        for (const std::uint8_t byte : bytes) {
            out.put(static_cast<char>(byte));
        }
    }

    // Loading must throw an axon::Error that names `culprit` and contains `problem`.
    void expect_error(const std::filesystem::path& culprit, const std::string& problem) const {
        try {
            static_cast<void>(load_mnist(images_, labels_));
            ADD_FAILURE() << "expected an error containing: " << problem;
        } catch (const axon::Error& error) {
            const std::string message = error.what();
            EXPECT_NE(message.find(culprit.string()), std::string::npos) << message;
            EXPECT_NE(message.find(problem), std::string::npos) << message;
        }
    }

    std::filesystem::path folder_;
    std::filesystem::path images_;
    std::filesystem::path labels_;
};

} // namespace

// ---- valid files ----------------------------------------------------------

TEST_F(LoadMnist, ReadsImagesAndLabels) {
    const ImageDataset dataset = load_mnist(images_, labels_);
    EXPECT_EQ(dataset.size(), std::size_t{2});
    EXPECT_EQ(dataset.rows, std::size_t{2});
    EXPECT_EQ(dataset.cols, std::size_t{3});
    EXPECT_EQ(dataset.pixels, (Bytes{0, 1, 2, 3, 4, 5, 250, 251, 252, 253, 254, 255}));
    EXPECT_EQ(dataset.labels, (Bytes{7, 0}));
}

TEST_F(LoadMnist, ReadsSizesOfMoreThanOneByte) {
    // 258 = 0x0102: a wrong byte order would give another number.
    write(images_, idx(image_magic, {1, 1, 258}, Bytes(258, 9)));
    write(labels_, idx(label_magic, {1}, {9}));
    const ImageDataset dataset = load_mnist(images_, labels_);
    EXPECT_EQ(dataset.cols, std::size_t{258});
    EXPECT_EQ(dataset.pixels, Bytes(258, 9));
}

// ---- damaged files --------------------------------------------------------

TEST_F(LoadMnist, MissingFileThrows) {
    std::filesystem::remove(labels_);
    expect_error(labels_, "not found");
    std::filesystem::remove(images_);
    expect_error(images_, "not found");
}

TEST_F(LoadMnist, FolderInsteadOfFileThrows) {
    images_ = folder_;
    expect_error(folder_, "not a regular file");
}

TEST_F(LoadMnist, EmptyFileThrows) {
    write(images_, {});
    expect_error(images_, "too short for its header: 0 bytes");
}

TEST_F(LoadMnist, HeaderCutShortThrows) {
    Bytes bytes = idx(image_magic, {2, 2, 3}, {});
    bytes.pop_back();
    write(images_, bytes);
    expect_error(images_, "too short for its header: 15 bytes");
}

TEST_F(LoadMnist, WrongMagicThrows) {
    write(labels_, idx(1234, {2}, {7, 0}));
    expect_error(labels_, "expected 2049, got 1234");
}

TEST_F(LoadMnist, SwappedPathsThrow) {
    write(labels_, idx(label_magic, {12}, Bytes(12, 1))); // long enough for an image header
    images_.swap(labels_);
    expect_error(images_, "expected 2051, got 2049");
}

TEST_F(LoadMnist, DataOfTheWrongLengthThrows) {
    write(images_, idx(image_magic, {2, 2, 3}, Bytes(11)));
    expect_error(images_, "implies 12 bytes of data, but the file has 11");
    write(images_, idx(image_magic, {2, 2, 3}, Bytes(13)));
    expect_error(images_, "implies 12 bytes of data, but the file has 13");
}

TEST_F(LoadMnist, SizeOfZeroThrows) {
    write(images_, idx(image_magic, {0, 2, 3}, {}));
    expect_error(images_, "size 0 in the header is 0");
    write(images_, idx(image_magic, {2, 2, 0}, {}));
    expect_error(images_, "size 2 in the header is 0");
}

TEST_F(LoadMnist, HugeSizesThrowWithoutAllocating) {
    // The first product does not fit in 64 bits. The others do, but not in the file.
    write(images_, idx(image_magic, {huge, huge, huge}, Bytes(12)));
    expect_error(images_, "too large");
    write(images_, idx(image_magic, {huge, huge, 1}, Bytes(12)));
    expect_error(images_, "but the file has 12");
    write(images_, idx(image_magic, {2, 2, 3}, Bytes(12)));
    write(labels_, idx(label_magic, {huge}, {7, 0}));
    expect_error(labels_, "implies 4294967295 bytes of data, but the file has 2");
}

// ---- files that do not fit together ---------------------------------------

TEST_F(LoadMnist, DifferentCountsThrow) {
    write(labels_, idx(label_magic, {3}, {7, 0, 1}));
    expect_error(images_, "has 2 images");
    expect_error(labels_, "has 3 labels");
}

TEST_F(LoadMnist, LabelAboveNineThrows) {
    write(labels_, idx(label_magic, {2}, {9, 10}));
    expect_error(labels_, "label 1 is 10");
}
