#include "axon/data.hpp"
#include "axon/errors.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace axon::data {

namespace {

constexpr std::uint32_t image_magic = 2051;
constexpr std::uint32_t label_magic = 2049;
constexpr std::uint8_t max_label = 9;

struct IdxFile {
    std::vector<std::size_t> sizes; // the sizes in the header, e.g. {images, rows, columns}
    std::vector<std::uint8_t> data;
};

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& problem) {
    throw Error("load_mnist: " + path.string() + ": " + problem);
}

void read_bytes(std::ifstream& in, std::vector<std::uint8_t>& bytes,
                const std::filesystem::path& path) {
    // read() only accepts char*. Looking at bytes through a char pointer is always allowed and
    // changes no value.
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) {
        fail(path, "could not be read");
    }
}

// The big-endian number in the four bytes that start at `offset`. Built with shifts, so the
// result does not depend on the byte order of this machine.
std::uint32_t big_endian_u32(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        value = (value << 8) | bytes[offset + i];
    }
    return value;
}

// Reads an IDX file with `rank` sizes in its header. Checks everything the header claims before
// allocating memory for the data (D24).
IdxFile read_idx(const std::filesystem::path& path, std::uint32_t expected_magic,
                 std::size_t rank) {
    std::error_code error; // the overloads with an error_code report problems without throwing
    if (!std::filesystem::is_regular_file(path, error)) {
        fail(path, "not found, or not a regular file");
    }
    const std::uintmax_t file_size = std::filesystem::file_size(path, error);
    std::ifstream in{path, std::ios::binary};
    if (error || !in) {
        fail(path, "could not be opened");
    }

    std::vector<std::uint8_t> header(4 + 4 * rank);
    if (file_size < header.size()) {
        fail(path, "too short for its header: " + std::to_string(file_size) + " bytes, needs " +
                       std::to_string(header.size()));
    }
    read_bytes(in, header, path);
    const std::uint32_t magic = big_endian_u32(header, 0);
    if (magic != expected_magic) {
        fail(path, "wrong magic number: expected " + std::to_string(expected_magic) + ", got " +
                       std::to_string(magic));
    }

    IdxFile file;
    std::uintmax_t data_size = 1;
    for (std::size_t i = 0; i < rank; ++i) {
        const std::uint32_t size = big_endian_u32(header, 4 + 4 * i);
        if (size == 0) {
            fail(path, "size " + std::to_string(i) + " in the header is 0");
        }
        if (data_size > std::numeric_limits<std::uintmax_t>::max() / size) {
            fail(path, "the sizes in the header are too large");
        }
        data_size *= size;
        file.sizes.push_back(size);
    }
    // Subtracting is safe, because the file is at least as long as its header. Adding the header
    // to data_size instead could overflow.
    const std::uintmax_t actual_size = file_size - header.size();
    if (actual_size != data_size) {
        fail(path, "the header implies " + std::to_string(data_size) +
                       " bytes of data, but the file has " + std::to_string(actual_size));
    }

    file.data.resize(static_cast<std::size_t>(data_size));
    read_bytes(in, file.data, path);
    return file;
}

} // namespace

ImageDataset load_mnist(const std::filesystem::path& images, const std::filesystem::path& labels) {
    IdxFile image_file = read_idx(images, image_magic, 3);
    IdxFile label_file = read_idx(labels, label_magic, 1);
    if (image_file.sizes[0] != label_file.sizes[0]) {
        fail(images, "has " + std::to_string(image_file.sizes[0]) + " images, but " +
                         labels.string() + " has " + std::to_string(label_file.sizes[0]) +
                         " labels");
    }
    for (std::size_t i = 0; i < label_file.data.size(); ++i) {
        if (label_file.data[i] > max_label) {
            fail(labels, "label " + std::to_string(i) + " is " +
                             std::to_string(label_file.data[i]) + ", but the largest digit is 9");
        }
    }
    return {image_file.sizes[1], image_file.sizes[2], std::move(image_file.data),
            std::move(label_file.data)};
}

} // namespace axon::data
