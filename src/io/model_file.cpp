#include "axon/autograd.hpp"
#include "axon/errors.hpp"
#include "axon/generator.hpp"
#include "axon/model_file.hpp"
#include "axon/nn.hpp"
#include "axon/shape.hpp"
#include "axon/tensor.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace axon {

namespace {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4,
              "model files store 32-bit IEEE 754 floats");

using Bytes = std::vector<std::uint8_t>;

constexpr std::string_view magic = "AXON";
constexpr std::uint32_t format_version = 1;
constexpr std::size_t word_size = 4; // every field has 4 bytes
constexpr std::size_t version_offset = 4;
constexpr std::size_t count_offset = 8;
constexpr std::size_t sizes_offset = 12;
constexpr std::size_t min_file_size = 16; // magic, version, number of sizes, checksum

[[noreturn]] void fail(std::string_view function, const std::filesystem::path& path,
                       const std::string& problem) {
    throw Error(std::string{function} + ": " + path.string() + ": " + problem);
}

[[noreturn]] void fail_load(const std::filesystem::path& path, const std::string& problem) {
    fail("load_model", path, problem);
}

void append_u32(Bytes& bytes, std::uint32_t value) {
    for (const int shift : {0, 8, 16, 24}) { // least significant byte first
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFF));
    }
}

std::uint32_t read_u32(std::span<const std::uint8_t> bytes, std::size_t offset) {
    std::uint32_t value = 0;
    for (std::size_t i = word_size; i > 0; --i) {
        value = (value << 8) | bytes[offset + i - 1];
    }
    return value;
}

// CRC-32 as in zlib: the remainder of dividing the bytes, seen as one long binary polynomial, by
// a fixed one. Changing any single bit changes the remainder.
std::uint32_t crc32(std::span<const std::uint8_t> bytes) {
    std::uint32_t crc = 0xFFFFFFFF;
    for (const std::uint8_t byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1U) != 0 ? (crc >> 1) ^ 0xEDB88320 : crc >> 1;
        }
    }
    return ~crc;
}

// ---- saving ---------------------------------------------------------------

Bytes to_bytes(const nn::Mlp& model, const std::filesystem::path& path) {
    Bytes bytes(magic.begin(), magic.end());
    append_u32(bytes, format_version);
    append_u32(bytes, static_cast<std::uint32_t>(model.sizes().size()));
    for (const std::size_t size : model.sizes()) {
        if (size > std::numeric_limits<std::uint32_t>::max()) {
            fail("save_model", path, "layer size " + std::to_string(size) + " is too large");
        }
        append_u32(bytes, static_cast<std::uint32_t>(size));
    }
    for (const Tensor& parameter : model.parameters()) {
        for (const float value : parameter.to_vector()) {
            if (!std::isfinite(value)) {
                fail("save_model", path, "the model has a parameter that is not finite");
            }
            append_u32(bytes, std::bit_cast<std::uint32_t>(value));
        }
    }
    append_u32(bytes, crc32(bytes));
    return bytes;
}

// ---- loading --------------------------------------------------------------

// The whole file. Its buffer has the real size of the file, not one that the file claims.
Bytes read_file(const std::filesystem::path& path) {
    std::error_code error; // the overloads with an error_code report problems without throwing
    if (!std::filesystem::is_regular_file(path, error)) {
        fail_load(path, "not found, or not a regular file");
    }
    const std::uintmax_t file_size = std::filesystem::file_size(path, error);
    std::ifstream in{path, std::ios::binary};
    if (error || !in) {
        fail_load(path, "could not be opened");
    }
    if (file_size < min_file_size) {
        fail_load(path, "too short for a model file: " + std::to_string(file_size) + " bytes");
    }

    std::string start(magic.size(), '\0');
    in.read(start.data(), static_cast<std::streamsize>(start.size()));
    if (!in || start != magic) {
        fail_load(path, "not a model file: it does not start with AXON");
    }
    Bytes bytes(static_cast<std::size_t>(file_size));
    in.seekg(0);
    // read() only accepts char*. Looking at bytes through a char pointer is always allowed.
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) {
        fail_load(path, "could not be read");
    }
    return bytes;
}

std::vector<std::size_t> read_sizes(const Bytes& bytes, const std::filesystem::path& path) {
    const std::uint32_t version = read_u32(bytes, version_offset);
    if (version != format_version) {
        fail_load(path, "unsupported version " + std::to_string(version) + ", expected " +
                            std::to_string(format_version));
    }
    const std::uint32_t count = read_u32(bytes, count_offset);
    if (count < 2) {
        fail_load(path, "needs at least 2 layer sizes, has " + std::to_string(count));
    }
    if (count > (bytes.size() - min_file_size) / word_size) {
        fail_load(path, "too short for its " + std::to_string(count) + " layer sizes");
    }
    std::vector<std::size_t> sizes;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t size = read_u32(bytes, sizes_offset + i * word_size);
        if (size == 0) {
            fail_load(path, "layer size " + std::to_string(i) + " is 0");
        }
        sizes.push_back(size);
    }
    return sizes;
}

// Throws unless the file has exactly the parameters that `sizes` imply. Takes the values of each
// layer from those that are left, so no total is computed that could overflow.
void check_length(const Bytes& bytes, const std::vector<std::size_t>& sizes,
                  const std::filesystem::path& path) {
    const std::size_t value_bytes = bytes.size() - min_file_size - sizes.size() * word_size;
    std::uint64_t left = value_bytes / word_size;
    bool fits = value_bytes % word_size == 0;
    for (std::size_t i = 1; fits && i < sizes.size(); ++i) {
        // Both sizes are below 2^32, so this product is below 2^64.
        const std::uint64_t needed = std::uint64_t{sizes[i]} * (std::uint64_t{sizes[i - 1]} + 1);
        fits = needed <= left;
        left -= fits ? needed : 0;
    }
    if (!fits || left != 0) {
        fail_load(path, "its length of " + std::to_string(bytes.size()) +
                            " bytes does not match its layer sizes " + shape_to_string(sizes));
    }
}

void check_checksum(const Bytes& bytes, const std::filesystem::path& path) {
    const std::size_t end = bytes.size() - word_size;
    if (crc32(std::span{bytes}.first(end)) != read_u32(bytes, end)) {
        fail_load(path, "wrong checksum: the file is damaged");
    }
}

std::vector<float> read_values(const Bytes& bytes, std::size_t offset,
                               const std::filesystem::path& path) {
    std::vector<float> values;
    values.reserve((bytes.size() - word_size - offset) / word_size);
    for (; offset < bytes.size() - word_size; offset += word_size) {
        const float value = std::bit_cast<float>(read_u32(bytes, offset));
        if (!std::isfinite(value)) {
            fail_load(path, "parameter value " + std::to_string(values.size()) + " is not finite");
        }
        values.push_back(value);
    }
    return values;
}

void set_parameters(const nn::Mlp& model, std::span<const float> values) {
    const NoGradGuard no_grad; // writing to a tensor that requires grad needs the guard (D17)
    for (Tensor& parameter : model.parameters()) {
        const std::span<const float> own = values.first(numel(parameter.shape()));
        parameter.copy_from(Tensor::from_vector(parameter.shape(), {own.begin(), own.end()}));
        values = values.subspan(own.size());
    }
}

} // namespace

void save_model(const nn::Mlp& model, const std::filesystem::path& path) {
    const Bytes bytes = to_bytes(model, path);
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    std::ofstream out{temporary, std::ios::binary};
    if (!out) { // nothing was created, so there is nothing to remove
        fail("save_model", path, "could not create " + temporary.string());
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close(); // writes what is still buffered, so errors can appear only now
    std::error_code error;
    if (out) {
        std::filesystem::rename(temporary, path, error);
    }
    if (!out || error) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        fail("save_model", path, "could not be written");
    }
}

std::unique_ptr<nn::Mlp> load_model(const std::filesystem::path& path) {
    const Bytes bytes = read_file(path);
    const std::vector<std::size_t> sizes = read_sizes(bytes, path);
    check_length(bytes, sizes, path);
    check_checksum(bytes, path);
    const std::vector<float> values =
        read_values(bytes, sizes_offset + sizes.size() * word_size, path);

    Generator gen{0}; // these random weights are overwritten at once
    auto model = std::make_unique<nn::Mlp>(sizes, gen);
    set_parameters(*model, values);
    return model;
}

} // namespace axon
