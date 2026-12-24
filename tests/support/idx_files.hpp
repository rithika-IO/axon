#pragma once

// Test files: MNIST files in the IDX format, and temporary folders to put them in.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace axon::testing {

using Bytes = std::vector<std::uint8_t>;

inline constexpr std::uint32_t image_magic = 2051;
inline constexpr std::uint32_t label_magic = 2049;

/// An IDX file: the magic number and the sizes in big-endian order, then the data.
inline Bytes idx(std::uint32_t magic, const std::vector<std::uint32_t>& sizes, const Bytes& data) {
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

/// Creates or replaces the file at `path`.
inline void write_bytes(const std::filesystem::path& path, const Bytes& bytes) {
    std::ofstream out{path, std::ios::binary};
    for (const std::uint8_t byte : bytes) {
        out.put(static_cast<char>(byte));
    }
}

/// A new, empty folder that is removed with everything in it at the end of its scope. Every test
/// gets its own, because ctest may run tests at the same time. It is inside the build directory
/// (set in tests/CMakeLists.txt), not in the shared /tmp, where other users of the machine could
/// create files too.
class TempFolder {
public:
    TempFolder() {
        std::random_device random;
        do {
            path_ = std::filesystem::path{AXON_TEST_TEMP_DIR} /
                    ("axon_test_" + std::to_string(random()));
        } while (!std::filesystem::create_directory(path_)); // false if it already exists
    }
    ~TempFolder() {
        std::error_code ignored; // a destructor must not throw
        std::filesystem::remove_all(path_, ignored);
    }

    // A copy would remove the same folder twice.
    TempFolder(const TempFolder&) = delete;
    TempFolder& operator=(const TempFolder&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

} // namespace axon::testing
