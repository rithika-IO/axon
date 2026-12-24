#pragma once

// Saving and loading trained networks. See docs/design/model-file.md.

#include "axon/nn.hpp"

#include <filesystem>
#include <memory>

namespace axon {

/// Writes the layer sizes and parameters of `model` to `path`, replacing an existing file. The
/// data goes to "PATH.tmp" first, so a failed save leaves an old file intact (D35). Throws
/// axon::Error naming the file when a parameter is not finite or the file cannot be written.
void save_model(const nn::Mlp& model, const std::filesystem::path& path);

/// Reads a network written by save_model; its parameters require grad. The file is not trusted
/// (D34): throws axon::Error naming it when it is missing, damaged or not a model file.
[[nodiscard]] std::unique_ptr<nn::Mlp> load_model(const std::filesystem::path& path);

} // namespace axon
