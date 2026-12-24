#pragma once

// The `axon` command line tool as a function, so tests can call it (D36). See
// docs/design/model-file.md.

#include <iosfwd>
#include <string>
#include <vector>

namespace axon::cli {

/// Runs the tool with `args`, which do not include the program name. Results go to `out` and
/// errors to `err`. Returns the exit code: 0 for success, 1 when something fails while running,
/// 2 for wrong usage.
[[nodiscard]] int run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err);

} // namespace axon::cli
