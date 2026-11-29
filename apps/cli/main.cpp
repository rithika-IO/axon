#include "axon/version.hpp"

#include <iostream>
#include <string_view>

namespace {

void print_usage(std::ostream& out) {
    out << "usage: axon [--version] [--help]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc == 2) {
        const std::string_view arg{argv[1]};
        if (arg == "--version") {
            std::cout << "axon " << axon::version() << '\n';
            return 0;
        }
        if (arg == "--help") {
            print_usage(std::cout);
            return 0;
        }
    }
    print_usage(std::cerr);
    return 2;
}
