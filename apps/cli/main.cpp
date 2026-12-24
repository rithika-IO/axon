#include "cli.hpp"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    const std::vector<std::string> args(argv + 1, argv + argc); // argv[0] is the program name
    return axon::cli::run(args, std::cout, std::cerr);
}
