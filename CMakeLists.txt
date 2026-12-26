cmake_minimum_required(VERSION 3.25)

project(axon
        VERSION 1.0.0
        DESCRIPTION "A from-scratch deep learning engine in C++"
        LANGUAGES CXX)

# ---- Language standard --------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- Options -------------------------------------------------------------
# Tests and examples are for work on axon itself. A project that uses axon, e.g. with FetchContent,
# is then the top level, so by default it does not build them or download GoogleTest.
option(AXON_BUILD_TESTS "Build the unit tests" ${PROJECT_IS_TOP_LEVEL})
option(AXON_ENABLE_SANITIZERS "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(AXON_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(AXON_BUILD_EXAMPLES "Build the example programs" ${PROJECT_IS_TOP_LEVEL})

# ---- Sanitizers (whole build) -------------------------------------------
if(AXON_ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer
            -fno-sanitize-recover=undefined)
    add_link_options(-fsanitize=address,undefined)
endif()

# ---- Warnings (our code only) -------------------------------------------
add_library(axon_warnings INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(axon_warnings INTERFACE
            -Wall -Wextra -Wpedantic
            -Wshadow -Wconversion -Wold-style-cast -Wnon-virtual-dtor)
    if(AXON_WARNINGS_AS_ERRORS)
        target_compile_options(axon_warnings INTERFACE -Werror)
    endif()
endif()

# ---- Library: axon_core -------------------------------------------------
add_library(axon_core
        src/version.cpp
        src/autograd/engine.cpp
        src/autograd/grad_mode.cpp
        src/autograd/node.cpp
        src/data/batch.cpp
        src/data/mnist.cpp
        src/data/shuffle.cpp
        src/io/model_file.cpp
        src/kernels/matmul_naive.cpp
        src/kernels/matmul_tiled.cpp
        src/nn/layers.cpp
        src/nn/loss.cpp
        src/optim/sgd.cpp
        src/runtime/generator.cpp
        src/tensor/matmul.cpp
        src/tensor/ops.cpp
        src/tensor/print.cpp
        src/tensor/reductions.cpp
        src/tensor/shape.cpp
        src/tensor/tensor.cpp
        src/training/training.cpp)
add_library(axon::core ALIAS axon_core)

target_include_directories(axon_core
        PUBLIC ${PROJECT_SOURCE_DIR}/include
        PRIVATE ${PROJECT_SOURCE_DIR}/src)

target_compile_features(axon_core PUBLIC cxx_std_20)
target_compile_definitions(axon_core PRIVATE AXON_VERSION_STRING="${PROJECT_VERSION}")
target_link_libraries(axon_core PRIVATE axon_warnings)

# ---- Executable: the axon CLI -------------------------------------------
# Everything except main() is a library, so that the tests can call it.
add_library(axon_cli_core STATIC apps/cli/cli.cpp)
# src/ is for `axon bench`, which calls the private kernels directly (D39).
target_include_directories(axon_cli_core
        PUBLIC ${PROJECT_SOURCE_DIR}/apps/cli
        PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(axon_cli_core PUBLIC axon::core PRIVATE axon_warnings)

add_executable(axon_cli apps/cli/main.cpp)
set_target_properties(axon_cli PROPERTIES OUTPUT_NAME axon)
target_link_libraries(axon_cli PRIVATE axon_cli_core axon_warnings)

# ---- Examples -----------------------------------------------------------
if(AXON_BUILD_EXAMPLES)
    add_executable(axon_example_tensor_basics examples/tensor_basics.cpp)
    target_link_libraries(axon_example_tensor_basics PRIVATE axon::core axon_warnings)

    add_executable(axon_example_mnist_preview examples/mnist_preview.cpp)
    target_link_libraries(axon_example_mnist_preview PRIVATE axon::core axon_warnings)

    add_executable(axon_example_mnist_train examples/mnist_train.cpp)
    target_link_libraries(axon_example_mnist_train PRIVATE axon::core axon_warnings)
endif()

# ---- Tests --------------------------------------------------------------
if(AXON_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
