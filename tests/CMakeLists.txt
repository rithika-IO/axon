include(FetchContent)

FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.18.0
        GIT_SHALLOW    TRUE
        SYSTEM
)

set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(axon_tests
        version_test.cpp
        autograd/autograd_test.cpp
        autograd/gradcheck_test.cpp
        autograd/grad_mode_test.cpp
        autograd/learning_test.cpp
        autograd/no_backward_test.cpp
        autograd/unused_grad_test.cpp
        cli/cli_test.cpp
        data/batch_test.cpp
        data/mnist_test.cpp
        data/shuffle_test.cpp
        io/model_file_test.cpp
        kernels/matmul_kernel_test.cpp
        nn/layers_test.cpp
        nn/loss_test.cpp
        nn/training_test.cpp
        optim/sgd_test.cpp
        runtime/generator_test.cpp
        tensor/matmul_test.cpp
        tensor/ops_test.cpp
        tensor/print_test.cpp
        tensor/reduction_test.cpp
        tensor/shape_test.cpp
        tensor/tensor_test.cpp
        tensor/view_test.cpp
        training/training_test.cpp)
# Lets tests include shared helpers, e.g. "support/gradcheck.hpp", and private headers, e.g.
# "kernels/matmul.hpp" (D39).
target_include_directories(axon_tests PRIVATE
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/src)
# axon_cli_core brings axon::core with it.
target_link_libraries(axon_tests PRIVATE axon_cli_core axon_warnings GTest::gtest_main)

# Where tests may create files. The build directory is private to the user, unlike /tmp.
target_compile_definitions(axon_tests PRIVATE AXON_TEST_TEMP_DIR="${CMAKE_CURRENT_BINARY_DIR}")

include(GoogleTest)
gtest_discover_tests(axon_tests)
