# A small separate project that uses axon the way another project would. CI builds it on its own;
# it is not part of axon's build. From the repository's root:
#     cmake -S tests/consumer -B build/consumer -G Ninja
#     cmake --build build/consumer && ./build/consumer/axon_consumer
cmake_minimum_required(VERSION 3.25)

project(axon_consumer LANGUAGES CXX)

include(FetchContent)
FetchContent_Declare(axon SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)
FetchContent_MakeAvailable(axon)

if(TARGET gtest)
    message(FATAL_ERROR "axon must not bring GoogleTest into a project that uses it")
endif()

add_executable(axon_consumer main.cpp)
target_link_libraries(axon_consumer PRIVATE axon::core)
