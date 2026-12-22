cmake_minimum_required(VERSION 3.16)
project(compress_bridge LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

# Only the independent model is part of the default development build.
add_library(compress_bridge_model STATIC
    src/bpe_tokenizer.cpp src/mini_transformer.cpp src/model_training.cpp src/optimizer.cpp
    src/loss.cpp src/transformer_gradients.cpp src/precision_utils.cpp
    src/kv_cache.cpp src/tensor_ops.cpp src/flash_attention.cpp
    src/satellite_scanner.cpp)
target_include_directories(compress_bridge_model PUBLIC include)
target_link_libraries(compress_bridge_model PUBLIC Threads::Threads)
add_executable(interactive_brain src/interactive_brain.cpp)
target_link_libraries(interactive_brain PRIVATE compress_bridge_model)

add_executable(prepare_training training/prepare_training.cpp)
target_link_libraries(prepare_training PRIVATE compress_bridge_model)

include(CTest)
if(BUILD_TESTING)
    add_executable(checkpoint_probe tests/checkpoint_probe.cpp)
    target_link_libraries(checkpoint_probe PRIVATE compress_bridge_model)
    add_executable(model_tests tests/model_tests.cpp)
    target_link_libraries(model_tests PRIVATE compress_bridge_model)
    add_test(NAME model_tests COMMAND model_tests)
    add_test(NAME cli_help COMMAND interactive_brain --help)
    add_test(NAME cli_smoke COMMAND ${CMAKE_COMMAND}
        -DBRAIN=$<TARGET_FILE:interactive_brain>
        -DCORPUS=${CMAKE_CURRENT_SOURCE_DIR}/brain_data/prose/corpus.txt
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.cmake)
endif()
