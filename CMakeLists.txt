cmake_minimum_required(VERSION 3.20)
project(singleai-qwen C CXX)

add_executable(singleai-qwen-probe
    src/main.c
    src/trailer.c
)
target_include_directories(singleai-qwen-probe PRIVATE src)

if(WIN32)
    target_sources(singleai-qwen-probe PRIVATE src/map_windows.c)
    if(MSVC)
        set_property(TARGET singleai-qwen-probe PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
    endif()
endif()

# Step 1 console harness. The Windows flags live in scripts/build-windows.ps1.
# This target is the Linux check of the same source.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
    add_subdirectory(third_party/llama.cpp)
    add_executable(singleai-qwen-cli src/cli.cpp src/trailer.c)
    target_link_libraries(singleai-qwen-cli PRIVATE llama-common llama)
    target_include_directories(singleai-qwen-cli PRIVATE
        src
        third_party/llama.cpp/include
        third_party/llama.cpp/common
        third_party/llama.cpp/vendor
    )
    target_compile_features(singleai-qwen-cli PRIVATE cxx_std_17)
    if(WIN32)
        add_executable(singleai-qwen-win WIN32 src/win.cpp src/trailer.c)
        target_link_libraries(singleai-qwen-win PRIVATE llama-common llama)
        target_include_directories(singleai-qwen-win PRIVATE
            src
            third_party/llama.cpp/include
            third_party/llama.cpp/ggml/include
            third_party/llama.cpp/common
            third_party/llama.cpp/vendor
        )
        target_compile_features(singleai-qwen-win PRIVATE cxx_std_17)
        if(MSVC)
            set_property(TARGET singleai-qwen-win PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
            target_compile_definitions(singleai-qwen-win PRIVATE UNICODE _UNICODE)
        endif()
    endif()
endif()
